import json
import os
import random
import time
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import torch
from torch.nn.functional import normalize
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from treemem.models.continuation import generate_math


class Exhausted(Exception):
    """A request cannot fit the remaining task budget."""


class Meter(Counter):
    def reset(self, calls=10**9, tokens=10**12):
        self.clear()
        self.calls = calls
        self.tokens = tokens
        self.reserve_calls = self.reserve_tokens = 0
        self.events = []

    def check(self, calls=0, tokens=0):
        if (
            self["calls"] + calls + self.reserve_calls > self.calls
            or self["tokens"] + tokens + self.reserve_tokens > self.tokens
        ):
            raise Exhausted

    def charge(self, kind, tokens):
        self["tokens"] += tokens
        self[kind + "_tokens"] += tokens


def last(hidden, mask):
    indices = (mask * torch.arange(mask.size(1), device=mask.device)).amax(1)
    return hidden[torch.arange(len(mask), device=mask.device), indices]


def resolve(c, key):
    model = c.model[key]
    lock = Path(c.models) / "lock.json"
    if lock.exists():
        row = json.loads(lock.read_text()).get(model)
        if row:
            return str((lock.parent / row["path"]).resolve()), row["sha"]
    if Path(model).is_dir():
        return model, c.model.revision
    if c.model.offline:
        raise FileNotFoundError(model)
    from huggingface_hub import model_info

    return model, model_info(model, revision=c.model.revision).sha


class Frozen:
    def __init__(self, c, key, meter):
        self.cfg = c.model
        self.key = key
        self.meter = meter
        self.device = self.cfg.agent_device if key in ("agent", "weak") else self.cfg.device
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer_key = (
            "api_tokenizer"
            if key == "agent" and self.cfg.backend != "hf" and self.cfg.api_tokenizer
            else key
        )
        path, self.revision = resolve(c, tokenizer_key)
        if tokenizer_key == "api_tokenizer" and not self.cfg.api_revision:
            raise ValueError("set model.api_revision to the served model version")
        opts = dict(revision=self.revision, local_files_only=self.cfg.offline)
        self.tok = AutoTokenizer.from_pretrained(path, **opts)
        if tokenizer_key == "api_tokenizer":
            self.revision += "@" + self.cfg.api_revision
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.generate = key in ("agent", "weak")
        self.net = None
        if not self.generate or self.cfg.backend == "hf" or key == "weak":
            cls = AutoModelForCausalLM if self.generate else AutoModel
            self.net = (
                cls.from_pretrained(path, torch_dtype=getattr(torch, self.cfg.dtype), **opts)
                .to(self.device)
                .eval()
                .requires_grad_(False)
            )
            self.dim = self.net.config.hidden_size
        self.cache = OrderedDict()
        self.tasks = {}

    @torch.no_grad()
    def encode(self, texts: list[str], kind="embedding"):
        if not texts:
            return []
        if kind == "task" and all(x in self.tasks for x in texts):
            return [self.tasks[x] for x in texts]
        keys = [(self.revision, self.cfg.template, x) for x in texts]
        out = {k: self.cache[k] for k in keys if k in self.cache}
        todo = list(dict.fromkeys(k for k in keys if k not in out))
        for start in range(0, len(todo), self.cfg.batch):
            batch = todo[start : start + self.cfg.batch]
            inputs = self.tok(
                [k[-1] for k in batch],
                add_special_tokens=True,
                padding=True,
                return_token_type_ids=False,
                return_attention_mask=True,
                return_tensors="pt",
            )
            n = self.cfg.context
            lengths = inputs.attention_mask.sum(dim=1)
            # Left padding keeps each decision suffix aligned. For long rows
            # overwrite the front third of the retained window with the question.
            if inputs.input_ids.size(1) > n:
                ids = inputs.input_ids[:, -n:].clone()
                head = n // 3
                for i, length in enumerate(lengths.tolist()):
                    if length > n and head:
                        ids[i, :head] = inputs.input_ids[i, -length : -length + head]
                inputs["input_ids"] = ids
                inputs["attention_mask"] = inputs.attention_mask[:, -n:].contiguous()
            tokens = int(lengths.clamp(max=n).sum())
            self.meter.check(tokens=tokens)
            inputs = inputs.to(self.device)
            begin = time.perf_counter()
            h = last(
                self.net(**inputs, use_cache=False).last_hidden_state, inputs.attention_mask
            ).float()
            if self.key == "embedding":
                h = normalize(h, dim=-1)
            out.update(zip(batch, h.to(self.cfg.cache_device).unbind()))
            self.meter[kind + "_seconds"] += time.perf_counter() - begin
            self.meter[kind + "_batches"] += 1
            self.meter.charge(kind, tokens)
        self.cache.update(out)
        while len(self.cache) > self.cfg.cache_size:
            self.cache.popitem(last=False)
        values = [out[k].cpu() for k in keys]
        if kind == "task":
            self.tasks.update(zip(texts, values))
        return values

    def state(self, s, depth, steps):
        text = s.prompt() + "\nDecide the next routing action."
        h = self.encode([text], "state")[0]
        # Keep budget and validity features on their original, interpretable scales.
        if self.cfg.get("normalize_state", False):
            h = normalize(h.float(), dim=-1)
        return torch.cat(
            [
                h,
                h.new_tensor(
                    [
                        (depth - s.cost) / depth,
                        s.decisions / steps,
                        float(bool(s.error)),
                        float(s.valid),
                    ]
                ),
            ]
        )

    def request(self, item):
        messages, seed = item
        cfg = self.cfg
        for attempt in range(cfg.retries + 1):
            try:
                headers = (
                    {"Authorization": "Bearer " + os.environ["API_KEY"]}
                    if os.getenv("API_KEY")
                    else {}
                )
                response = httpx.post(
                    cfg.endpoint.rstrip("/") + "/chat/completions",
                    headers=headers,
                    json=dict(
                        model=cfg.agent,
                        messages=messages,
                        temperature=cfg.temperature,
                        top_p=cfg.top_p,
                        max_tokens=cfg.generation,
                        seed=seed,
                    ),
                    timeout=cfg.timeout,
                )
                response.raise_for_status()
                obj = response.json()
                return (
                    obj["choices"][0]["message"]["content"],
                    obj["usage"]["prompt_tokens"],
                    obj["usage"]["completion_tokens"],
                    attempt,
                )
            except (httpx.HTTPError, KeyError, ValueError):
                if attempt == cfg.retries:
                    raise
                time.sleep(2**attempt)

    @torch.inference_mode()
    def batch(self, pairs, *, math_request=None):
        cfg = self.cfg
        msgs = [
            [
                dict(role="system", content=system),
                dict(role="user", content=json.dumps(data, ensure_ascii=False)),
            ]
            for system, data in pairs
        ]
        # Chat templates already render their own special tokens.
        prompts = [
            self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in msgs
        ]
        x = self.tok(
            prompts,
            add_special_tokens=False,
            padding=True,
            return_token_type_ids=False,
            return_attention_mask=True,
            return_tensors="pt",
        )
        lengths = x.attention_mask.sum(dim=1).tolist()
        if max(lengths) > cfg.context:
            self.meter["context_overflow"] += 1
            raise Exhausted("agent context overflow")
        if math_request is not None:
            if self.net is None or len(lengths) != 1:
                raise ValueError("math-v3 requires one local HF request")
            role, path_room, tail = math_request
            eos = self.net.generation_config.eos_token_id
            stops = set(eos if isinstance(eos, (list, tuple)) else [eos])
            stops.add(self.tok.eos_token_id)

            def generate(prefix, limit):
                ids = torch.tensor([prefix], dtype=torch.long, device=self.device)
                output = self.net.generate(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    max_new_tokens=limit,
                    do_sample=cfg.temperature > 0,
                    temperature=cfg.temperature or 1.0,
                    top_p=cfg.top_p,
                    pad_token_id=self.tok.pad_token_id,
                )
                return output[0, len(prefix) :].tolist()

            begin = time.perf_counter()
            raw = generate_math(
                self.meter,
                cfg,
                role,
                x.input_ids[0].tolist(),
                generate,
                lambda ids: self.tok.decode(ids, skip_special_tokens=True),
                stops,
                path_room,
                tail,
            )
            elapsed = time.perf_counter() - begin
            self.meter["agent_seconds"] += elapsed
            report = getattr(self.meter, "report", None)
            if report:
                report(f"生成完成 用时={elapsed:.1f}s")
            return [raw]
        self.meter.check(len(lengths), sum(lengths) + len(lengths) * cfg.generation)
        self.meter["calls"] += len(lengths)
        begin = time.perf_counter()
        if self.net is None:
            with ThreadPoolExecutor(cfg.concurrency) as pool:
                rows = list(pool.map(self.request, [(m, random.randrange(2**31)) for m in msgs]))
        else:
            x = x.to(self.device)
            y = self.net.generate(
                **x,
                max_new_tokens=cfg.generation,
                do_sample=cfg.temperature > 0,
                temperature=cfg.temperature or 1.0,
                top_p=cfg.top_p,
                pad_token_id=self.tok.pad_token_id,
            )[:, x.input_ids.shape[1] :]
            rows = []
            for length, seq in zip(lengths, y.tolist(), strict=True):
                stop = (
                    seq.index(self.tok.eos_token_id) + 1
                    if self.tok.eos_token_id in seq
                    else len(seq)
                )
                rows.append(
                    (
                        self.tok.decode(seq[:stop], skip_special_tokens=True).strip(),
                        length,
                        stop,
                        0,
                    )
                )
        self.meter["agent_seconds"] += time.perf_counter() - begin
        for _, i, o, retry in rows:
            self.meter.charge("input", i)
            self.meter.charge("output", o)
            self.meter["retries"] += retry
        self.meter.check()
        report = getattr(self.meter, "report", None)
        if report:
            report(f"生成完成 用时={time.perf_counter() - begin:.1f}s")
        return [r[0].strip() for r in rows]

    def __call__(self, system, data):
        return self.batch([(system, data)])[0]
