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
            ids = self.tok([k[-1] for k in batch], add_special_tokens=True)["input_ids"]
            # Preserve both question and decision suffix.
            n = self.cfg.context
            ids = [x if len(x) <= n else x[: n // 3] + x[-(n - n // 3) :] for x in ids]
            tokens = sum(map(len, ids))
            self.meter.check(tokens=tokens)
            inputs = self.tok.pad({"input_ids": ids}, return_tensors="pt", padding=True).to(
                self.device
            )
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

    @torch.no_grad()
    def batch(self, pairs):
        cfg = self.cfg
        msgs = [
            [
                dict(role="system", content=system),
                dict(role="user", content=json.dumps(data, ensure_ascii=False)),
            ]
            for system, data in pairs
        ]
        ids = [
            self.tok.apply_chat_template(m, tokenize=True, add_generation_prompt=True) for m in msgs
        ]
        if max(map(len, ids)) > cfg.context:
            self.meter["context_overflow"] += 1
            raise Exhausted("agent context overflow")
        self.meter.check(len(ids), sum(map(len, ids)) + len(ids) * cfg.generation)
        self.meter["calls"] += len(ids)
        begin = time.perf_counter()
        if self.net is None:
            with ThreadPoolExecutor(cfg.concurrency) as pool:
                rows = list(pool.map(self.request, [(m, random.randrange(2**31)) for m in msgs]))
        else:
            x = self.tok.pad({"input_ids": ids}, return_tensors="pt", padding=True).to(self.device)
            y = self.net.generate(
                **x,
                max_new_tokens=cfg.generation,
                do_sample=cfg.temperature > 0,
                temperature=cfg.temperature or 1.0,
                top_p=cfg.top_p,
                pad_token_id=self.tok.pad_token_id,
            )[:, x.input_ids.shape[1] :]
            rows = []
            for inp, seq in zip(ids, y.tolist()):
                stop = (
                    seq.index(self.tok.eos_token_id) + 1
                    if self.tok.eos_token_id in seq
                    else len(seq)
                )
                rows.append(
                    (
                        self.tok.decode(seq[:stop], skip_special_tokens=True).strip(),
                        len(inp),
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
        return [r[0].strip() for r in rows]

    def __call__(self, system, data):
        return self.batch([(system, data)])[0]
