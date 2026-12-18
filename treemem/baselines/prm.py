"""Optional, frozen Qwen math PRM. Standard Transformers modules, no Hub code execution."""

import torch
from torch import nn
from transformers import AutoTokenizer, Qwen2Config, Qwen2Model
from transformers.models.qwen2.modeling_qwen2 import Qwen2PreTrainedModel

from treemem.models.frozen import resolve


class ProcessReward(Qwen2PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen2Model(config)
        h = config.hidden_size
        self.score = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 2))
        self.post_init()

    @torch.no_grad()
    def forward(self, ids, marker):
        states = self.model(input_ids=ids, use_cache=False).last_hidden_state
        return self.score(states[ids == marker]).float().softmax(-1)[:, 1].tolist()


def prepare(r):
    path, sha = resolve(r.c, "rm")
    opts = dict(revision=sha, local_files_only=r.c.model.offline)
    model, info = ProcessReward.from_pretrained(
        path,
        config=Qwen2Config.from_pretrained(path, **opts),
        torch_dtype=getattr(torch, r.c.model.dtype),
        output_loading_info=True,
        **opts,
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError(info)
    r.rm = model.to(r.agent.device).eval().requires_grad_(False)
    r.rm_tok = AutoTokenizer.from_pretrained(path, **opts)
    r.revisions["rm"] = sha


def scores(r, q, solution):
    steps = [x.strip() for x in solution.splitlines() if x.strip()]
    if not steps or "<extra_0>" in q + solution:
        raise ValueError("invalid process input")
    msgs = [
        dict(
            role="system",
            content="Please reason step by step, and put your final answer within \\boxed{}.",
        ),
        dict(role="user", content=q),
        dict(role="assistant", content="<extra_0>".join(steps) + "<extra_0>"),
    ]
    ids = r.rm_tok.apply_chat_template(msgs, return_tensors="pt").to(r.rm.device)
    marker = r.rm_tok.convert_tokens_to_ids("<extra_0>")
    if int((ids == marker).sum()) != len(steps):
        raise ValueError("PRM template")
    r.meter.check(1, ids.numel())
    r.meter.charge("reward", ids.numel())
    r.meter["calls"] += 1
    r.meter["rm_calls"] += 1
    return r.rm(ids, marker)
