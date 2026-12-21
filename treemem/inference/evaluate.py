import json
import time
import traceback
from pathlib import Path

import torch

from treemem.baselines.systems import direct, fit
from treemem.config import digest, record, seed_all
from treemem.datasets.splits import Split
from treemem.evaluators.judge import Submission
from treemem.inference.search import infer
from treemem.runtime import Runtime
from treemem.training.checkpoint import atomic, identity, load

LEARNED = {"eah", "flat", "forest", "puppeteer"}


def evaluate_one(r, key, probes=None):
    c, m = r.c, r.meter
    seed_all(int(digest([c.seed, key])[:8], 16))
    m.reset(c.infer.calls, c.infer.tokens)
    start = time.perf_counter()
    row = dict(
        task=key,
        subset=r.data.meta[key]["subset"],
        score=0,
        trace=[],
        prediction="",
        error="",
        timeout=0,
    )
    try:
        s = r.start(key)
        if c.method in ("single", "react", "mapcoder", "majority", "magicore"):
            s = direct(r, s)
        else:
            s = infer(r, s, probes)
        locked = Submission(key, s.answer)
        latency = time.perf_counter() - start
        costs = dict(m)
        if costs.get("tokens", 0) > c.infer.tokens or costs.get("calls", 0) > c.infer.calls:
            raise RuntimeError("budget overrun")
        row.update(prediction=s.answer, trace=s.history, termination=s.terminal, path_cost=s.cost)
        ok, info = r.judge.final(s, locked)
        row.update(
            score=int(ok),
            error=info.get("error", ""),
            timeout=int(bool(info.get("timeout"))),
            judge_tools=m["tools"] - costs.get("tools", 0),
        )
    except Exception as exc:
        costs = dict(m)
        latency = time.perf_counter() - start
        row.update(error=type(exc).__name__, failure=traceback.format_exc(limit=5))
    for name in (
        "tokens",
        "calls",
        "tools",
        "atomic",
        "routes",
        "macros",
        "agg",
        "steps",
        "invalid_calls",
        "invalid_commands",
        "saved",
        "input_tokens",
        "output_tokens",
        "state_tokens",
        "task_tokens",
        "structure_tokens",
        "concat_tokens",
        "replay_steps",
        "autonomous",
        "forced",
        "repairs",
        "repaired",
        "recalls",
    ):
        costs.setdefault(name, 0)
    return dict(**row, latency=latency, costs=costs, retrieval=m.events)


def evaluate(c, a, *, milestone=None):
    seed_all(c.seed)

    data = Split(c, a.split)
    r = Runtime(c, data, "cuda" if torch.cuda.is_available() else "cpu")
    dest = Path(c.output) / c.domain / (a.tag or c.name) / str(c.seed) / a.split
    dest.mkdir(parents=True, exist_ok=True)
    if c.method == "magicore":
        from treemem.baselines.prm import prepare

        prepare(r)
    info = identity(r)
    if c.method in LEARNED:
        source = a.source or c.get("checkpoint_source", c.name)
        ck = load(r, source)
        if milestone is not None:
            interval = c.train.get("rounds_per_group", 0)
            if (
                not interval
                or not 0 < milestone <= c.train.rounds
                or milestone % interval
                or ck["step"] != milestone
                or ck["global_step"] != milestone
                or ck["config_hash"] != info["config_hash"]
            ):
                raise ValueError("unexpected evaluation checkpoint")
        elif ck["step"] != ck["config"]["train"]["rounds"]:
            raise ValueError("incomplete training")
        info.update(training=ck["config_hash"], source=source, step=ck["step"])
        if (
            c.memory.order == "both"
            or c.model.template != ck["config"]["model"]["template"]
            or c.memory.mode != ck["config"]["memory"]["mode"]
        ):
            from treemem.memory.validation import rebuild

            rebuild(r)
        del ck
    if c.method in ("aflow", "flowevo"):
        artifact = dest.parent / "system.pt"
        if not artifact.exists():
            r.switch(Split(c, "dev" if c.method == "aflow" else "train"))
            atomic(artifact, dict(info=info, system=fit(r)))
            r.switch(data)
        obj = torch.load(artifact, map_location="cpu", weights_only=False)
        if obj["info"] != info:
            raise ValueError("system drift")
        for k, v in obj["system"].items():
            setattr(r, k, v)
        info["search_cost"] = r.search_cost
    r.net.eval().requires_grad_(False)
    meta = dest / "meta.json"
    if meta.exists() and json.loads(meta.read_text()) != info:
        raise ValueError("result config drift")
    meta.write_text(json.dumps(info))
    output = dest / "predictions.jsonl"
    done = {x["task"] for x in map(json.loads, output.open())} if output.exists() else set()
    for key in data.tasks:
        if key not in done:
            if milestone is not None:
                print(f"AIME25 step={milestone} 评测 {len(done) + 1}/{len(data.tasks)}", flush=True)
            record(output, **evaluate_one(r, key))
            done.add(key)
    r.world.close()
    submitted = set()
    failures = 0
    with output.open() as stream:
        for row in map(json.loads, stream):
            if row["task"] in submitted:
                raise ValueError("duplicate submission")
            submitted.add(row["task"])
            failures += int("failure" in row)
    if failures == len(data.tasks):
        raise RuntimeError("all tasks raised errors, see predictions.jsonl")
    if submitted != set(data.tasks):
        raise ValueError("incomplete results")
    (dest / "complete").write_text(info["config_hash"])
