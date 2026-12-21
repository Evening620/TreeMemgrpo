import copy
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from treemem.config import digest, record, seed_all
from treemem.datasets.splits import Split
from treemem.evaluators.judge import Submission
from treemem.inference.evaluate import evaluate_one
from treemem.inference.search import infer
from treemem.memory.library import retrieve
from treemem.memory.validation import paired, rebuild, rollout
from treemem.runtime import Runtime
from treemem.training.checkpoint import load


def recall(trace, good, k):
    matches = trace.get("matches", [])
    first = sorted(matches, key=lambda x: -x["sim"])[:k]

    def hits(keys):
        return len(good.intersection(keys)) / len(good) if good else None

    return dict(
        at_k=hits([x["id"] for x in first]),
        filtered=hits(trace.get("filtered", [])),
        recall=hits(trace.get("selected", [])),
        groups={x["id"]: x["group"] for x in matches},
        selected=trace.get("selected", []),
    )


def snapshots(r, dev_limit=None):
    m = r.c.memory
    keys = sorted(r.data.tasks)
    if dev_limit is not None:
        if r.data.split != "dev" or dev_limit < 1:
            raise ValueError("only development calibration can be limited")
        keys = keys[-dev_limit:]
    for index, key in enumerate(keys, 1):
        if dev_limit is not None:
            print(f"Pilot calibration {index}/{len(keys)}", flush=True)
        seed_all(int(digest([key, r.c.seed])[:8], 16))
        states = []
        rollout(r, r.start(key), capture=states)
        for j, s in enumerate(states):
            good = set()
            evidence = {}
            for a in r.lib.items.values():
                if not a.eligible(s, r.c.train.depth - s.cost):
                    continue
                gains = [
                    paired(r, s, a, int(digest([key, j, i, r.c.seed])[:8], 16))["gain"]
                    for i in range(m.audit_repeats)
                ]
                evidence[a.id] = gains
                if np.mean(gains) > 0:
                    good.add(a.id)
            yield s, good, evidence


def audit(c, tune=False, *, dev_limit=None):
    split = "dev" if tune else "audit"
    data = Split(c, split)
    if dev_limit is not None and (not tune or len(data.tasks) < dev_limit + c.train.dev_size):
        raise ValueError("quick calibration requires separate dev questions")
    r = Runtime(c, data, "cuda" if torch.cuda.is_available() else "cpu")
    load(r)
    r.net.eval().requires_grad_(False)
    dest = Path(c.output) / c.domain / c.name / str(c.seed) / split
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / "retrieval.jsonl"
    for stale in (target, dest / "halting.jsonl"):
        if stale.exists():
            stale.unlink()
    grid = OmegaConf.load("configs/experiments/matrix.yaml")
    m = c.memory
    base = r.lib
    if not base.items:
        print("No accepted structures. Retrieval recall is undefined.")
        if tune:
            (dest / "selection.json").write_text("{}")
            r.world.close()
            return
    alternatives = {}
    plans = [("dual", v, "original") for v in grid.lambdas] + [
        (v, 0.5, "original") for v in ("full", "concat", "task", "structure")
    ]
    if not tune:
        plans += [("dual", m.lambda_struct, o) for o in ("shuffle", "delete", "both")]
    for mode, v, order in plans:
        alt = copy.deepcopy(m)
        alt.mode, alt.order, alt.lambda_struct = mode, order, v
        if (mode, order) not in alternatives:
            r.lib = copy.deepcopy(base)
            c.memory = alt
            rebuild(r)
            alternatives[mode, order] = r.lib
    r.lib = base
    c.memory = m
    scores = {}
    r.meter.reset()
    for index, (s, good, evidence) in enumerate(snapshots(r, dev_limit) if base.items else ()):
        eligible = len(set(s.roles()[:-1])) > 1
        ref = {}
        retrieve(base, s, c.train.depth - s.cost, r.enc, m, trace=ref)
        original = recall(ref, good, m.k)
        for mode, v, order in plans:
            if order != "original" and not eligible:
                continue
            for threshold in grid.thresholds if tune else [m.threshold]:
                cfg = copy.deepcopy(m)
                cfg.mode, cfg.order, cfg.lambda_struct, cfg.threshold = mode, order, v, threshold
                trace = {}
                retrieve(
                    alternatives[mode, order], s, c.train.depth - s.cost, r.enc, cfg, trace=trace
                )
                res = recall(trace, good, m.k)
                common = set(res["groups"]) & set(original["groups"])
                switches = sum(res["groups"][k] != original["groups"][k] for k in common)
                record(
                    target,
                    snapshot=index,
                    task=s.task,
                    good=sorted(good),
                    gains=evidence,
                    applicable=eligible,
                    mode=mode,
                    order=order,
                    weight=v,
                    threshold=threshold,
                    changed=int(set(res["selected"]) != set(original["selected"])),
                    switch=switches / len(common) if common else None,
                    paired_change=res["recall"] - original["recall"] if eligible and good else None,
                    **res,
                )
                if good:
                    scores.setdefault((mode, v, threshold), []).append(res["recall"])
    if tune:
        choices = {}
        for mode in ("dual", "full", "concat", "task", "structure"):
            candidates = [
                (float(np.mean(values)), v, th)
                for (k, v, th), values in scores.items()
                if k == mode and (mode != "dual" or 0 < v < 1)
            ]
            if candidates:
                score, v, th = max(candidates, key=lambda row: row[0])
                choices[mode] = dict(weight=v, threshold=th, recall=score)
        (dest / "selection.json").write_text(json.dumps(choices))
    else:
        for key in sorted(data.tasks):
            probes = []
            prediction = evaluate_one(r, key, probes)
            if "failure" in prediction:
                record(dest / "errors.jsonl", task=key, reason=prediction["failure"])
            for i, (s, halt, a, before) in enumerate(probes):
                if a == "STOP":
                    continue
                outcomes = []
                for stop in (True, False):
                    child = s.clone()
                    seed_all(int(digest([key, i, c.seed])[:8], 16))
                    r.meter.reset(c.infer.calls, c.infer.tokens)
                    r.meter.update(before)
                    try:
                        if stop:
                            if c.domain == "alfworld":
                                r.world.commit(child)
                                child = infer(r, child)
                        else:
                            r.advance(child, a, c.infer.depth)
                            child = infer(r, child)
                        outcomes.append(int(r.judge.final(child, Submission(key, child.answer))[0]))
                    except Exception as e:
                        record(dest / "errors.jsonl", task=key, reason=repr(e))
                        outcomes.append(0)
                record(
                    dest / "halting.jsonl",
                    task=key,
                    halt=halt,
                    early=int(halt and outcomes == [0, 1]),
                    redundant=int(not halt and outcomes[0] >= outcomes[1]),
                    outcomes=outcomes,
                )
    r.world.close()
