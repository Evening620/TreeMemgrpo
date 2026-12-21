"""Task-paired estimates. Rates and their differences use the 0..1 scale."""

from collections import Counter
from statistics import mean

import numpy as np


def totals(rows):
    keys = (
        "tokens",
        "input_tokens",
        "output_tokens",
        "state_tokens",
        "routes",
        "calls",
        "invalid_calls",
        "tools",
        "context_overflow",
        "seconds",
    )
    result = {k: sum(r[k] for r in rows) for k in keys}
    result.update(n=len(rows), tokens_per_task=result["tokens"] / len(rows))
    if "leaves" in rows[0]:
        leaves = sum(x["leaves"] for x in rows)
        replay = sum(x["replay_agent_tokens"] for x in rows)
        used = result["input_tokens"] + result["output_tokens"]
        result.update(
            leaves=leaves,
            tokens_per_leaf=result["tokens"] / leaves,
            any_correct_rate=mean(x["any_correct"] for x in rows),
            replay_agent_tokens=replay,
            shared_agent_tokens=replay - used,
            shared_calls=sum(x["path_calls"] for x in rows) - result["calls"],
        )
    else:
        correct = sum(x["score"] for x in rows)
        hits = Counter(x["selected"] for x in rows if x["selected"])
        root_hits = sum(x["position"] == 0 for x in rows)
        result.update(
            correct=correct,
            score=correct / len(rows),
            valid_rate=mean(x["valid"] for x in rows),
            selected=sum(hits.values()),
            by_structure=dict(hits),
            root_hits=root_hits,
            fixed_prefix=root_hits == len(rows) and len(hits) == 1,
            hit_rate=sum(hits.values()) / len(rows),
            exhausted=sum(x["exhausted"] for x in rows),
            completed=sum(x["macro_completed"] for x in rows),
            aborted=sum(x["macro_aborts"] for x in rows),
            tokens_per_correct=result["tokens"] / correct if correct else None,
        )
    return result


def paired(treatment, baseline, seed):
    ids = [r["task"] for r in treatment]
    if ids != [r["task"] for r in baseline] or len(ids) != len(set(ids)):
        raise ValueError("Unpaired or repeated tasks")
    indices = np.random.default_rng(seed).integers(len(ids), size=(2000, len(ids)))
    out = {}
    for k in (
        "score",
        "reward",
        "tokens",
        "output_tokens",
        "calls",
        "routes",
        "any_correct",
        "leaves",
    ):
        if k not in treatment[0]:
            continue
        d = np.array([float(a[k]) - float(b[k]) for a, b in zip(treatment, baseline, strict=True)])
        ci = np.quantile(d[indices].mean(axis=1), [0.025, 0.975]).tolist() if len(d) > 1 else None
        out[k] = {"delta": float(d.mean()), "ci95": ci}
        if k == "score":
            out.update(wins=int(sum(d > 0)), losses=int(sum(d < 0)))
        if k == "tokens":
            base = sum(r[k] for r in baseline)
            out["token_saving_fraction"] = float(-d.sum() / base) if base else None
    return out
