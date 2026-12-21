"""Run small cumulative stages. Launch from the repository root."""

import argparse
import copy
import json
import os
from pathlib import Path

import torch
from omegaconf import open_dict

from pilot.data import select
from pilot.engine import Pilot, train
from pilot.report import paired, totals
from pilot.structures import Bank, confirm, summarize
from treemem.config import config, seed_all
from treemem.training.checkpoint import identity


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def lock(path, obj):
    if path.exists() and json.loads(path.read_text()) != obj:
        raise ValueError(f"Changed protocol at {path}. Use a fresh --out directory.")
    save(path, obj)


def collect(path, tasks, fn):
    rows = json.loads(path.read_text()) if path.exists() else []
    if [r["task"] for r in rows] != tasks[: len(rows)]:
        raise ValueError(f"Task mismatch in {path}")
    for task in tasks[len(rows) :]:
        rows.append(fn(task))
        save(path, rows)
        print(f"{path.stem} {len(rows)}/{len(tasks)}", flush=True)
    if not rows:
        save(path, rows)
    return rows


def run_experiment(run, data, plan, out, stage):
    c = run.c
    initial = copy.deepcopy(run.net.state_dict())
    summary = out / "summary.json"
    report = json.loads(summary.read_text()) if summary.exists() else {}

    def evaluate(name, bank=None):
        run.switch(data["dev"])
        rows = collect(out / f"dev_{name}.json", plan["dev"], lambda k: run.evaluate(k, bank))
        report[name] = totals(rows)
        return rows

    flat = train(run, data["train"], plan["train"], "flat", out / "flat.pt", initial)
    save(out / "train_flat.json", flat)
    report["train_flat"] = totals(flat)
    table, candidates = summarize(flat, c.memory)
    save(out / "discovery.json", {"all_structures": table, "candidates": candidates})
    report["discovery"] = {
        "structures": len(table),
        "repeated": sum(x["tasks"] >= 2 for x in table),
        "candidates": [x["id"] for x in candidates],
    }
    save(summary, report)
    if stage == "discover":
        return report

    if stage in ("validate", "memory", "all"):
        run.switch(data["validation"])
        frequent = Bank(c.domain, candidates)
        checks = collect(
            out / "pairs.json",
            plan["validation"] if candidates else [],
            lambda k: run.validate_task(k, frequent),
        )
        decisions, accepted = confirm(candidates, checks, c.memory)
        save(out / "memory.json", {"decisions": decisions, "registered": accepted})
        report["validation"] = {
            "questions": len(checks),
            "registered": [e["id"] for e in accepted],
            "tokens": sum(
                row["free"]["tokens"] + sum(p["extra_tokens"] for p in row["pairs"].values())
                for row in checks
            ),
            "pairs": sum(len(row["pairs"]) for row in checks),
        }
        save(summary, report)
        if stage == "validate":
            return report

    baseline = evaluate("flat")
    if stage in ("memory", "all"):
        if candidates:
            freq = evaluate("frequency", frequent)
            report["frequency_minus_flat"] = paired(freq, baseline, c.seed)
        if accepted:
            verified = Bank(c.domain, accepted)
            full = evaluate("verified", verified)
            report["verified_minus_flat"] = paired(full, baseline, c.seed)
            report["verified_minus_frequency"] = paired(full, freq, c.seed)
            removed = accepted[0]["id"]
            verified.remove(removed)
            minus = evaluate("deleted", verified) if verified.items else baseline
            report["removed"] = removed
            report["verified_minus_deleted"] = paired(full, minus, c.seed)
            report["memory_status"] = "evaluated" if report["verified"]["selected"] else "no_hits"
        else:
            report["memory_status"] = "no_registered_structure" if candidates else "no_candidates"
        save(summary, report)

    if stage in ("tree", "all"):
        tree = train(run, data["train"], plan["train"], "eah", out / "tree.pt", initial)
        save(out / "train_tree.json", tree)
        report["train_tree"] = totals(tree)
        report["train_tree_minus_flat"] = paired(tree, flat, c.seed)
        report["tree_minus_flat"] = paired(evaluate("tree"), baseline, c.seed)
    save(summary, report)
    return report


def main(domain, argv=None):
    p = argparse.ArgumentParser(description=f"TreeMem {domain} 分阶段小实验")
    p.add_argument(
        "--stage",
        choices=("plan", "discover", "validate", "memory", "tree", "all"),
        default="discover",
    )
    p.add_argument(
        "--sizes", type=int, nargs=3, default=[250, 100, 150], metavar=("TRAIN", "VALID", "DEV")
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--input", type=Path, help="可选，使用本地训练题 JSONL")
    p.add_argument("--out", type=Path, default=Path("outputs/pilot"))
    p.add_argument("--offline", action="store_true", help="只加载本地模型")
    p.add_argument("--set", nargs="*", default=[], help="仓库配置覆盖，如 model.generation=1024")
    a = p.parse_args(argv)
    if min(a.sizes) < 1 or a.sizes[1] < 2:
        p.error("需要正数题量，验证集至少 2 题")
    c = config(
        domain,
        "A",
        [
            f"seed={a.seed}",
            "model.agent=" + os.getenv("AGENT_MODEL_ID", "Qwen/Qwen3-4B-Instruct-2507"),
            "model.router=" + os.getenv("ROUTER_MODEL_ID", "Qwen/Qwen3-4B-Base"),
            "train.depth=5",
            "train.group=4",
            "train.batch=5",
            "train.accumulate=1",
            "train.distributed=false",
            "memory.validation_source=heldout",
            "memory.candidates=3",
            "memory.frequency=3",
            "memory.min_tasks=8",
            f"model.offline={str(a.offline).lower()}",
            "model.template=math-v2" if domain == "math" else "model.template=v1",
            *a.set,
        ],
    )
    if (
        c.model.template not in ("math-v2", "v1")
        or c.model.backend != "hf"
        or c.memory.enabled
        or c.memory.validation_source != "heldout"
        or c.train.fixed_stop
        or c.infer.width != 1
        or (domain == "code" and c.model.template != "v1")
        or c.method != "flat"
        or c.memory.rule != "lcb"
    ):
        p.error("此对照固定为本地 HF、无库训练和独立配对验证，数学支持 v1 或 math-v2")
    with open_dict(c):
        c.model.normalize_state = True
    t = c.train
    t.tree_calls = t.group * t.depth
    t.decisions = c.infer.calls = c.infer.depth = t.depth
    t.rounds = (a.sizes[0] + t.batch - 1) // t.batch
    c.memory.validation_size = a.sizes[1]
    if t.group < 2 or c.memory.frequency < 1 or t.depth < 2:
        p.error("group 和 depth 至少为 2，frequency 至少为 1")
    data, plan = select(c, a.sizes, a.input)
    out = a.out / domain / str(c.seed)
    out.mkdir(parents=True, exist_ok=True)
    lock(out / "plan.json", plan)
    print(
        f"{domain} train/validation/dev={a.sizes} depth={t.depth} calls={t.tree_calls} → {out}",
        flush=True,
    )
    if a.stage == "plan":
        return
    seed_all(c.seed)
    run = Pilot(c, data["train"], torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    lock(out / "protocol.json", dict(**identity(run), warmup_tokens=run.meter["tokens"]))
    report = run_experiment(run, data, plan, out, a.stage)
    print(json.dumps(report, indent=2, ensure_ascii=False))
