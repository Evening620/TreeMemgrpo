"""Single-seed MATH training and held-out AIME 2025 evaluation."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from treemem.training.sampling import unique_batches

REPO = "opencompass/AIME2025"
PAPERS = ("AIME2025-I", "AIME2025-II")
GROUPS = 50
PER_GROUP = 100
BATCH = 10
INTERVAL = PER_GROUP // BATCH
ROUNDS = GROUPS * INTERVAL


def select_rows(rows):
    # The original test split also contains 5000 MATH test problems.
    selected = {}
    for key, row in rows.items():
        split = row["split"]
        if split == "test":
            if row["subset"] not in PAPERS:
                continue
            if row["repo"] != REPO or row["source_split"] != "test":
                raise ValueError(f"Unexpected AIME25 source: {key}")
        elif split == "train":
            if row["source_split"] != "train" or row["subset"] != "math":
                raise ValueError(f"Unexpected training source: {key}")
        selected[key] = row
    for paper in PAPERS:
        indices = [
            row["index"]
            for row in selected.values()
            if row["split"] == "test" and row["subset"] == paper
        ]
        if sorted(indices) != list(range(15)):
            raise ValueError(f"Expected 15 distinct {paper} tasks in the local manifest")
    return selected


def prepare(root, run, c):
    from treemem.config import digest
    from treemem.datasets.splits import fingerprint

    src = root / "data/math"
    base = Path(c.data) / "math"
    base.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((src / "manifest.json").read_text())
    meta = select_rows(manifest["rows"])
    keys = [k for k, v in meta.items() if v["split"] == "train"]
    plan = unique_batches(keys, c.seed, c.train.batch, c.train.rounds)
    for split in ("train", "dev", "validation", "audit", "test"):
        path = base / split
        if not path.exists():
            path.symlink_to(src / split, target_is_directory=True)
        if not path.samefile(src / split):
            raise ValueError(f"Wrong source: {path}")
    for key, row in meta.items():
        if row["split"] not in ("train", "test"):
            continue
        folder = base / row["split"]
        item = json.loads((folder / f"{key}.task").read_text())
        if (
            fingerprint(item["q"]) != key
            or digest(item) != row["public_hash"]
            or item["public"]["aime"] != (row["split"] == "test")
        ):
            raise ValueError(f"Invalid task: {key}")
        if not (folder / f"{key}.judge").is_file():
            raise FileNotFoundError(f"Missing judge for {key}")
    manifest["rows"] = meta
    for target, value in ((run / "plan.json", plan), (base / "manifest.json", manifest)):
        if target.exists() and json.loads(target.read_text()) != value:
            raise ValueError(f"Protocol drift at {target}")
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(value, indent=2))
        tmp.replace(target)
    print(f"MATH train={len(keys)}, selected={GROUPS * PER_GROUP}, AIME25=30", run / "plan.json")


def settings(root, run):
    from omegaconf import open_dict
    from treemem.config import config

    c = config(
        "math",
        "D",
        [
            "seed=42",
            "model.template=math-v4",
            "model.offline=true",
            "model.backend=hf",
            "sandbox.backend=seccomp",
            f"train.rounds={ROUNDS}",
            f"train.batch={BATCH}",
            "train.accumulate=1",
            "train.epochs=1",
            "train.dev_every=0",
            "memory.validation_source=all_wrong",
        ],
    )
    with open_dict(c):
        c.train.without_replacement = True
        c.train.rounds_per_group = INTERVAL
        c.model.normalize_state = True
    c.datasets.aime = REPO
    c.models = str(root / "models")
    c.data, c.logs = str(run / "data"), str(run / "logs")
    c.output, c.checkpoints = str(run / "outputs"), str(run / "checkpoints")
    return c


def report(rows, expected, step):
    if len(rows) != 30 or {r["task"] for r in rows} != set(expected):
        raise ValueError("AIME25 submissions incomplete or duplicated")
    if any(expected[r["task"]] != r["subset"] for r in rows):
        raise ValueError("AIME25 paper mismatch")
    result = dict(step=step, trained=step * BATCH, exceptions=sum("failure" in r for r in rows))
    for subset in (*PAPERS, "AIME2025"):
        group = [r for r in rows if subset == "AIME2025" or r["subset"] == subset]
        correct = sum(r["score"] for r in group)
        result[subset] = correct / len(group)
        print(
            f"训练题数={step * BATCH} {subset} accuracy={correct}/{len(group)} ({correct / len(group):.2%})",
            flush=True,
        )
    return result


def evaluate_group(c, step):
    from treemem.inference.evaluate import evaluate

    tag = f"D_{step * BATCH:04d}"
    evaluate(c, SimpleNamespace(split="test", tag=tag, source="D"), milestone=step)
    dest = Path(c.output) / "math" / tag / str(c.seed) / "test"
    meta = json.loads((Path(c.data) / "math/manifest.json").read_text())["rows"]
    expected = {k: v["subset"] for k, v in meta.items() if v["split"] == "test"}
    rows = list(map(json.loads, (dest / "predictions.jsonl").read_text().splitlines()))
    result = report(rows, expected, step)
    tmp = dest / "summary.tmp"
    tmp.write_text(json.dumps(result))
    tmp.replace(dest / "summary.json")


def schedule(output, step, launch):
    # A missing summary at the current boundary resumes evaluation before training.
    summaries = []
    for target in range(INTERVAL, ROUNDS + 1, INTERVAL):
        dest = output / "math" / f"D_{target * BATCH:04d}" / "42/test"
        summary = dest / "summary.json"
        if step < target:
            if summary.exists():
                raise ValueError(f"Results ahead of checkpoint: {dest}")
            launch("train", target)
            step = target
        if not summary.exists():
            if step != target:
                raise ValueError(f"Missing earlier evaluation: {dest}")
            launch("evaluate", target)
        row = json.loads(summary.read_text())
        if row["step"] != target or row["trained"] != target * BATCH:
            raise ValueError(f"Wrong summary: {summary}")
        summaries.append(row)
        tmp = output / "aime25.tmp"
        tmp.write_text("".join(json.dumps(x) + "\n" for x in summaries))
        tmp.replace(output / "aime25.jsonl")


def main(mode):
    import torch
    from treemem.training.checkpoint import path

    root = Path(os.environ["TREEMEM_FORMAL_DIR"]).resolve()
    run = root / "formal-v4-aime25-every100/seed42"
    c = settings(root, run)
    if mode == "prepare":
        prepare(root, run, c)
    elif mode == "train":
        from treemem.training.trainer import train

        train(c, resume=path(c).exists(), stop_after=int(sys.argv[2]))
    elif mode == "evaluate":
        evaluate_group(c, int(sys.argv[2]))
    elif mode in ("run", "test"):
        from treemem.config import digest
        from omegaconf import OmegaConf

        step = 0
        if path(c).exists():
            ck = torch.load(path(c), map_location="cpu", weights_only=False)
            step = ck["step"]
            if step != ck["global_step"] or ck["config_hash"] != digest(
                OmegaConf.to_container(c, resolve=True)
            ):
                raise ValueError("Incompatible formal V4 checkpoint")
            del ck
        if mode == "test":
            if not step or step % INTERVAL:
                raise ValueError("Test requires a checkpoint at a 100-question boundary")
            evaluate_group(c, step)
            return

        # Separate processes release GPU memory and isolate evaluation RNG and memory.
        def launch(action, target):
            subprocess.run(
                [sys.executable, "-m", "experiments.formal_v4", action, str(target)], check=True
            )

        schedule(Path(c.output), step, launch)
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    main(sys.argv[1])
