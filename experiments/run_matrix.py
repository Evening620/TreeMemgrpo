"""Schedule training, calibration, audit and frozen deployment as separate jobs."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from omegaconf import OmegaConf as O

from treemem.config import config, digest, record
from treemem.training.checkpoint import path


def plan(domain, group, grid):
    if group in ("main", "all", "ablations"):
        for name in grid.main:
            yield name, name, []
    if group in ("baselines", "all"):
        for name in list(grid.baselines) + list(grid.domain_baselines[domain]):
            yield name, name, []
    if group in ("ablations", "all"):
        for name in list(grid.retrain) + list(grid.deployment):
            yield name, name, []
        for v in grid.lambdas:
            yield "D", "lambda_" + str(v), [f"memory.lambda_struct={v}"]
        for d in grid.depths[domain]:
            for w in grid.widths:
                for mode in grid.width_sweep:
                    yield mode, f"{mode}_{w}_{d}", [f"infer.width={w}", f"infer.depth={d}"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=["main", "baselines", "ablations", "all"])
    p.add_argument("--domain")
    p.add_argument("--seed", type=int)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--set", nargs="*", default=[])
    args = p.parse_args()
    grid = O.load("configs/experiments/matrix.yaml")
    errors = []
    for domain in [args.domain] if args.domain else grid.domains:
        for seed in [args.seed] if args.seed is not None else grid.seeds:
            common = args.set + [f"seed={seed}"]
            defaults = config(domain, "D", common)

            def invoke(entry, name, opts, tag=None):
                c = config(domain, name, common + opts)
                base = Path(c.output) / domain / (tag or name) / str(seed)
                marker = base / (entry + ".done")
                signature = digest(O.to_container(c, resolve=True))
                if (
                    marker.is_file()
                    and marker.read_text() == signature
                    and (entry != "train" or path(c).exists())
                    and (entry != "evaluate" or (base / "test/complete").exists())
                ):
                    return True
                for attempt in range(grid.retries + 1):
                    cmd = [sys.executable, "-m", "experiments." + entry]
                    if entry == "train" and int(os.getenv("NUM_GPUS", 1)) > 1:
                        cmd = [
                            "accelerate",
                            "launch",
                            "--multi_gpu",
                            "--num_processes",
                            os.environ["NUM_GPUS"],
                            "-m",
                            "experiments.train",
                        ]
                    cmd += [domain, "--variant", name]
                    if tag:
                        cmd += ["--tag", tag]
                    if entry == "train" and path(c).exists():
                        cmd += ["--resume"]
                    cmd += ["--set"] + common + opts
                    print(" ".join(cmd), flush=True)
                    if args.dry_run:
                        return True
                    status = subprocess.run(cmd).returncode
                    record(Path(c.logs) / "jobs.jsonl", command=cmd, status=status, attempt=attempt)
                    if status == 0:
                        marker.parent.mkdir(exist_ok=True, parents=True)
                        marker.write_text(signature)
                        return True
                    if attempt < grid.retries:
                        time.sleep(2**attempt)
                errors.append(cmd)
                return False

            selections = {}
            if args.group != "baselines":
                if not invoke("train", "pilot", []) or not invoke("validate_memory", "pilot", []):
                    # A failed calibration job must not silently become a default-D run.
                    continue
                if args.dry_run:
                    print(
                        "Preview only. Calibration parameters will be selected on dev at runtime."
                    )
                else:
                    selection = (
                        Path(defaults.output) / domain / "pilot" / str(seed) / "dev/selection.json"
                    )
                    selections = json.loads(selection.read_text())
                    if not selections:
                        print("No supported dev positives. Using declared defaults.")
                    else:
                        print("Pilot selection:", selections.get("dual"), flush=True)
            trained = set()
            for name, tag, extra in plan(domain, args.group, grid):
                c = config(domain, name, common)
                mode = c.memory.mode
                params = []
                if c.memory.enabled and mode in selections:
                    choice = selections[mode]
                    params = [
                        f"memory.threshold={choice['threshold']}",
                        f"memory.lambda_struct={choice['weight']}",
                    ]
                source = c.get("checkpoint_source", name)
                if c.method in ("flat", "forest", "eah", "puppeteer") and source not in trained:
                    if not invoke("train", source, params):
                        continue
                    trained.add(source)
                    if source in (
                        "D",
                        "no_cost",
                        "fixed_stop",
                        "manual",
                        "frequency",
                        "mean",
                        "seq",
                        "repair",
                    ):
                        invoke("audit_memory", source, params)
                opts = {v.split("=", 1)[0]: v for v in params + extra}
                invoke("evaluate", name, list(opts.values()), tag)
    if errors:
        raise SystemExit(f"failed jobs: {errors}")


if __name__ == "__main__":
    main()
