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
        yield "D", "D", []
        yield "D", "multi", ["infer.width=2"]
    if group in ("baselines", "all"):
        for name in (
            ["single", "fixed", "prompted", "puppeteer", "flowevo", "A", "forest", "C"]
            + (["aflow"] if domain != "alfworld" else [])
            + dict(
                math=["majority", "magicore"], code=["mapcoder"], alfworld=["react", "stateflow"]
            )[domain]
        ):
            yield name, name, []
    if group in ("ablations", "all"):
        for name in "A B C fixed_width leaf entropy no_cost fixed_stop seq repair manual frequency mean full concat task structure".split():
            yield name, name, []
        for name in ("atomic", "no_recall", "weak", "noise"):
            opts = dict(
                atomic=["memory.execute=false"],
                no_recall=["memory.recall=false"],
                weak=["weak=N"],
                noise=["distractor=true"],
            )
            yield "D", name, opts[name]
        for order in ("shuffle", "delete", "both"):
            yield "D", order, ["memory.order=" + order]
        for v in grid.lambdas:
            yield "D", "lambda_" + str(v), [f"memory.lambda_struct={v}"]
        for d in grid.depths[domain]:
            for w in grid.widths:
                for mode in ("shared", "independent", "weak", "noise"):
                    extra = dict(
                        shared=[],
                        independent=["infer.independent=true"],
                        weak=["weak=N"],
                        noise=["distractor=true"],
                    )[mode]
                    yield "D", f"{mode}_{w}_{d}", [f"infer.width={w}", f"infer.depth={d}"] + extra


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
                if invoke("train", "pilot", []) and invoke("validate_memory", "pilot", []):
                    if not args.dry_run:
                        selections = json.loads(
                            (
                                Path(defaults.output)
                                / domain
                                / "pilot"
                                / str(seed)
                                / "dev/selection.json"
                            ).read_text()
                        )
                    if not selections:
                        print(
                            "No supported dev positives. Using declared defaults and recording missing calibration."
                        )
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
                if c.method in ("flat", "forest", "eah", "puppeteer") and name not in trained:
                    if not invoke("train", name, params):
                        continue
                    trained.add(name)
                    if name in (
                        "D",
                        "no_cost",
                        "fixed_stop",
                        "manual",
                        "frequency",
                        "mean",
                        "seq",
                        "repair",
                    ):
                        invoke("audit_memory", name, params)
                opts = {v.split("=", 1)[0]: v for v in params + extra}
                invoke("evaluate", name, list(opts.values()), tag)
    if errors:
        raise SystemExit(f"failed jobs: {errors}")


if __name__ == "__main__":
    main()
