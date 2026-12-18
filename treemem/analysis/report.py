import json
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from treemem.config import config, digest


def bootstrap(values, n=10000, seed=42):
    x = np.asarray(values, float)
    if len(x) < 2:
        raise ValueError("need independent tasks")
    rng = np.random.default_rng(seed)
    means = []
    for i in range(0, n, 128):
        means.extend(rng.choice(x, (min(128, n - i), len(x))).mean(1))
    return [float(x.mean()), *np.quantile(means, [0.025, 0.975]).tolist()]


def table(dest, name, frame):
    if frame.empty:
        print("missing", name)
        return
    frame.to_csv(dest / (name + ".csv"), index=False)
    frame.to_parquet(dest / (name + ".parquet"), index=False)
    frame.to_json(dest / (name + ".jsonl"), orient="records", lines=True, force_ascii=False)
    (dest / (name + ".tex")).write_text(
        frame.to_latex(index=False, escape=True, float_format="%.4f")
    )


def read(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def predictions(c):
    for path in sorted(Path(c.output).glob("*/*/*/test/predictions.jsonl")):
        if not path.with_name("complete").exists():
            raise ValueError("partial run " + str(path))
        domain, variant, seed = path.parts[-5:-2]
        meta = json.loads(path.with_name("meta.json").read_text())
        cfg = meta["config"]
        budget = {k: cfg["infer"][k] for k in ("tokens", "calls", "aggregations")}
        for row in read(path):
            costs = row["costs"]
            if any(costs[k] > budget[k] for k in ("tokens", "calls")):
                raise ValueError(path)
            costs.update(
                recall_rate=costs["recalls"] / max(1, costs["routes"]),
                selection_rate=costs["macros"] / max(1, costs["recalls"]),
                repair_success=costs["repaired"] / costs["repairs"] if costs["repairs"] else None,
            )
            yield dict(
                domain=domain,
                variant=variant,
                seed=int(seed),
                manifest=meta["manifest_hash"],
                budget=digest(budget),
                task=row["task"],
                subset=row["subset"],
                score=row["score"],
                latency=row["latency"],
                compile=int(row["error"] == "compile"),
                timeout=row["timeout"],
                failure=int("failure" in row),
                width=cfg["infer"]["width"],
                depth=cfg["infer"]["depth"],
                weight=cfg["memory"]["lambda_struct"],
                invalid_rate=costs["invalid_commands"] / max(1, costs["steps"]),
                invalid_call_rate=costs["invalid_calls"] / max(1, costs["calls"]),
                **costs,
            )


def analyze():
    c = config("math")
    dest = Path(c.results)
    dest.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(predictions(c))
    if frame.empty:
        raise SystemExit("缺少完整真实评测结果")
    grid = OmegaConf.load("configs/experiments/matrix.yaml")
    if frame.groupby("domain")[["manifest", "budget"]].nunique().max().max() > 1:
        raise ValueError("incomparable data or budgets")
    if frame.duplicated(["domain", "variant", "seed", "task"]).any():
        raise ValueError("duplicate episode")
    frame = pd.concat(
        [
            frame,
            frame[frame.subset.str.startswith("AIME")].assign(subset="AIME30"),
            frame[frame.domain == "alfworld"].assign(subset="overall"),
        ]
    )
    table(dest, "tasks", frame)
    keys = ["domain", "subset", "variant"]
    per_seed = (
        frame.groupby(keys + ["seed"])
        .agg(score=("score", "mean"), correct=("score", "sum"), n=("task", "size"))
        .reset_index()
    )
    if (per_seed[per_seed.subset == "AIME30"].n != 30).any():
        raise ValueError("AIME denominator")
    table(dest, "runs", per_seed)
    main = (
        frame.groupby(keys + ["task"])
        .mean(numeric_only=True)
        .groupby(keys)
        .mean()
        .drop(columns="seed")
        .reset_index()
    )
    main = main.merge(
        per_seed.groupby(keys)
        .agg(
            seed_sd=("score", "std"),
            seeds=("seed", "size"),
            correct=("correct", "mean"),
            n=("n", "min"),
        )
        .reset_index()
    )
    main["metric"] = main.domain.map(dict(code="Pass@1", math="Accuracy", alfworld="First attempt"))
    table(dest, "all_ablations", main)
    for name, allowed in dict(
        main="single fixed prompted puppeteer aflow flowevo A forest C D multi majority magicore mapcoder react stateflow",
        factorial="A B C D",
        dual="full concat task structure D",
        types="C seq repair D",
    ).items():
        table(dest, name, main[main.variant.isin(allowed.split())])
    gains = []
    for (domain, subset), group in frame.groupby(["domain", "subset"]):
        paired = group.pivot(index=["task", "seed"], columns="variant", values="score")

        def compare(label, terms):
            if not set(terms) <= set(paired):
                return
            data = paired[list(terms)]
            if data.isna().any().any():
                print("unpaired", domain, subset, label)
                return
            diff = sum(data[k] * v for k, v in terms.items()).groupby(level=0).mean()
            if len(diff) < 2:
                return
            gain, lo, hi = bootstrap(diff, grid.bootstrap)
            gains.append(
                dict(
                    domain=domain,
                    subset=subset,
                    contrast=label,
                    gain=gain,
                    lower=lo,
                    upper=hi,
                    n=len(diff),
                )
            )

        for k in paired:
            if k != "D":
                compare("D-" + k, {"D": 1, k: -1})
        for k in paired:
            if k.startswith(("weak_", "noise_", "independent_")):
                other = "shared_" + k.split("_", 1)[1]
                compare(other + "-" + k, {other: 1, k: -1})
        compare("C-A", dict(C=1, A=-1))
        compare("B-A", dict(B=1, A=-1))
        compare("interaction", dict(D=1, C=-1, B=-1, A=1))
    table(dest, "paired", pd.DataFrame(gains))
    for source, files in [
        (c.logs, ["rounds", "trees", "memory", "stages", "failure_pool"]),
        (c.output, ["retrieval", "halting"]),
    ]:
        for name in files:
            rows = []
            pattern = "*/*/*/" + ("audit/" if source == c.output else "") + name + ".jsonl"
            for path in Path(source).glob(pattern):
                domain, variant, seed = path.relative_to(source).parts[:3]
                for row in read(path):
                    rows.append(
                        dict(
                            domain=domain,
                            variant=variant,
                            seed=int(seed),
                            **{k: v for k, v in row.items() if not isinstance(v, (dict, list))},
                        )
                    )
            data = pd.DataFrame(rows)
            if data.empty:
                print("missing", name)
                continue
            table(dest, name, data)
            if name == "memory":
                if "rescued_tasks" in data:
                    recoveries = data[data.source.eq("all_wrong")]
                    table(
                        dest,
                        "recovery_validation",
                        recoveries.groupby(["domain", "variant", "kind", "seed"])
                        .agg(
                            attempts=("id", "size"),
                            registered=("accepted", "sum"),
                            mean_eligible_tasks=("n", "mean"),
                            mean_rescued_tasks=("rescued_tasks", "mean"),
                            mean_gain=("mean", "mean"),
                        )
                        .reset_index(),
                    )
                data["sequential"] = data.kind.eq("sequential")
                data["repair"] = data.kind.eq("repair")
                accepted = data[data.accepted]
                if not accepted.empty:
                    table(
                        dest,
                        "composition",
                        accepted.groupby(["domain", "variant"])
                        .agg(
                            sequential_share=("sequential", "mean"), repair_share=("repair", "mean")
                        )
                        .reset_index(),
                    )
                table(
                    dest,
                    "library",
                    data.groupby(["domain", "variant", "kind"])
                    .agg(
                        count=("id", "size"),
                        diversity=("id", "nunique"),
                        registration=("accepted", "mean"),
                        tasks=("n", "mean"),
                        gain=("mean", "mean"),
                        lcb=("lcb", "mean"),
                    )
                    .reset_index(),
                )
            if name == "retrieval":
                table(
                    dest,
                    "recall",
                    data.groupby(["domain", "variant", "mode", "weight", "order"])
                    .agg(
                        coverage=("applicable", "mean"),
                        no_good=("recall", lambda x: x.isna().mean()),
                        recall=("recall", "mean"),
                        at_k=("at_k", "mean"),
                        filtered=("filtered", "mean"),
                        switch=("switch", "mean"),
                        changed=("changed", "mean"),
                        difference=("paired_change", "mean"),
                    )
                    .reset_index(),
                )
