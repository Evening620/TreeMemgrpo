import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from treemem.analysis.report import read
from treemem.config import config


def main():
    c = config("math")
    root = Path(c.results)
    if not (root / "tasks.parquet").exists():
        raise SystemExit("缺少真实评测汇总")
    plt.rcParams.update(
        {
            "font.size": 9,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    def save(name):
        plt.tight_layout()
        for fmt in ("png", "svg", "pdf"):
            plt.savefig(root / f"{name}.{fmt}", dpi=320, bbox_inches="tight")
        plt.close()

    def get(name):
        path = root / (name + ".parquet")
        if path.exists():
            return pd.read_parquet(path)
        print("missing", name)
        return pd.DataFrame()

    def curve(df, name, x, y, hue):
        if df.empty or y not in df or df[y].isna().all():
            print("missing", name)
            return
        plt.figure(figsize=(5.5, 3.4))
        for label, g in df.groupby(hue):
            d = g.groupby(x)[y].mean().sort_index()
            plt.plot(
                d.index, d.values, label=str(label), marker="o" if len(d) < 12 else None, lw=1.5
            )
        plt.xlabel(x.replace("_", " "))
        plt.ylabel(y.replace("_", " "))
        plt.legend(fontsize=7, bbox_to_anchor=(1.01, 1))
        save(name)

    for (domain, subset), g in get("tasks").groupby(["domain", "subset"]):
        prefix = domain + "_" + subset + "_"
        sweep = g[g.variant.str.startswith(("shared_", "independent_", "weak_", "noise_"))].copy()
        sweep["method"] = sweep.variant.str.split("_").str[0]
        sweep["series"] = sweep.method + " W=" + sweep.width.astype(str)
        curve(sweep, prefix + "depth", "depth", "score", "series")
        curve(
            sweep.groupby(["series", "depth"], as_index=False)[["score", "tokens"]].mean(),
            prefix + "cost",
            "tokens",
            "score",
            "series",
        )
        curve(sweep[sweep.method == "shared"], prefix + "width", "width", "score", "depth")
        curve(
            g[g.variant.str.startswith("lambda_")], prefix + "lambda", "weight", "score", "domain"
        )
    for name in ["rounds", "trees", "memory", "halting", "recall"]:
        data = get(name)
        if data.empty:
            continue
        for domain, g in data.groupby("domain"):
            if name == "rounds":
                curve(g, domain + "_convergence", "step", "value", "variant")
                curve(g, domain + "_library", "step", "size", "variant")
                costs = g.groupby("variant")[["sampling", "screening", "update"]].sum()
                stages = get("stages")
                if not stages.empty:
                    costs = costs.join(
                        stages[stages.domain == domain]
                        .groupby(["variant", "stage"])
                        .seconds.sum()
                        .unstack()
                    )
                costs.plot.barh(stacked=True)
                plt.xlabel("Seconds")
                save(domain + "_training_cost")
            if name == "trees":
                curve(g, domain + "_branches", "step", "branches", "variant")
            if name == "memory" and g.lcb.notna().any():
                plt.hist(g.lcb.dropna(), bins=25)
                plt.xlabel("One-sided lower bound")
                plt.ylabel("Candidates")
                save(domain + "_lcb")
            if name == "halting":
                g.groupby("variant")[["early", "redundant"]].mean().plot.bar()
                save(domain + "_halting")
            if name == "recall":
                g[g["mode"] == "dual"].groupby("order").difference.mean().plot.bar()
                plt.ylabel("Paired recall change")
                save(domain + "_order")
    seen = set()
    for path in sorted(Path(c.output).glob("*/D/*/test/predictions.jsonl")):
        for x in read(path):
            key = (path.parts[-5], x["score"])
            if key in seen or not x["trace"]:
                continue
            seen.add(key)
            records = x["trace"][:15]
            fig, ax = plt.subplots(figsize=(8, len(records) * 0.68 + 1))
            ax.set_axis_off()
            ax.set_title(f"{key[0]}   {x['task'][:12]}   score {key[1]}")
            for i, h in enumerate(records):
                ax.text(
                    0.01,
                    1 - (i + 0.6) / len(records),
                    f"{i + 1}  {h['role']}  "
                    + textwrap.shorten(str(h.get("feedback") or h.get("output")), width=85),
                    bbox=dict(boxstyle="round,pad=0.4", facecolor="#eef5fa", edgecolor="#4580a0"),
                )
            save(f"trace_{key[0]}_{key[1]}")


if __name__ == "__main__":
    main()
