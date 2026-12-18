import json
import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from treemem.config import digest
from treemem.evaluators.judge import boxed


def fingerprint(q):
    return digest(re.sub(r"\s+", " ", unicodedata.normalize("NFC", q)).strip())


def partition(c, task):
    x = int(digest([c.split_seed, task])[:12], 16) / 16**12
    for weight, name in zip(c.fractions, ("train", "validation", "audit"), strict=True):
        if x < weight:
            return name
        x -= weight
    return "train" if c.domain == "alfworld" else "dev"


def sources(c):
    from datasets import load_dataset
    from huggingface_hub import dataset_info

    def rows(key, subset, split):
        repo = c.datasets[key]
        rev = dataset_info(repo, revision=c.datasets.revision).sha
        ds = load_dataset(repo, subset, split=split, revision=rev)
        for i, row in enumerate(ds):
            yield (
                row,
                dict(repo=repo, subset=subset or key, revision=rev, index=i, source_split=split),
            )

    if c.domain == "math":
        for subset in ("AIME2025-I", "AIME2025-II"):
            for row, meta in rows("aime", subset, "test"):
                yield (
                    meta,
                    dict(q=row["question"], public=dict(aime=True)),
                    dict(answer=str(row["answer"]).strip()),
                )
        for split in ("test", "train"):
            for row, meta in rows("math", None, split):
                ans = boxed(row["solution"]) or row.get("answer")
                if not ans:
                    raise ValueError(f"gold extraction failed {meta}, provide reviewed local JSONL")
                yield meta, dict(q=row["problem"], public=dict(aime=False)), dict(answer=ans)
    elif c.domain == "code":
        for subset, split in [
            ("lcbv5", "test"),
            ("codeforces", "test"),
            ("taco", "train"),
            ("primeintellect", "train"),
            ("lcbv5", "train"),
        ]:
            for row, meta in rows("code", subset, split):
                tests = json.loads(row["tests"])
                fn = (row.get("metadata") or {}).get("func_name")
                if isinstance(tests, dict):
                    fn = fn or tests.get("fn_name")
                    tests = [
                        dict(input=x, output=y)
                        for x, y in zip(tests["inputs"], tests["outputs"], strict=True)
                    ]
                if not tests or any("input" not in x or "output" not in x for x in tests):
                    raise ValueError(meta)
                public = dict(
                    starter=row.get("starter_code") or "",
                    fn=fn,
                    examples=row.get("public_tests") or [],
                )
                yield (
                    meta,
                    dict(q=row["problem"], public=public),
                    dict(hidden=tests, oracle=(row.get("solutions") or [None])[0]),
                )
    else:
        for split, source in [("valid_unseen", "test"), ("valid_seen", "dev"), ("train", "train")]:
            paths = sorted(Path(c.alf.root).glob(f"**/{split}/**/game.tw-pddl"))
            if not paths:
                raise FileNotFoundError(split)
            for path in paths:
                if "movable" in str(path) or "Sliced" in str(path):
                    continue
                traj = json.loads((path.parent / "traj_data.json").read_text())
                if not json.loads(path.read_text()).get("solvable"):
                    continue
                yield (
                    dict(
                        source_split=source,
                        subset=traj["task_type"],
                        revision=digest(path.read_text()),
                    ),
                    dict(game=str(path.resolve()), game_id="/".join(path.parts[-3:-1])),
                    {},
                )


def prepare(c):
    base = Path(c.data) / c.domain
    base.mkdir(parents=True, exist_ok=True)
    local = base / "input.jsonl"
    records = (
        sources(c)
        if not local.exists()
        else ((x["meta"], x["task"], x["judge"]) for x in map(json.loads, local.open()))
    )
    manifest = {}
    removed = []
    seen = {}
    for meta, item, label in records:
        source = meta["source_split"]
        task = digest(item["game_id"]) if "game" in item else fingerprint(item["q"])
        split = partition(c, task) if source == "train" else source
        if task in seen:
            if c.domain == "alfworld" or source != "train":
                raise ValueError(("duplicate protected task", meta))
            removed.append([task, meta])
            continue
        seen[task] = source
        dest = base / split
        dest.mkdir(exist_ok=True)
        if "game" in item:
            item.pop("game_id")
        else:
            if set(item) != {"q", "public"} or set(item["public"]) - {
                "aime",
                "starter",
                "fn",
                "examples",
            }:
                raise ValueError("unapproved public field")
        oracle = label.pop("oracle", None)
        for name, obj in [("task", item), ("judge", label), ("oracle", oracle)]:
            path = dest / f"{task}.{name}"
            path.write_text(json.dumps(obj, ensure_ascii=False))
            if name != "task":
                path.chmod(0o600)
        manifest[task] = dict(
            **meta,
            split=split,
            public_hash=digest(item),
            label_hash=digest(label),
            oracle_hash=digest(oracle),
        )
    if c.domain == "math" and sum(x["subset"].startswith("AIME") for x in manifest.values()) != 30:
        raise ValueError("need 30 AIME problems")
    if set(x["split"] for x in manifest.values()) != {
        "train",
        "validation",
        "dev",
        "audit",
        "test",
    }:
        raise ValueError("missing splits")
    tmp = base / "manifest.tmp"
    tmp.write_text(
        json.dumps(dict(rows=manifest, removed=removed, discovery="train", split_seed=c.split_seed))
    )
    os.replace(tmp, base / "manifest.json")


class Lookup:
    def __init__(self, base, meta, oracle=False):
        self.base, self.meta, self.oracle = base, meta, oracle

    @lru_cache(4)
    def __getitem__(self, key):
        info = self.meta[key]
        kind = "oracle" if self.oracle else "judge"
        row = json.loads((self.base / f"{key}.{kind}").read_text())
        if digest(row) != info["oracle_hash" if self.oracle else "label_hash"]:
            raise ValueError("judge changed")
        return row

    def get(self, key):
        return self[key]


class Split:
    def __init__(self, c, split):
        base = Path(c.data) / c.domain
        self.split = split
        self.manifest = json.loads((base / "manifest.json").read_text())
        self.meta = {k: v for k, v in self.manifest["rows"].items() if v["split"] == split}
        self.tasks = {}
        for k, v in self.meta.items():
            obj = json.loads((base / split / f"{k}.task").read_text())
            if digest(obj) != v["public_hash"]:
                raise ValueError("task changed")
            self.tasks[k] = obj
        if not self.tasks:
            raise ValueError(split)
        self.labels = Lookup(base / split, self.meta)
        self.oracles = Lookup(base / split, self.meta, True)
