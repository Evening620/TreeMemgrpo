"""Select distinct tasks, without using any official test questions."""

import json
import random
from pathlib import Path
from types import SimpleNamespace

from treemem.config import digest
from treemem.datasets.splits import Split, fingerprint
from treemem.evaluators.judge import boxed


def read_local(path, domain):
    pool = {}
    with path.open() as f:
        for line in f:
            x = json.loads(line)
            if x.get("split", "train") != "train":
                continue
            q = x["problem"]
            if not q.strip():
                raise ValueError("Empty problem")
            if domain == "math":
                a = x.get("answer")
                answer = str(a).strip() if a is not None else boxed(x["solution"])
                if not answer:
                    raise ValueError("Missing answer")
                label = {"answer": boxed(answer) or answer}
                public = {"aime": False}
            else:
                cases = x["tests"]
                if isinstance(cases, str):
                    cases = json.loads(cases)
                fn = x.get("fn") or (x.get("metadata") or {}).get("func_name")
                if isinstance(cases, dict):
                    fn = fn or cases.get("fn_name")
                    cases = [
                        {"input": i, "output": o}
                        for i, o in zip(cases["inputs"], cases["outputs"], strict=True)
                    ]
                if not cases or any(not {"input", "output"} <= t.keys() for t in cases):
                    raise ValueError("Expected nonempty input/output tests")
                public = {
                    "fn": fn,
                    "starter": x.get("starter_code") or "",
                    "examples": x.get("public_tests") or [],
                }
                label = {"hidden": cases}
            key = fingerprint(q)
            pool.setdefault(key, ({"q": q, "public": public}, label, x.get("oracle")))
    return pool


def select(c, sizes, path):
    rng = random.Random(c.seed)
    if path:
        pool = read_local(path, c.domain)
        manifest = digest(pool)
        available = sorted(pool)
        rng.shuffle(available)
    data, plan = {}, {}
    seen = set()
    for split, n in zip(("train", "validation", "dev"), sizes, strict=True):
        if path:
            keys, available = available[:n], available[n:]
            data[split] = SimpleNamespace(
                split=split,
                tasks={k: pool[k][0] for k in keys},
                labels={k: pool[k][1] for k in keys},
                oracles={k: pool[k][2] for k in keys},
                manifest=manifest,
            )
        else:
            if not (Path(c.data) / c.domain / "manifest.json").is_file():
                raise FileNotFoundError(
                    f"Missing {c.data}/{c.domain}/manifest.json. Set DATA_DIR or --input."
                )
            ds = data[split] = Split(c, split)
            keys = sorted(k for k, v in ds.tasks.items() if not v["public"].get("aime"))
            rng.shuffle(keys)
            keys = keys[:n]
        if len(keys) != n:
            raise ValueError(f"{split}: need {n} distinct questions, found {len(keys)}")
        for k in keys:
            qid = fingerprint(data[split].tasks[k]["q"])
            if qid in seen or qid != k:
                raise ValueError(f"Duplicate question or mismatched fingerprint: {k}")
            seen.add(qid)
        plan[split] = keys
    return data, plan
