import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf as O


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def record(path, **row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        print(json.dumps(row, ensure_ascii=False, default=str, allow_nan=False), file=stream)


def config(domain: str, variant="D", overrides=()):
    files = [
        "default",
        "models/default",
        "training/default",
        "inference/default",
        "domains/" + domain,
    ]
    variants = [
        Path("configs") / folder / f"{variant}.yaml"
        for folder in ("baselines", "ablations", "inference")
    ]
    matches = [p for p in variants if p.is_file()]
    if variant == "default" or len(matches) != 1 or not variant.isidentifier():
        raise ValueError(f"missing or ambiguous variant: {variant}")
    overlay = O.load(matches[0])
    if overlay.get("checkpoint_source") == "D":
        files.append("ablations/D")
    cfg = O.merge(*(O.load(f"configs/{f}.yaml") for f in files), overlay)
    cfg.manual = []
    if variant == "manual":
        cfg.manual = cfg.manual_by_domain[domain]
        del cfg.manual_by_domain
    if domain == "math" and "MATH_SANDBOX" in os.environ:
        cfg.sandbox.backend = os.environ["MATH_SANDBOX"]
    env = dict(
        MODEL_DIR="models",
        DATA_DIR="data",
        OUTPUT_DIR="output",
        CHECKPOINT_DIR="checkpoints",
        LOG_DIR="logs",
        DTYPE="model.dtype",
        ROUTER_MODEL_ID="model.router",
        AGENT_MODEL_ID="model.agent",
        EMBEDDING_MODEL_ID="model.embedding",
        WEAK_MODEL_ID="model.weak",
        VLLM_ENDPOINT="model.endpoint",
        BATCH_SIZE="train.batch",
        GRADIENT_ACCUMULATION_STEPS="train.accumulate",
        ALFWORLD_DATA="alf.root",
        ALF_PYTHON="alf.python",
    )
    for key, target in env.items():
        if key in os.environ:
            O.update(cfg, target, type(O.select(cfg, target))(os.environ[key]))
    cfg.name = variant
    O.set_struct(cfg, True)
    c = O.merge(cfg, O.from_dotlist(list(overrides)))
    m, t = c.memory, c.train
    if (m.rule == "manual") != (variant == "manual") or bool(c.manual) != (variant == "manual"):
        raise ValueError("manual sequences are exclusive to --variant manual")
    if any(
        not O.is_list(seq)
        or len(seq) not in m.lengths
        or any(x not in ("P", "N", "C", "V", "R") for x in seq)
        for seq in c.manual
    ):
        raise ValueError("invalid manual sequence")
    if not (
        c.domain == domain
        and c.name == variant
        and c.sandbox.backend in ("docker", "seccomp")
        and m.order in ("original", "shuffle", "delete", "both")
        and 0 <= t.lambda_c < 1
        and 0 <= m.lambda_struct <= 1
        and m.tau_n > 0
        and 0 < m.gamma <= 1
        and m.min_tasks >= 2
        and m.validation_source in ("all_wrong", "heldout")
        and m.rule in ("lcb", "mean", "manual", "frequency")
        and 1 <= m.min_rescued_tasks <= m.validation_size
        and m.min_tasks <= m.validation_size
        and m.candidates > 0
        and 1 <= t.root_min <= t.root_max
        and c.model.backend in ("hf", "vllm", "api")
        and c.method
        in (
            "eah",
            "forest",
            "flat",
            "puppeteer",
            "single",
            "fixed",
            "prompted",
            "aflow",
            "flowevo",
            "majority",
            "magicore",
            "mapcoder",
            "react",
            "stateflow",
        )
        and m.mode in ("task", "structure", "dual", "concat", "full")
        and t.mixed in ("no", "bf16", "fp16")
        and 0 < t.mass <= 1
        and 0 <= t.tail <= 1
        and 0 < c.infer.halt <= 1
        and min(
            t.epochs,
            t.rounds,
            t.tree_calls,
            t.batch,
            t.accumulate,
            t.decisions,
            m.k,
            m.every,
            c.infer.calls,
            c.infer.depth,
        )
        > 0
        and c.infer.width >= 1
        and t.depth > 0
        and 0 < m.delta < 1
        and 0 <= t.alpha <= 1
    ):
        raise ValueError("invalid protocol")
    return c


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("domain", choices=["math", "code", "alfworld"])
    p.add_argument("--variant", default="D")
    p.add_argument("--source")
    p.add_argument("--tag")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--split", choices=["dev", "test"], default="test")
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args()
    return config(a.domain, a.variant, a.set), a
