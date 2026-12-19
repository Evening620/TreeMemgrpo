import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from treemem.agents.registry import ROLES, prompt
from treemem.config import digest


def identity(r):
    c = r.c
    resolved = OmegaConf.to_container(c, resolve=True)
    return dict(
        config=resolved,
        config_hash=digest(resolved),
        manifest_hash=digest(r.data.manifest),
        prompts={k: digest(prompt(c.domain, k)) for k in (*ROLES, "Agg")},
        revisions=r.revisions,
    )


def path(c, source=None):
    return Path(c.checkpoints) / c.domain / (source or c.name) / str(c.seed) / "latest.pt"


def atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def save(r, opt, scheduler, step, history, sampler, global_step, scaler, *, failure_pool=None):
    atomic(
        path(r.c),
        dict(
            **identity(r),
            net=r.net.state_dict(),
            optimizer=opt.state_dict(),
            scheduler=scheduler.state_dict(),
            scaler=scaler.state_dict(),
            step=step,
            global_step=global_step,
            history=history,
            sampler=sampler.getstate(),
            memory=r.lib,
            failure_pool=failure_pool,
            manifest=r.data.manifest,
            python=random.getstate(),
            numpy=np.random.get_state(),
            torch=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state_all(),
        ),
    )


def load(r, source=None, resume=None):
    # Only checkpoints produced in this trusted experiment directory.
    ck = torch.load(path(r.c, source), map_location="cpu", weights_only=False)
    info = identity(r)
    if any(ck[k] != info[k] for k in ["prompts", "manifest_hash"]) or any(
        ck["revisions"][k] != v for k, v in info["revisions"].items() if k != "weak"
    ):
        raise ValueError("incompatible checkpoint")
    if ck["memory"].domain != r.c.domain:
        raise ValueError("domain mismatch")
    saved_memory = ck["config"]["memory"]
    if saved_memory["enabled"] and saved_memory["rule"] in ("lcb", "mean"):
        source_mode = saved_memory.get("validation_source", "heldout")
        if source_mode != r.c.memory.validation_source:
            raise ValueError(
                f"checkpoint used memory.validation_source={source_mode}; use that mode or a new run directory"
            )
    r.net.load_state_dict(ck["net"])
    r.lib = ck["memory"]
    if resume:
        expected = info["config"]
        # Earlier configurations included unused manual lists and the auxiliary
        # interpreter even when neither could affect the current training run.
        if saved_memory["rule"] != "manual" and not expected["manual"]:
            expected["manual"] = ck["config"].get("manual", [])
        if r.c.domain != "alfworld":
            expected["alf"]["python"] = ck["config"]["alf"]["python"]
        if "validation_source" not in saved_memory:
            # Legacy runs used the held-out split. Do not silently invent a failure queue.
            expected["memory"].pop("validation_source")
            expected["memory"].pop("min_rescued_tasks")
        if ck["config_hash"] != digest(expected):
            raise ValueError("resume config drift")
        opt, scheduler, sampler, scaler = resume
        opt.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        sampler.setstate(ck["sampler"])
        scaler.load_state_dict(ck["scaler"])
        random.setstate(ck["python"])
        np.random.set_state(ck["numpy"])
        torch.set_rng_state(ck["torch"])
        torch.cuda.set_rng_state_all(ck["cuda"])
    return ck
