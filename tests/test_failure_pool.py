"""Deterministic tests for pooled registration. No real model, dataset or game."""

import random
from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from treemem.config import config
from treemem.environments.state import State
from treemem.memory.failures import FailurePool, all_wrong, use_failure_pool
from treemem.memory.library import Library, Macro
from treemem.memory.validation import paired, validate
from treemem.models.frozen import Exhausted
from treemem.training.checkpoint import load, save


def failed(task):
    return dict(task=task, leaf_rewards=[0.0, 0.0], version=1)


def test_only_latest_complete_all_wrong_result_counts():
    pool = FailurePool()
    train = {"a", "b"}
    pool.observe([failed("a"), dict(failed("b"), leaf_rewards=[0.0, 1e-12])], 1, train)
    pool.observe([failed("a")], 2, train)
    assert list(pool.entries) == ["a"]
    assert pool.entries["a"]["failed_step"] == 2
    pool.observe([dict(failed("a"), leaf_rewards=[0.0, 0.8])], 3, train)
    assert not pool.entries
    with pytest.raises(ValueError):
        pool.observe([failed("test")], 4, train)
    for invalid in ([], [float("nan")], [-1.0]):
        with pytest.raises(ValueError):
            all_wrong(invalid)


def test_rotation_independent_of_rank_order():
    rows = [failed(k) for k in "abcd"]
    p, q = FailurePool(), FailurePool()
    p.observe(rows, 1, set("abcd"))
    q.observe(reversed(rows), 1, set("abcd"))
    first = p.sample(2, 2, 42)
    assert first == q.sample(2, 2, 42)
    second = p.sample(2, 3, 42)
    assert not set(first).intersection(second)
    assert set(first) | set(second) == set("abcd")
    assert len(p.sample(8, 4, 42)) == 4
    assert all(x["last_sampled"] == 2 for x in first.values())


def toy(free_reward=0.0, complete=True):
    c = config("math", overrides=["memory.min_tasks=2", "memory.validation_size=3"])
    r = SimpleNamespace(c=c, lib=Library("math"), meter=Counter())
    r.data = SimpleNamespace(split="train", tasks={k: {} for k in "abc"}, manifest={})
    r.start = lambda key: State(key, "math", key)
    r.judge = SimpleNamespace(
        split="train", reward=lambda s, c: 0.8 if s.answer == "macro" else free_reward
    )
    r.enc = SimpleNamespace(
        revision="unit", encode=lambda texts, kind: [torch.tensor([1.0, 0.0]) for _ in texts]
    )

    def macro(s, a, depth):
        assert s.cost == 0 and not s.answer
        s.cost += 2
        s.replace("macro")
        return complete

    def decide(s, depth, training, exclude):
        if s.answer:
            return None
        return SimpleNamespace(ids=("N",), old=torch.ones(1))

    def advance(s, action, depth, commit):
        assert s.cost == 0 and action == "N"
        s.replace("free")

    r.macro, r.decide, r.advance = macro, decide, advance
    pool = FailurePool()
    pool.observe([failed(k) for k in r.data.tasks], 1, r.data.tasks)
    return r, pool


def test_registration_requires_real_rescue_and_task_count():
    r, pool = toy()
    a = Macro("math", ("P", "N"))
    r.lib.observations[a.roles] = [(1.0, 2, {"task": "c"})]
    batch = pool.sample(3, 2, 42)
    lib, log = validate(r, list(batch), [a], failure_batch=batch)
    assert a.id not in r.lib.items and lib.items[a.id] is a
    assert log[0]["accepted"] and log[0]["rescued_tasks"] == 2
    assert log[0]["excluded_tasks"] == 1 and log[0]["n"] == 2
    assert {row["task"] for row in a.raw} == {"a", "b"}
    assert all(row["failure"]["leaves"] == 2 for row in a.raw)
    assert a.pairs[0]["n"] == 2


@pytest.mark.parametrize(
    "free,complete,reason", [(0.7, True, "no_rescue"), (0.8, True, "gain"), (0.0, False, "gain")]
)
def test_cost_only_win_tie_and_incomplete_macro_do_not_register(free, complete, reason):
    r, pool = toy(free, complete)
    batch = pool.sample(2, 2, 42)
    lib, log = validate(r, list(batch), [Macro("math", ("P", "N"))], failure_batch=batch)
    assert lib is r.lib and not lib.items and not log[0]["accepted"] and log[0]["reason"] == reason


def test_free_overflow_cannot_create_rescue():
    r, pool = toy()
    batch = pool.sample(2, 2, 42)

    def exceed(*args, **kwargs):
        raise Exhausted

    r.advance = exceed
    lib, log = validate(r, list(batch), [Macro("math", ("P", "N"))], failure_batch=batch)
    assert lib is r.lib and log[0]["rescued_tasks"] == 0
    assert log[0]["reason"] == "overflow"


def test_registration_is_scoped_to_selected_train_tasks():
    r, pool = toy()
    a = Macro("math", ("P", "N"))
    batch = pool.sample(1, 2, 42)
    assert validate(r, list(batch), [a], failure_batch=batch) == (r.lib, [])
    with pytest.raises(PermissionError):
        validate(r, list(r.data.tasks), [a], failure_batch=batch)
    with pytest.raises(PermissionError):
        paired(r, r.start("a"), a, 1)
    for split in ("dev", "test", "audit", "validation"):
        r.judge.split = r.data.split = split
        with pytest.raises(PermissionError):
            validate(r, list(batch), [a], failure_batch=batch)


def test_heldout_mode_and_nonpaired_controls():
    r, _ = toy(0.7)
    r.c.memory.validation_source = "heldout"
    r.judge.split = r.data.split = "validation"
    lib, log = validate(r, ["a", "b"], [Macro("math", ("P", "N"))])
    assert lib.items and log[0]["source"] == "heldout"
    for name in ("manual", "frequency", "C"):
        assert not use_failure_pool(config("math", name).memory)


def test_failure_pool_resume(tmp_path):
    r, pool = toy()
    r.c.checkpoints = str(tmp_path)
    r.revisions = {}
    r.net = torch.nn.Linear(2, 1)
    opt = torch.optim.AdamW(r.net.parameters())
    scheduler = torch.optim.lr_scheduler.StepLR(opt, 1)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    sampler = random.Random(123)
    pool.sample(1, 2, 42)
    save(r, opt, scheduler, 2, 0.0, sampler, 2, scaler, failure_pool=pool)
    ck = load(r, resume=(opt, scheduler, sampler, scaler))
    assert ck["failure_pool"].sample(2, 3, 42) == pool.sample(2, 3, 42)
    r.c.memory.validation_source = "heldout"
    with pytest.raises(ValueError, match="validation_source"):
        load(r)


def test_manual_requires_an_observed_allowed_sequence():
    r, _ = toy()
    r.c = config("math", "manual")
    r.judge.split = r.data.split = "validation"
    assert validate(r, ["validation-id"]) == (r.lib, [])
    snapshot = r.start("a").snapshot()
    r.lib.observations[("N", "V")] = [(1.0, 2, snapshot)]
    assert validate(r, ["validation-id"]) == (r.lib, [])
    r.lib.observations[("P", "N")] = [(1.0, 2, snapshot)]
    lib, log = validate(r, ["validation-id"])
    assert list(lib.items) == ["math:PN"]
    macro = lib.items["math:PN"]
    assert macro.raw[0]["snapshot"]["q"] == "a"
    assert " -> " in macro.description and macro.stats["lcb"] is None
    assert log[0]["source"] == "discovery" and not r.lib.items
