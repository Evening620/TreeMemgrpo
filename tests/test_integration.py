import json
from types import SimpleNamespace

import pytest
import torch

from treemem.agents.registry import Pool, payload
from treemem.config import config
from treemem.environments.alfworld import World
from treemem.environments.state import State
from treemem.evaluators.judge import boxed
from treemem.inference.search import allocate, infer, select
from treemem.memory.library import Library, Macro
from treemem.models.frozen import Meter
from treemem.router.policy import Decision
from treemem.runtime import Runtime
from treemem.tools.sandbox import patch
from treemem.tree.explore import Explorer


class MockBackend:
    """Scripted outputs only in tests."""

    def __init__(self, items):
        self.items = iter(items)

    def __call__(self, system, data):
        return json.dumps(next(self.items))


def toy():
    r = Runtime.__new__(Runtime)
    r.c = config("math")
    r.meter = Meter()
    r.meter.reset()
    r.lib = Library("math")
    r.box = SimpleNamespace(meter=r.meter)
    backend = MockBackend(
        [
            dict(variables=[], domains=[], constraints=[], target="sum", subgoals=[]),
            dict(steps={"1": "sum"}, final_answer=r"\boxed{2}"),
        ]
    )
    r.pool = Pool(r.c, backend, None, r.box, {})
    return r


def test_macro_cost():
    r = toy()
    s = State("a", "math", "1+1")
    a = Macro("math", ("P", "N"))
    with pytest.raises(ValueError):
        r.macro(s, a, 1)
    r.macro(s, a, 2)
    assert s.cost == r.meter["atomic"] == 2
    assert s.decisions == 1 and s.valid and s.roles() == ["P", "N"]
    assert s.history[-1]["end"] == a.id


def test_black_box():
    s = State("a", "code", "spec", answer="SECRET_SOURCE", trusted=[{"input": "trusted"}])
    assert "SECRET_SOURCE" not in str(payload(s, "V"))
    assert "trusted" not in str(payload(s, "V"))
    assert "hidden" not in s.prompt()
    assert boxed(r"a\boxed{\frac{1}{2}}") == r"\frac{1}{2}"
    assert patch("a\nb\n", "--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n a\n-b\n+c\n", 5) == "a\nc\n"


def test_global():
    cfg = config("math").infer
    cfg.width = 4
    cfg.rho = 0.5
    inputs = [
        ("x", SimpleNamespace(ids=["a", "b"], act=torch.tensor([0.6, 0.4]))),
        ("y", SimpleNamespace(ids=["a", "b"], act=torch.tensor([0.55, 0.45]))),
    ]
    assert allocate(inputs, 1, cfg) == [("x", "a"), ("y", "a"), ("y", "b")]
    assert len(allocate(inputs, 2, cfg)) == 2
    assert select(lambda *_: "invented", "math", {"id0": 1}) is None


def test_prefix_and_duplicates():
    r = toy()
    r.c.train.fixed_width = 2
    r.c.train.depth = 2
    r.c.train.tree_calls = 3
    r.judge = SimpleNamespace(reward=lambda s, c: float(s.valid))

    def decide(s, *args, **kwargs):
        if s.cost >= 2:
            return None
        return Decision(
            None,
            ("P" if not s.cost else "N", "STOP"),
            None,
            None,
            False,
            0,
            torch.tensor([1.0, 0.0]),
            torch.ones(1),
        )

    r.decide = decide
    r.pool.agent = MockBackend(
        [
            dict(variables=[], domains=[], constraints=[], target="sum", subgoals=[]),
            *[dict(steps={"1": "sum"}, final_answer=rf"\boxed{{{i}}}") for i in [1, 2]],
        ]
    )
    root = Explorer(r).sample(State("k", "math", "q"), 0)[0]
    branches = root.edges[0].child.edges
    assert r.meter["atomic"] == 3
    assert len(branches) == 2 and branches[0].child.state.answer != branches[1].child.state.answer
    assert len(root.edges[0].child.state.history) == 1


def test_world_replay():
    r = toy()
    w = World(r.c, r.meter)
    log = []

    def send(**kwargs):
        log.append(kwargs)
        return dict(
            text="Your task is to: clean" if "game" in kwargs else "opened",
            commands=["open"],
            done=False,
            won=False,
        )

    w.send = send
    s = w.reset("a", "game")
    s.replace("open")
    w.commit(s)
    assert len(log) == 2 and r.meter["steps"] == 1
    w.live = None
    w.restore(s)
    assert r.meter["replay_steps"] == 1
    w.live = None
    s.observations[1]["text"] = "mismatch"
    with pytest.raises(RuntimeError):
        w.restore(s)


def test_one_commit_for_two_candidates():
    r = toy()
    r.c = config("alfworld")
    r.c.infer.width = 2
    s = State("a", "alfworld", "clean")

    def decide(s, *args):
        if s.answer:
            return None
        return Decision(
            None,
            ("P", "C", "STOP"),
            None,
            None,
            False,
            0,
            torch.tensor([0.5, 0.5, 0]),
            torch.tensor([0.5, 0.5]),
        )

    r.decide = decide
    r.advance = lambda s, a, d: s.replace(a)
    r.agent = lambda *_: "id1"
    commands = []

    def commit(x):
        commands.append(x.answer)
        x.terminal = "episode"

    r.world = SimpleNamespace(commit=commit)
    infer(r, s)
    assert commands == ["C"]


def test_overlap_preserves_leaf_rewards_and_budget(monkeypatch):
    from treemem.evaluators.judge import Judge

    class TestBox:
        def __init__(self, c, meter):
            self.meter = meter

        def run(self, mode, values):
            assert mode == "equiv"
            self.meter["tools"] += 1
            return {"result": int(values[0]) == int(values[1])}

    monkeypatch.setattr("treemem.tree.explore.Sandbox", TestBox)

    def evaluate(overlap):
        monkeypatch.setenv("TREEMEM_OVERLAP_JUDGE", overlap)
        r = toy()
        r.c.sandbox.backend = "seccomp"
        r.judge = Judge(TestBox(r.c, r.meter), {"k": {"answer": "02"}}, "train")
        e = Explorer(r)
        leaves = [e.node(State("k", "math", "q", answer=rf"\boxed{{{i}}}", cost=2)) for i in (1, 2)]
        with e.overlap_rewards():
            for leaf in leaves:
                e.finish(leaf, "stop")
        return [n.value for n in leaves], r.meter["tools"], r.meter["calls"]

    serial = evaluate("0")
    assert serial[0][0] == 0 and serial[0][1] > 0 and serial[1:] == (2, 0)
    assert evaluate("1") == serial
