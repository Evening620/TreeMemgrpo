from types import SimpleNamespace

import pytest
import torch

from treemem.config import config
from treemem.environments.state import State
from treemem.memory.library import (
    Library,
    Macro,
    centroid,
    fusion,
    reliability,
    retrieve,
    statistics,
    structure,
)
from treemem.memory.validation import paired, reject


class Emb:
    def encode(self, x, kind):
        assert len(x) == 1
        if kind == "structure":
            assert "SECRET" not in x[0]
        return [torch.tensor([1.0, 0.0])]


def vector(x):
    return torch.tensor([x, (1 - x * x) ** 0.5])


def test_paper_example_and_lcb():
    m = config("math").memory
    m.lambda_struct = 0.7
    s = State("x", "math", "SECRET")
    assert fusion(0.95, 0.4, 0.7) == pytest.approx(0.565)
    assert fusion(0.65, 0.9, 0.7) == pytest.approx(0.825)
    a = Macro("math", ("P", "N"), version=1)
    a.pairs = [
        dict(task=vector(x), struct=vector(y), lcb=lower, n=10, version=1)
        for x, y, lower in [(0.95, 0.4, 0.8), (0.65, 0.9, 0.1)]
    ]
    b = Macro("math", ("N", "V"), version=1)
    b.pairs = [dict(task=vector(0.72), struct=vector(0.72), lcb=0.3, n=3, version=1)]
    old = Library("math")
    new = old.publish([a, b])
    assert not old.items and new.version == 1
    selected = retrieve(new, s, 3, Emb(), m)
    assert selected[0]["id"] == b.id
    assert selected[1]["group"] == 1 and selected[1]["sim"] == pytest.approx(0.825)
    assert selected[1]["rank"] == 0.1 and selected[1]["sim"] != pytest.approx(0.915)
    assert retrieve(new, s, 1, Emb(), m) == []
    assert retrieve(new, s, 3, Emb(), m, a.id)[0]["id"] == b.id
    assert reliability(0.8, 10, 1, 2, m) == pytest.approx(0.4 * m.gamma)
    with pytest.raises(ValueError):
        reliability(0.8, 10, 2, 1, m)


def test_task_equal():
    rows = [
        dict(task=k, gain=v, cost=2, a=torch.tensor(x))
        for k, v, x in [("a", 1, [1.0, 0.0]), ("a", 0, [1.0, 0.0]), ("b", 0, [0.0, 1.0])]
    ]
    assert centroid(rows, "a").tolist() == pytest.approx([2**-0.5] * 2)
    stats = statistics(rows, 0.05)
    assert stats["n"] == 2 and stats["mean"] == 0.25
    assert stats["lcb"] == pytest.approx(0.25 - 6.3137515 * 0.25)
    assert statistics(rows, 0.05 / 3)["lcb"] < stats["lcb"]
    assert statistics(rows[:2], 0.05)["lcb"] is None
    m = config("math").memory
    assert reject(stats, m) == "sample"
    m.min_tasks = 2
    assert reject(stats, m) == "gain"
    stats.update(cost=4, lcb=0.01)
    assert reject(stats, m) == "cost"
    stats["cost"] = 2
    assert not reject(stats, m)


def test_order_and_repair():
    s = State(
        "x",
        "math",
        "SECRET",
        history=[dict(role=r) for r in "PNV"],
        answer="answer1",
        error="fault",
        feedback="fault",
    )
    a = Macro("math", ("R", "V"))
    assert a.eligible(s, 2)
    assert structure(s) != structure(s, "shuffle") and "SECRET" not in structure(s)
    assert s.roles() == list("PNV")
    s.pending = True
    assert not a.eligible(s, 3)
    assert not Macro("code", ("R", "V")).eligible(State("y", "code", "q", error="wrong"), 2)


def test_matching_snapshots(monkeypatch):
    s = State("k", "math", "q")
    r = SimpleNamespace(
        c=config("math"), judge=SimpleNamespace(split="validation"), lib=Library("math")
    )
    seen = []

    def run(r, state, exclude, forced):
        seen.append((state.snapshot(), exclude))
        return int(forced is not None)

    monkeypatch.setattr("treemem.memory.validation.rollout", run)
    a = Macro("math", ("P", "N"))
    assert paired(r, s, a, 3)["gain"] == 1
    assert seen == [(s.snapshot(), a.id)] * 2
    r.judge.split = "test"
    with pytest.raises(PermissionError):
        paired(r, s, a, 3)
