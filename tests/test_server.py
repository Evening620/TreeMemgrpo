import os

import pytest

from treemem.config import config
from treemem.datasets.splits import Split
from treemem.environments.alfworld import World
from treemem.evaluators.judge import equivalent, matrix
from treemem.models.frozen import Frozen, Meter
from treemem.tools.sandbox import Sandbox

pytestmark = pytest.mark.skipif(os.getenv("TREEMEM_REAL") != "1", reason="server integration only")


def test_sandbox():
    m = Meter()
    m.reset()
    box = Sandbox(config("math", overrides=["sandbox.backend=docker"]), m)
    assert box.run("solve", "def solve(): return 9")["result"] == "9"
    assert box.run("case", "open('/worker.py','w')")["error"] == "runtime"
    assert (
        box.run("case", "import socket;socket.create_connection(('192.0.2.1',80),timeout=1)")[
            "error"
        ]
        == "runtime"
    )
    assert equivalent(box, r"\frac{1}{2}", "0.5")
    assert matrix(box, "print(input())", [dict(input="x", output="x")])["passed"] == 1
    assert matrix(box, "def f(x): return x+1", [dict(input=[2], output=3)], "f")["passed"] == 1


def test_frozen_backend():
    c = config("math")
    m = Meter()
    m.reset()
    enc = Frozen(c, "embedding", m)
    a, b = enc.encode(["a", "a"], "task")
    assert m["task_batches"] == 1 and a.equal(b)
    enc.encode(["a"], "task")
    assert m["task_batches"] == 1
    agent = Frozen(c, "agent", m)
    assert agent("Return the word ready.", {})
    assert all(not p.requires_grad for p in agent.net.parameters())


@pytest.mark.skipif(os.getenv("TREEMEM_ALF") != "1", reason="requires ALF data")
def test_game():
    c = config("alfworld")
    data = Split(c, "train")
    k = next(iter(data.tasks))
    w = World(c, Meter())
    try:
        s = w.reset(k, data.tasks[k]["game"])
        s.replace(s.public["grammar"][0])
        w.commit(s)
        w.live = None
        w.restore(s)
    finally:
        w.close()
