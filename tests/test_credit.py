import math

import pytest

from treemem.config import config
from treemem.environments.state import State
from treemem.memory.library import discover
from treemem.tree.credit import Edge, Node, credit, group_credit


def node(i, v=0):
    return Node(i, State("1", "math", "task"), value=v)


def attach(n, child, role, p=1):
    child.state = n.state.clone()
    child.state.cost += 1
    child.state.history.append({"role": role})
    edge = Edge(0, role, child, math.log(p), 1, (role,))
    n.edges.append(edge)
    return edge


def example():
    root, a, b = node(0), node(1), node(2)
    attach(root, a, "P", 0.75)
    attach(root, b, "N", 0.25)
    attach(a, node(3, 1), "N")
    attach(a, node(4, 0), "C")
    attach(b, node(5, 0.2), "V")
    return root, a, b


def test_hierarchy():
    root, a, b = example()
    credit(root, 0.9)
    assert root.value == pytest.approx(0.425)
    assert [e.advantage for e in root.edges] == pytest.approx([0.075, -0.225])
    assert [e.advantage for e in a.edges] == [1, -1]
    assert b.edges[0].advantage == pytest.approx(-0.3)
    assert [e.weight for e in a.edges] == pytest.approx([0.375, 0.375])
    assert b.edges[0].weight == 0.25


def test_history():
    root, a, b = example()
    root.edges = root.edges[1:]
    root.edges[0].logp = 0
    credit(root, 0.7)
    assert b.edges[0].advantage == pytest.approx(-0.5)
    assert root.edges[0].advantage == 0


def test_leaf_and_forest():
    root, a, b = example()
    credit(root, 0, leaf=True)
    assert root.edges[0].advantage == pytest.approx(sum(e.advantage for e in a.edges) / 2)
    group_credit([a, b], "forest")
    assert a.edges[0].advantage > 1
    assert a.edges[1].advantage < 0
    assert b.edges[0].weight == pytest.approx(1 / 3)


def test_discovery():
    root, a, b = example()
    attach(a, node(6, 1), "N")
    credit(root, 0)
    found = list(discover([root], config("math").memory))
    roles = [x.roles for x, _, _, _ in found]
    assert roles.count(("P", "N")) == 1
    assert ("C", "N") not in roles
    assert next(v for x, v, _, _ in found if x.roles == ("P", "N")) == root.edges[0].advantage
    assert root.state.history == []
