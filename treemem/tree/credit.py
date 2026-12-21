from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from treemem.environments.state import State
from treemem.router.policy import Decision


@dataclass
class Node:
    id: int
    state: State
    parent: int | None = None
    subtree: int | None = None
    decision: Decision | None = None
    edges: list[Edge] = field(default_factory=list)
    value: float = 0.0
    weight: float = 1.0

    def walk(self):
        yield self
        for edge in self.edges:
            yield from edge.child.walk()


@dataclass
class Edge:
    index: int
    action: str
    child: Node
    logp: float = 0.0
    cost: int = 0
    calls: tuple = ()
    advantage: float = 0.0
    weight: float = 0.0
    recovery_bonus: float = 0.0

    @property
    def id(self):
        return self.child.id

    @property
    def kind(self):
        return "forced" if self.index < 0 else "macro" if ":" in self.action else "atomic"


def backup(node: Node, root=True):
    if not node.edges:
        return node.value
    values = [backup(e.child, False) for e in node.edges]
    p = [math.exp(e.logp) for e in node.edges] if root else None
    node.value = float(np.average(values, weights=p))
    return node.value


def credit(root: Node, history: float, leaf=False):
    backup(root)

    def visit(node, subtree):
        for e in node.edges:
            if node is root:
                e.weight = math.exp(e.logp)
                baseline = root.value
            else:
                e.weight = node.weight / len(node.edges)
                if len(node.edges) > 1:
                    baseline = sum(b.child.value for b in node.edges if b is not e) / (
                        len(node.edges) - 1
                    )
                else:
                    peers = [b for b in root.edges if b is not subtree]
                    baseline = (
                        sum(b.weight * b.child.value for b in peers) / sum(b.weight for b in peers)
                        if peers
                        else history
                    )
            e.child.weight = e.weight
            e.advantage = e.child.value - (root.value if leaf else baseline)
        for e in node.edges:
            visit(e.child, e if node is root else subtree)

    visit(root, None)


def group_credit(roots, method):
    groups = [[n.value for n in root.walk() if not n.edges] for root in roots]
    all_values = sum(groups, [])

    def z(value, group):
        return (value - np.mean(group)) / (np.std(group) + 1e-8)

    def visit(node, group, depth):
        if not node.edges:
            a = node.value if method == "puppeteer" else z(node.value, all_values)
            if method == "forest":
                a += z(node.value, group)
            return [(a, depth)]
        total = []
        for edge in node.edges:
            leaves = visit(edge.child, group, depth + int(edge.index >= 0))
            edge.weight = len(leaves) / len(all_values)
            edge.advantage = float(
                np.mean([a / max(1, d) if method == "forest" else a for a, d in leaves])
            )
            total.extend(leaves)
        return total

    for root, g in zip(roots, groups, strict=True):
        backup(root, False)
        visit(root, g, 0)
