import bisect
import math
import random
from collections import deque

import torch

from treemem.models.frozen import Exhausted
from treemem.tree.credit import Edge, Node, credit, group_credit


def entropy(p):
    p = p[p > 0]
    return float(-(p * p.log()).sum()) / math.log(len(p)) if len(p) > 1 else 0.0


def score(d, t):
    h = entropy(d.old)
    if not d.recommendation or not t.disagreement:
        return h
    i, q = d.recommendation
    return t.alpha * h + (1 - t.alpha) * q * (1 - float(d.act[i]))


def root_choices(p, t, limit):
    order = [int(i) for i in p.argsort(descending=True) if p[i] > 0]
    hi = min(len(order), limit, t.root_max)
    lo = min(hi, t.root_min)
    k = lo + round(entropy(p) * (hi - lo))
    mass = 0.0
    for i, j in enumerate(order[:hi], 1):
        mass += float(p[j])
        if mass >= t.mass:
            k = min(k, max(i, lo))
            break
    if t.fixed_width:
        k = min(hi, t.fixed_width)
    tail = k < len(order) and not t.fixed_width and random.random() < t.tail
    picked = order[:k]
    if tail:
        picked[-1] = random.choices(order[k:], weights=p[order[k:]].tolist())[0]
    return tuple(picked), bool(tail)


def width(d, t):
    return t.fixed_width or 1 + bisect.bisect_right(t.cuts, score(d, t))


class Explorer:
    def __init__(self, run):
        self.run = run
        self.c = run.c
        self.t = self.c.train
        self.m = run.meter
        self.count = 0
        self.reserved = 0

    def node(self, s, parent=None):
        self.count += 1
        return Node(
            self.count,
            s,
            parent.id if parent else None,
            (parent.subtree or self.count) if parent else None,
        )

    def finish(self, n, reason):
        s = n.state
        if not s.terminal:
            s.terminal = reason
        self.m["autonomous" if s.terminal == "stop" else "forced"] += 1
        n.value = self.run.judge.reward(s, self.c)

    def expand(self, n, root=False, reuse=False):
        r, t, m = self.run, self.t, self.m
        s = n.state
        if s.terminal or m["atomic"] >= t.tree_calls:
            self.finish(n, "budget")
            return []
        try:
            d = n.decision if reuse else r.decide(s, t.depth, training=True)
        except Exhausted:
            self.finish(n, "budget")
            return []
        n.decision = d
        if d is None or (t.fixed_stop and s.valid):
            if s.domain == "alfworld" and s.valid and not s.terminal:
                child = s.clone()
                self.m["forced_commits"] += 1
                r.world.commit(child)
                new = self.node(child, n)
                n.edges.append(Edge(-1, "commit", new))
                return [new]
            self.finish(n, "forced")
            return []
        # Reserve enough for each sampled action before drawing. Never change S0 during updates.
        max_cost = max(r.length(a) for a in d.ids)
        remaining = t.tree_calls - m["atomic"] - self.reserved
        room = remaining // max_cost
        if self.c.method == "eah":
            # Reserve the worst-case remaining path length per live child.
            room = min(room, max(1, remaining // max(1, t.depth - s.cost)))
        if room < 1:
            self.finish(n, "tree_budget")
            return []
        if root:
            picks, tail = root_choices(d.old, t, room)
            d.root_set = picks
            m.update(
                dict(
                    root_candidates=int((d.old > 0).sum()),
                    root_width=len(picks),
                    mass=float(d.old[list(picks)].sum()),
                    tail=int(tail),
                )
            )
        else:
            k = min(room, width(d, t) if self.c.method == "eah" else 1)
            picks = torch.multinomial(d.old, k, replacement=True).tolist()
            m["duplicates"] += k - len(set(picks))
            m["draws"] += k
            m["branches"] += k - 1
            m["disagreement"] += int(
                k != min(room, 1 + bisect.bisect_right(t.cuts, entropy(d.old)))
                and bool(d.recommendation)
                and t.disagreement
                and not t.fixed_width
            )
        p = d.distribution(d.old)
        children = []
        for i in picks:
            action = d.ids[i]
            child = s.clone()
            try:
                r.advance(child, action, t.depth, commit=True)
            except Exhausted:
                child.terminal = "budget"
            new = self.node(child, n)
            roles = tuple(child.roles()[len(s.roles()) :])
            n.edges.append(Edge(i, action, new, math.log(float(p[i])), child.cost - s.cost, roles))
            children.append(new)
        return children

    def sample(self, start, history):
        method = self.c.method
        if method == "eah":
            root = self.node(start.clone())
            queue = deque([root])
            while queue:
                node = queue.popleft()
                self.reserved = sum(
                    max(0, self.t.depth - n.state.cost) for n in queue if not n.state.terminal
                )
                queue.extend(self.expand(node, node is root))
            credit(root, history, self.t.leaf)
            roots = [root]
        else:
            roots = []

            def chain(n):
                while children := self.expand(n):
                    n = children[0]

            for _ in range(self.t.initial if method == "forest" else self.t.group):
                if self.m["atomic"] >= self.t.tree_calls:
                    break
                root = self.node(start.clone())
                chain(root)
                roots.append(root)
            if method == "forest":
                for _ in range(self.t.expansions):
                    for root in roots:
                        nodes = [n for n in root.walk() if n.edges and n.edges[0].index >= 0]
                        if nodes and self.m["atomic"] < self.t.tree_calls:
                            for child in self.expand(random.choice(nodes), reuse=True):
                                chain(child)
            group_credit(roots, method)
        self.m["nodes"] = self.count
        return roots
