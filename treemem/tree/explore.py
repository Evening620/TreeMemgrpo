import bisect
import math
import os
import random
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import torch

from treemem.evaluators.judge import Judge
from treemem.models.frozen import Exhausted
from treemem.tools.sandbox import Sandbox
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
        self.pending = []
        self.executor = None

    @contextmanager
    def overlap_rewards(self):
        # Only finalized MATH leaves are independent of later BFS decisions.
        # Use a separate tool counter. Resolve in traversal order before credit.
        judge = self.run.judge
        if not (
            self.c.domain == "math"
            and self.c.sandbox.backend == "seccomp"
            and type(judge) is Judge
            and judge.split == "train"
            and os.getenv("TREEMEM_OVERLAP_JUDGE", "1") == "1"
        ):
            yield
            return
        tools = Counter()
        worker = Judge(Sandbox(self.c, tools), judge.labels, judge.split)
        with ThreadPoolExecutor(max_workers=1) as pool:
            self.executor, self.worker = pool, worker
            try:
                yield
                if self.pending:
                    report = getattr(self.m, "report", None)
                    if report:
                        report(f"等待判题={sum(not f.done() for _, f in self.pending)}")
                for leaf, result in self.pending:
                    leaf.value = result.result()
                self.m["tools"] += tools["tools"]
            finally:
                self.executor = None
                self.pending.clear()

    def node(self, s, parent=None):
        self.count += 1
        self.m["nodes"] = self.count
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
        if self.executor is not None and s.valid:
            self.pending.append((n, self.executor.submit(self.worker.reward, s, self.c)))
        else:
            n.value = self.run.judge.reward(s, self.c)

    def expand(self, n, root=False, reuse=False):
        children = self._expand(n, root, reuse)
        self.m["expanded"] += 1
        report = getattr(self.m, "report", None)
        if report:
            report(f"节点={n.id} 路径成本={n.state.cost} 新分支={len(children)}")
        return children

    def _expand(self, n, root=False, reuse=False):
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
        for branch, i in enumerate(picks, 1):
            action = d.ids[i]
            child = s.clone()
            if getattr(m, "report", None):
                m.active_branch = f"节点={n.id} 分支={branch}/{len(picks)} 动作={action}"
            m.sibling_calls = self.reserved + (len(picks) - branch) * max_cost
            try:
                r.advance(child, action, t.depth, commit=True)
            except Exhausted:
                child.terminal = "budget"
            finally:
                m.sibling_calls = 0
                if getattr(m, "report", None):
                    m.active_branch = ""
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
            with self.overlap_rewards():
                while queue:
                    node = queue.popleft()
                    self.reserved = sum(
                        max(0, self.t.depth - n.state.cost) for n in queue if not n.state.terminal
                    )
                    queue.extend(self.expand(node, node is root))
            credit(root, history, self.t.leaf)
            if (
                self.c.domain == "math"
                and self.c.model.template == "math-v4"
                and self.run.judge.split == "train"
            ):
                from treemem.training.recovery import credit_recoveries

                credit_recoveries(root, self.run.judge, self.m)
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
