import itertools
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.stats import t
from torch.nn.functional import normalize

from treemem.agents.registry import legal, prompt
from treemem.environments.state import State


def flags(s):
    return dict(
        last=(s.roles() or ["START"])[-1],
        answer=bool(s.answer),
        error=s.error,
        pending=s.pending,
        repair=bool(s.error or s.fields.get("failure")),
    )


def structure(s, order="original"):
    prefix = s.roles()[:-1]
    if order == "shuffle" and len(set(prefix)) > 1:
        old = prefix.copy()
        rng = random.Random(s.task + str(prefix))
        while old == prefix:
            rng.shuffle(prefix)
    if order in ("delete", "both"):
        prefix = []
    info = flags(s)
    feedback = s.feedback.replace(s.q, "[task]") if s.q else s.feedback
    if s.answer:
        feedback = feedback.replace(s.answer, "[candidate]")
    return json.dumps(dict(prefix=prefix, **info, feedback=feedback[:200]), ensure_ascii=False)


def channels(enc, s, m, build=False):
    order = "original" if build and m.order != "both" else m.order
    u = structure(s, order)
    if m.mode in ("full", "concat"):
        x = enc.encode([s.prompt() if m.mode == "full" else s.q + "\n" + u], "concat")[0]
        return x, x
    a = enc.encode([s.q], "task")[0] if m.mode != "structure" else None
    b = enc.encode([u], "structure")[0] if m.mode != "task" else None
    return (a if a is not None else b, b if b is not None else a)


def statistics(rows, delta):
    if rows and rows[0]["gain"] is None:
        return dict(
            n=len({r["task"] for r in rows}),
            mean=None,
            lcb=None,
            cost=float(np.mean([r["cost"] for r in rows])),
        )
    by = defaultdict(list)
    for row in rows:
        by[row["task"]].append(row["gain"])
    values = [np.mean(v) for v in by.values()]
    n = len(values)
    mean = float(np.mean(values)) if n else 0.0
    lcb = (
        mean - float(t.ppf(1 - delta, n - 1) * np.std(values, ddof=1) / math.sqrt(n))
        if n >= 2
        else None
    )
    return dict(
        n=n, mean=mean, lcb=lcb, cost=float(np.mean([r["cost"] for r in rows])) if rows else 0.0
    )


def centroid(rows, key):
    tasks = defaultdict(list)
    for r in rows:
        tasks[r["task"]].append(r[key])
    return normalize(torch.stack([torch.stack(v).mean(0) for v in tasks.values()]).mean(0), dim=0)


def prototypes(rows, m, version, delta):
    groups = defaultdict(list)
    for r in rows:
        info = flags(State(**r["snapshot"]))
        groups[tuple(info[k] for k in m.group_by)].append(r)
    return [
        dict(
            group=key,
            task=centroid(g, "a"),
            struct=centroid(g, "b"),
            version=version,
            **statistics(g, delta),
        )
        for key, g in groups.items()
    ]


def fusion(task, struct, weight):
    return (1 - weight) * task + weight * struct


def reliability(sim, n, v, now, m):
    if not 0 <= v <= now:
        raise ValueError("invalid prototype version")
    return max(0.0, sim) * n / (n + m.tau_n) * m.gamma ** (now - v)


@dataclass
class Macro:
    domain: str
    roles: tuple
    count: int = 0
    entry: float = 0.0
    stats: dict = field(default_factory=dict)
    version: int = 0
    embedding: torch.Tensor | None = None
    pairs: list = field(default_factory=list)
    raw: list = field(default_factory=list)
    input_schema: str = "visible state satisfying first role and trigger"
    output_schema: str = "updated versioned candidate, feedback and ordered history"
    passing: str = (
        "Each role reads permitted fields updated by the previous role; abort on failure."
    )

    @property
    def kind(self):
        return "repair" if self.roles[0] == "R" else "sequential"

    @property
    def id(self):
        return self.domain + ":" + "".join(self.roles)

    @property
    def trigger(self):
        return (
            "observed failure or localized fault"
            if self.kind == "repair"
            else "no outstanding error"
        )

    @property
    def description(self):
        return (
            f"{self.kind}, {self.trigger}. "
            + " -> ".join(prompt(self.domain, r) for r in self.roles)
            + " "
            + self.passing
        )

    def eligible(self, s, room):
        if (
            s.domain != self.domain
            or len(self.roles) > room
            or s.pending
            or self.roles[0] not in legal(s)
        ):
            return False
        if self.kind == "repair":
            return (s.domain == "math" and s.error == "fault" and self.roles == ("R", "V")) or (
                s.domain == "alfworld" and "failure" in s.fields and "R" not in s.fields
            )
        if s.error or "R" in self.roles:
            return False
        if len(set(self.roles)) != len(self.roles):
            return False
        if "V" in self.roles and "V" in s.fields:
            return False
        if s.domain == "math":
            if "C" in self.roles and (
                "C" in s.fields or ("P" not in self.roles and not s.fields.get("calculation"))
            ):
                return False
            if "V" in self.roles and not s.answer and "N" not in self.roles:
                return False
        if (
            s.domain == "code"
            and "C" in self.roles
            and "N" not in self.roles
            and "N" not in s.fields
        ):
            return False
        if s.domain == "alfworld":
            if "V" in self.roles and not s.answer and "C" not in self.roles:
                return False
            if "C" in self.roles and s.answer:
                return False
        # Reject sequences whose required first-draft interfaces are already consumed.
        if s.domain == "code" and s.answer and ("N" in self.roles or "C" in self.roles):
            return False
        if s.domain == "math" and s.answer and "N" in self.roles:
            return False
        if any(r in s.fields for r in self.roles if r in ("P", "N")):
            return False
        return True


@dataclass
class Library:
    domain: str
    version: int = 0
    items: dict = field(default_factory=dict)
    observations: dict = field(default_factory=dict)

    def publish(self, accepted):
        if any(a.domain != self.domain or a.version != self.version + 1 for a in accepted):
            raise ValueError("stale or cross-domain")
        return Library(
            self.domain,
            self.version + 1,
            {**self.items, **{a.id: a for a in accepted}},
            self.observations.copy(),
        )


def discover(roots, m):
    seen = set()

    def paths(n, roles=()):
        for edge in n.edges:
            if edge.index < 0 or not edge.calls:
                continue
            if any(not h.get("ok", True) for h in edge.child.state.history[len(n.state.history) :]):
                continue
            seq = roles + edge.calls
            if len(seq) in m.lengths:
                yield seq, edge.child
            if len(seq) < max(m.lengths):
                yield from paths(edge.child, seq)

    for root in roots:
        for node in root.walk():
            for first in node.edges:
                if not first.calls or first.index < 0:
                    continue
                if any(
                    not h.get("ok", True)
                    for h in first.child.state.history[len(node.state.history) :]
                ):
                    continue
                options = itertools.chain(
                    [(first.calls, first.child)], paths(first.child, first.calls)
                )
                for roles, end in options:
                    if len(roles) not in m.lengths:
                        continue
                    macro = Macro(node.state.domain, roles)
                    if not macro.eligible(node.state, len(roles)):
                        continue
                    key = (first.id, roles)
                    if key in seen:
                        continue
                    if m.rule == "frequency" and not any(
                        n.value > 0 and not n.edges for n in end.walk()
                    ):
                        continue
                    seen.add(key)
                    yield (
                        macro,
                        first.advantage,
                        end.state.cost - node.state.cost,
                        node.state.snapshot(),
                    )


def screen(lib, m, manual):
    choices = []
    for roles, obs in lib.observations.items():
        v = Macro(lib.domain, roles, len(obs), float(np.mean([o[0] for o in obs])))
        if v.id in lib.items or m.kind not in ("both", v.kind):
            continue
        if m.rule == "manual":
            if list(roles) not in list(manual):
                continue
        elif len(obs) < m.frequency or (m.rule != "frequency" and v.entry <= 0):
            continue
        if np.mean([o[1] for o in obs]) > m.limit:
            continue
        choices.append(v)
    return sorted(choices, key=lambda x: -(x.count if m.rule == "frequency" else x.entry))[
        : m.candidates
    ]


def retrieve(lib, s, room, enc, m, exclude="", trace=None):
    if s.domain != lib.domain:
        raise ValueError("wrong domain")
    candidates = [a for a in lib.items.values() if a.id != exclude and a.eligible(s, room)]
    if not candidates:
        return []
    a, b = channels(enc, s, m)
    matches = []
    for macro in candidates:
        sim, k = max(
            (fusion(float(a @ p["task"]), float(b @ p["struct"]), m.lambda_struct), i)
            for i, p in enumerate(macro.pairs)
        )
        p = macro.pairs[k]
        q = reliability(sim, p["n"], p["version"], lib.version, m)
        rank = sim if m.rule in ("frequency", "manual") else p["lcb"]
        matches.append(
            dict(
                id=macro.id,
                group=k,
                sim=sim,
                q=q,
                rank=rank,
                reliable=bool(
                    p["lcb"] is not None
                    and p["lcb"] > 0
                    and q >= m.reliable
                    and m.rule not in ("frequency", "manual")
                ),
            )
        )
    filtered = [x for x in matches if x["sim"] >= m.threshold]
    final = sorted(
        filtered, key=lambda x: x["rank"] if x["rank"] is not None else -math.inf, reverse=True
    )[: m.k]
    if trace is not None:
        trace.update(
            matches=matches, filtered=[x["id"] for x in filtered], selected=[x["id"] for x in final]
        )
    return final
