"""Shared-budget system adaptations. See docs/baseline_adaptations.md."""

import json
import math
import random
from collections import Counter

import torch

from treemem.agents.registry import code
from treemem.evaluators.judge import Submission, boxed
from treemem.inference.search import infer
from treemem.models.frozen import Exhausted
from treemem.router.policy import Decision


def workflow(s, ids, sequence):
    recent = []
    for h in reversed(s.history):
        if h["role"] == "env":
            break
        recent.append(h["role"])
    cursor = 0
    for role in reversed(recent):
        if role in sequence[cursor:]:
            cursor = sequence.index(role, cursor) + 1
    return next((a for a in sequence[cursor:] if a in ids), "STOP" if s.valid else ids[0])


def choose(r, s, ids):
    kind = r.c.method
    options = ids + (["STOP"] if s.valid else [])
    if kind == "prompted":
        from treemem.agents.registry import prompt

        action = r.agent(
            "Choose one legal role ID or STOP if permitted. Return only its ID.",
            dict(
                state=s.visible(),
                options={i: prompt(s.domain, i) if i != "STOP" else "submit" for i in options},
            ),
        )
        if action not in options:
            r.meter["invalid_calls"] += 1
            action = options[0]
    elif kind == "stateflow":
        state = (
            "recover"
            if "R" in ids
            else "verify"
            if s.answer
            else "observe"
            if "N" in ids
            else "act"
        )
        transitions = dict(
            recover="R",
            observe="N",
            verify="V" if "V" in ids else "STOP",
            act="P" if "P" in ids else "C",
        )
        action = transitions[state]
        if action not in options:
            action = ids[0]
    elif kind == "flowevo" and r.skills:
        v = r.enc.encode([s.q], "task")[0]
        skill = max(r.skills, key=lambda x: float(x["vector"] @ v))
        action = workflow(s, ids, skill["roles"])
    else:
        action = workflow(s, ids, list(getattr(r, "workflow", r.c.workflow)))
    r.meter["routes"] += 1
    p = torch.tensor([float(a == action) for a in ids + ["STOP"]])
    return Decision(None, tuple(ids + ["STOP"]), None, None, s.valid, 0, p, p[:-1])


def fit(r):
    """Dev workflow search, or training-only skill compilation with held-back utility checks."""
    method = r.c.method
    if method not in ("aflow", "flowevo"):
        return {}
    c = r.c
    if method == "aflow" and c.domain == "alfworld":
        raise ValueError("domain")
    tasks = list(r.data.tasks)[: c.search.tasks]
    costs = Counter()

    def score(key, sequence):
        r.meter.reset(c.infer.calls, c.infer.tokens)
        r.workflow = sequence
        s = r.start(key)
        try:
            s = infer(r, s)
        except Exhausted:
            s.answer = ""
        ok, _ = r.judge.final(s, Submission(key, s.answer))
        costs.update(r.meter)
        return int(ok), s

    if method == "flowevo":
        if r.data.split != "train":
            raise ValueError("skill source")
        r.skills = []
        for key in tasks:
            solved, s = score(key, list(c.workflow))
            if solved and s.roles():
                seq = s.roles()
                if c.domain == "alfworld":
                    seq = []
                    for h in s.history:
                        if h["role"] == "env":
                            break
                        seq.append(h["role"])
                r.skills.append(dict(roles=seq, vector=r.enc.encode([s.q], "task")[0], source=key))
        for skill in r.skills.copy():
            peers = [k for k in tasks if k != skill["source"]][:3]
            library = r.skills
            r.skills = []
            delta = sum(score(k, skill["roles"])[0] - score(k, list(c.workflow))[0] for k in peers)
            r.skills = library
            if delta < 0:
                r.skills = [x for x in r.skills if x is not skill]
        return dict(skills=r.skills, search_cost=dict(costs))
    if r.data.split != "dev":
        raise ValueError("AFlow requires development")
    nodes = []
    for step in range(c.search.steps):
        parent = None
        seq = list(c.workflow)
        if nodes:
            parent = max(
                nodes, key=lambda x: x["sum"] / x["n"] + math.sqrt(2 * math.log(step + 1) / x["n"])
            )
            r.meter.reset()
            proposal = r.agent(
                "Improve this executable role sequence. P plans, N reasons, C computes or codes, V checks, R repairs. Output JSON array of IDs only.",
                dict(
                    sequence=parent["seq"],
                    score=parent["value"],
                    tried=[x["seq"] for x in nodes],
                    domain=c.domain,
                ),
            )
            costs.update(r.meter)
            try:
                seq = json.loads(proposal)
                if not isinstance(seq, list) or not seq or not all(a in list("PNCVR") for a in seq):
                    raise ValueError
            except ValueError:
                seq = parent["seq"].copy()
                seq.insert(random.randrange(len(seq) + 1), random.choice("PNCVR"))
        val = sum(score(k, seq)[0] for k in tasks) / len(tasks)
        nodes.append(dict(seq=seq, n=1, sum=val, value=val, parent=parent))
        while parent:
            parent["n"] += 1
            parent["sum"] += val
            parent = parent["parent"]
    return dict(workflow=max(nodes, key=lambda x: x["value"])["seq"], search_cost=dict(costs))


def single(r, s):
    system = {
        "math": r"Give the complete solution with one \boxed{answer}.",
        "code": "Return only the final Python 3 submission.",
        "alfworld": "Return one command line from the observed grammar.",
    }[s.domain]
    for _ in range(r.c.infer.depth):
        if s.terminal:
            break
        if r.c.method == "react":
            raw = r.agent(
                "Reason from observations. Return JSON with thought and action, a single grounded command.",
                s.visible(),
            )
            value = json.loads(raw)["action"]
        elif r.c.method == "mapcoder":
            examples = r.agent(
                "Recall analogous solved programming tasks with algorithms and complexity.",
                s.visible(),
            )
            plan = r.agent(
                "Plan and justify an efficient algorithm using retrieved examples.",
                dict(task=s.visible(), examples=examples),
            )
            raw = value = r.agent(system, dict(task=s.visible(), plan=plan))
        else:
            raw = value = r.agent(
                system
                + (
                    " To use Python first, return TOOL followed by a zero-argument def solve()."
                    if s.domain != "alfworld"
                    else ""
                ),
                s.visible(),
            )
            if raw.startswith("TOOL") and s.domain != "alfworld":
                out = r.box.run("solve", raw[4:].strip())
                s.history.append(dict(role="tool", output=raw, feedback=str(out)[:1000]))
                continue
        s.history.append(dict(role="single", output=raw))
        s.replace(value)
        if s.domain == "alfworld":
            r.world.commit(s)
        elif s.domain == "code":
            code(s, "C", value, r.box, None)
            if r.c.method == "mapcoder":
                for _ in range(r.c.search.samples):
                    if not s.error:
                        break
                    code(
                        s,
                        "C",
                        r.agent(
                            "Debug using the reported public failure. Return corrected Python only.",
                            s.visible(),
                        ),
                        r.box,
                        None,
                    )
            break
        else:
            break
    return s


def direct(r, s):
    if r.c.method not in ("majority", "magicore"):
        return single(r, s)
    candidates = []
    for _ in range(min(r.c.search.samples, r.c.infer.calls)):
        try:
            candidates.append(single(r, s.clone()))
        except Exhausted:
            break
    if not candidates:
        return s
    votes = Counter(boxed(x.answer) for x in candidates if boxed(x.answer))
    if not votes:
        return s
    winner, count = votes.most_common(1)[0]
    best = next(x for x in candidates if boxed(x.answer) == winner)
    if r.c.method == "majority":
        return best
    from treemem.baselines.prm import scores as grade

    def scores(candidate):
        return grade(r, s.q, candidate.answer)

    ranked = [(scores(x), x) for x in candidates if x.answer]
    quality, best = max(ranked, key=lambda z: sum(z[0]) / max(len(z[0]), 1))
    if count / len(candidates) < r.c.search.confidence or min(quality) < r.c.search.confidence:
        for _ in range(r.c.search.samples):
            if r.meter.calls - r.meter["calls"] < 3:
                break
            critique = r.agent(
                "Review the weakest steps, giving targeted feedback.",
                dict(solution=best.visible(), scores=quality),
            )
            refined = best.clone()
            refined.replace(
                r.agent(
                    "Refine the solution and give one boxed final answer.",
                    dict(solution=best.visible(), review=critique),
                )
            )
            updated = scores(refined)
            if updated and min(updated) > min(quality):
                best, quality = refined, updated
            if min(quality) >= r.c.search.confidence:
                break
    return best
