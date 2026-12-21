"""One entry is one executable role sequence with an observable trigger."""

from collections import defaultdict
from statistics import mean

from treemem.environments.state import State
from treemem.memory.library import Macro, discover, statistics


def trigger(s):
    return {
        "last": (s.roles() or ["START"])[-1],
        "answer": bool(s.answer),
        "error": s.error,
        "calculation": "calculation" in s.fields,
    }


def observations(roots, cfg):
    # Flat roots are independent chains. Each fragment inherits its own leaf outcome.
    for root in roots:
        for macro, advantage, cost, snapshot in discover([root], cfg):
            at = trigger(State(**snapshot))
            key = f"{macro.id}@{at['last']}"
            if at["answer"]:
                key += "+answer"
            if at["error"]:
                key += "+" + at["error"]
            if at["calculation"]:
                key += "+calc"
            yield {
                "id": key,
                "roles": list(macro.roles),
                "trigger": at,
                "success": root.value > 0,
                "cost": cost,
                "entry": float(advantage),
            }


def summarize(rows, cfg):
    groups = defaultdict(list)
    for row in rows:
        for item in row["fragments"]:
            groups[item["id"]].append((row["task"], item))
    table = []
    for key, found in groups.items():
        sample = found[0][1]
        tasks = {task for task, _ in found}
        successes = {task for task, x in found if x["success"]}
        table.append(
            {
                "id": key,
                "roles": sample["roles"],
                "trigger": sample["trigger"],
                "occurrences": len(found),
                "tasks": len(tasks),
                "success_tasks": len(successes),
                "entry": mean(x["entry"] for _, x in found),
                "cost": mean(x["cost"] for _, x in found),
            }
        )
    table.sort(key=lambda x: (-x["success_tasks"], -x["entry"], x["id"]))
    # Frequency is a hypothesis generator only. Count distinct successful questions.
    candidates = [
        x for x in table if x["success_tasks"] >= cfg.frequency and x["cost"] <= cfg.limit
    ]
    return table, candidates[: cfg.candidates]


class Bank:
    """Insertion order is the frozen ranking. Keep evidence separate from agent payloads."""

    def __init__(self, domain, entries=()):
        self.domain = domain
        self.items = {}
        for entry in entries:
            self.add(entry)

    def add(self, entry):
        macro = Macro(self.domain, tuple(entry["roles"]))
        if not entry["id"].startswith(macro.id + "@") or entry["id"] in self.items:
            raise ValueError(entry["id"])
        self.items[entry["id"]] = (entry["trigger"], macro)

    def remove(self, key):
        del self.items[key]

    def lookup(self, state, room):
        context = trigger(state)
        for key, (at, macro) in self.items.items():
            if at == context and macro.eligible(state, room):
                yield key, macro


def confirm(candidates, validations, cfg):
    decisions = []
    for entry in candidates:
        key = entry["id"]
        pairs = [row["pairs"][key] for row in validations if key in row["pairs"]]
        alpha = cfg.delta / len(candidates)
        stats = statistics(pairs, alpha)
        if stats["n"] < cfg.min_tasks:
            reason = "too_few_tasks"
        elif stats["cost"] > cfg.limit:
            reason = "cost"
        elif any(p["overflow"] for p in pairs):
            reason = "overflow"
        elif not any(p["completed"] and p["gain"] > 0 for p in pairs):
            reason = "no_completed_gain"
        elif stats["lcb"] <= 0:
            reason = "nonpositive_lcb"
        else:
            reason = ""
        decisions.append(
            dict(
                **entry,
                validation=stats,
                alpha=alpha,
                accepted=not reason,
                reason=reason,
                completed=sum(p["completed"] for p in pairs),
                wins=sum(p["forced"] > 0 and p["free"] == 0 for p in pairs),
                losses=sum(p["free"] > 0 and p["forced"] == 0 for p in pairs),
            )
        )
    accepted = [x for x in decisions if x["accepted"]]
    accepted.sort(key=lambda x: -x["validation"]["lcb"])
    return decisions, accepted
