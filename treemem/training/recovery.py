"""V4 auxiliary edge rewards after train-only terminal scoring."""

from treemem.evaluators.judge import boxed

DETECT = 0.03
REPAIR = 0.01
RECOVERY = 0.01


def wrong_before(judge, state, old):
    a = boxed(old)
    gold = judge.labels[state.task]["answer"]
    if not a or a.strip() == gold.strip():
        return False
    if state.public.get("aime"):
        return a.isascii() and a.isdigit() and len(a) <= 3 and int(a) != int(gold)
    # No credit on ambiguous comparison, parser failure or worker timeout.
    return judge.box.run("equiv", values=[a, gold], require_parsed=True).get("result") is False


def credit_recoveries(root, judge, meter):
    if judge.split != "train" or root.state.domain != "math":
        raise ValueError("recovery rewards require MATH train")
    checked = {}

    def visit(node):
        if not node.edges:
            awards = {}
            if node.value <= 0:
                return awards
            h = node.state.history
            for i, row in enumerate(h):
                if row.get("recovered") or (
                    row.get("calculation_fallback") and row["version"] == node.state.version
                ):
                    awards[i] = RECOVERY
                    meter["recovery_success_leaves"] += 1
                    break
            # First audited candidate must have actually been wrong. No credit for
            # introducing a mistake then fixing it, or for PASS alone.
            reviews = [(i, x) for i, x in enumerate(h) if x.get("verdict")]
            if len(reviews) < 2:
                return awards
            i, first = reviews[0]
            j, last = reviews[-1]
            if (
                first["verdict"] != "FAIL"
                or last["verdict"] != "PASS"
                or last["version"] != node.state.version
                or last["version"] <= first["version"]
                or not any(x["role"] == "R" and x["ok"] for x in h[i + 1 : j])
                or first["reviewed"] == node.state.answer
            ):
                return awards
            old = first["reviewed"]
            if old not in checked:
                checked[old] = wrong_before(judge, node.state, old)
            if checked[old]:
                awards[i] = awards.get(i, 0) + DETECT
                repair = max(k for k in range(i + 1, j) if h[k]["role"] == "R" and h[k]["ok"])
                awards[repair] = awards.get(repair, 0) + REPAIR
                meter["repair_success_leaves"] += 1
            return awards
        incoming = {}
        start = len(node.state.history)
        for e in node.edges:
            rewards = visit(e.child)
            # Route credit to the choice that entered the relevant action, including
            # a macro containing it, once. No extra decisions for forced R -> V.
            e.recovery_bonus = sum(v for k, v in rewards.items() if k >= start)
            if e.recovery_bonus:
                meter["rewarded_edges"] += 1
                meter["recovery_bonus_weighted"] += e.weight * e.recovery_bonus
            for k, v in rewards.items():
                if k < start:
                    incoming[k] = incoming.get(k, 0) + v / len(node.edges)
        return incoming

    visit(root)
