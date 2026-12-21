import unittest
from collections import Counter
from types import SimpleNamespace as NS

from treemem.training.recovery import credit_recoveries
from treemem.agents.recovery import handoff, annotate


class RecoveryTests(unittest.TestCase):
    def tree(self, old="2", value=0.9, verdict="PASS", split="train"):
        h = [
            dict(role="N", ok=True),
            dict(role="V", ok=True, verdict="FAIL", version=1, reviewed=r"\boxed{" + old + "}"),
            dict(role="R", ok=True),
            dict(role="V", ok=True, verdict=verdict, version=2),
        ]
        nodes = [
            NS(
                state=NS(
                    domain="math",
                    history=h[:i],
                    version=2,
                    answer=r"\boxed{3}",
                    task="q",
                    public={"aime": True},
                ),
                edges=[],
                value=value,
            )
            for i in range(5)
        ]
        edges = [NS(child=n, weight=1) for n in nodes[1:]]
        for n, e in zip(nodes, edges):
            n.edges.append(e)
        judge = NS(split=split, labels={"q": {"answer": "3"}})
        credit_recoveries(nodes[0], judge, Counter())
        return [e.recovery_bonus for e in edges]

    def test_local_reward(self):
        self.assertEqual(self.tree(), [0, 0.03, 0.01, 0])

    def test_no_spurious_reward(self):
        for case in (dict(old="003"), dict(value=0), dict(verdict="UNKNOWN")):
            self.assertEqual(self.tree(**case), [0] * 4)
        with self.assertRaises(ValueError):
            self.tree(split="test")

    def test_handoff(self):
        issue = dict(kind="json", role="N")
        h = [dict(issue=issue, output="bad")]
        self.assertNotIn("bad", str(handoff(h, "C")))
        m = Counter()
        s = NS(history=h + [dict(ok=True)])
        annotate(s, "N", None, handoff(h, "N"), m)
        self.assertEqual(m["recovered_N"], 1)
        self.assertIsNone(handoff(s.history, "N"))
        annotate(s, "C", None, handoff(h, "C"), m)
        self.assertEqual(m["recovered_C"], 0)

    def test_cross_role(self):
        h = [dict(issue=dict(kind="timeout", role="C"))]
        s = NS(history=h + [dict(ok=True)])
        annotate(s, "N", None, handoff(h, "N"), Counter())
        self.assertTrue(s.history[-1]["calculation_fallback"])
