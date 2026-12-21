import ast
import json
import unittest

from treemem.agents.math_format import calculation_source, canonical_answer, unfence
from treemem.evaluators.judge import boxed


class FormatTests(unittest.TestCase):
    def test_answer(self):
        raw = json.dumps({"steps": {"1": "derive"}, "final_answer": r"\sqrt{7}"})
        obj = json.loads(unfence(f"```json\n{raw}\n```", "json"))
        answer = canonical_answer(obj["final_answer"])
        self.assertEqual(boxed(answer), r"\sqrt{7}")
        self.assertEqual(canonical_answer(answer), answer)
        self.assertEqual(boxed(canonical_answer("007")), "007")
        for malformed in ("", "The answer is 7", r"\sqrt{7", r"\boxed{}", "\boxed{7}"):
            with self.assertRaises(ValueError):
                canonical_answer(malformed)

    def test_broken_json(self):
        for raw in ('{"steps":{"1":"start', '{"steps":{} "final_answer":"2"}'):
            with self.assertRaises(json.JSONDecodeError):
                json.loads(unfence(raw, "json"))

    def test_calculations(self):
        for body, expected in (
            ("sp.sqrt(7)", "sp.sqrt(7)"),
            ("result = sp.sqrt(7)\nresult", "result"),
        ):
            source = calculation_source(f"```python\nimport sympy as sp\n{body}\n```")
            fn = ast.parse(source).body[0]
            self.assertEqual(fn.name, "solve")
            self.assertIsInstance(fn.body[-1], ast.Return)
            self.assertEqual(ast.unparse(fn.body[-1].value), expected)
        for raw in ("x = 1", "print(7)", ""):
            with self.assertRaises(ValueError):
                calculation_source(raw)
