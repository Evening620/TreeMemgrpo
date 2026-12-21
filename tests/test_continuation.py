import json
import unittest
from collections import Counter
from types import SimpleNamespace

from treemem.agents.math_format import parse_object
from treemem.models.continuation import generate_math


class Budget(Counter):
    reserve_calls = reserve_tokens = 0
    calls = 2
    tokens = 1000

    def check(self, calls=0, tokens=0):
        if (
            self["calls"] + calls + self.reserve_calls > self.calls
            or self["tokens"] + tokens + self.reserve_tokens > self.tokens
        ):
            raise AssertionError("budget exceeded")

    def charge(self, kind, n):
        self[kind + "_tokens"] += n
        self["tokens"] += n


class ContinuationTests(unittest.TestCase):
    def run_case(self, first='{"x":"op', second='en"}', room=2, tail=0, context=100, **limits):
        m = Budget()
        for k, v in limits.items():
            setattr(m, k, v)
        seq = iter((first, second))
        inputs = []

        def generate(ids, limit):
            inputs.append(list(ids))
            return list(next(seq))[:limit]

        text = generate_math(
            m,
            SimpleNamespace(generation=len(first), context=context),
            "N",
            list("abc"),
            generate,
            "".join,
            {"!"},
            room,
            tail,
        )
        return m, text, inputs

    def test_exact_prefix_and_charge(self):
        m, raw, inputs = self.run_case()
        self.assertEqual("".join(inputs[1]), 'abc{"x":"op')
        self.assertEqual(json.loads(raw), dict(x="open"))
        self.assertEqual(
            (m["calls"], m["input_tokens"], m["output_tokens"], m["tokens"]), (2, 14, 12, 26)
        )
        self.assertEqual((m["continuation_input_tokens"], m["continuation_output_tokens"]), (11, 4))

    def test_exhaustion(self):
        for limits in (
            dict(room=1),
            dict(tail=1),
            dict(reserve_calls=1),
            dict(sibling_calls=1),
            dict(calls=1),
            dict(probe_limit=1),
            dict(tokens=22),
            dict(context=11),
            dict(tokens=23, reserve_tokens=1),
        ):
            m, _, inputs = self.run_case(**limits)
            self.assertEqual((len(inputs), m["continuation_skipped"]), (1, 1), limits)
        m, _, _ = self.run_case(tokens=23)
        self.assertEqual((m["tokens"], m["continuation_output_tokens"]), (23, 1))

    def test_stop(self):
        for first in ('{"x":3}', '{"steps":{},"final_answer":"7"', '{"x":"o!', '{"x" 2, "y":3}'):
            m, _, _ = self.run_case(first)
            self.assertEqual(m["calls"], 1)
        m, _, _ = self.run_case(second="12345678")
        self.assertEqual(m["calls"], 2)

    def test_transport(self):
        self.assertEqual(
            parse_object(r'{"final_answer":"\boxed{\sqrt{7}}"')["final_answer"],
            r"\boxed{\sqrt{7}}",
        )
        self.assertEqual(parse_object(r'{"final_answer":"\\sqrt{7}"}')["final_answer"], r"\sqrt{7}")
        for raw in ('{"a":1,"a":2}', '{"final_answer":"12', '{"steps":{} "final_answer":"4"}'):
            with self.assertRaises(ValueError):
                parse_object(raw)
