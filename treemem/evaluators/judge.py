import json
import re
import time
from dataclasses import dataclass


def boxed(text: str):
    matches = list(re.finditer(r"\\(?:boxed|fbox)\s*\{", text))
    if not matches:
        return ""
    start = matches[-1].end()
    depth = 1
    for i in range(start, len(text)):
        if text[i - 1] == "\\":
            continue
        depth += (text[i] == "{") - (text[i] == "}")
        if not depth:
            return text[start:i].strip()
    return ""


def equivalent(box, a, b, aime=False):
    if aime:
        return bool(re.fullmatch("[0-9]{1,3}", a) and int(a) == int(b))
    if a.strip() == b.strip():
        return bool(a.strip())
    return box.run("equiv", values=[a, b]).get("result") is True


def matrix(box, source, tests, fn=None, details=True):
    start = time.perf_counter()
    report = dict(passed=0, total=len(tests), timeout=0, error="")
    check = box.run("compile", source)
    if check.get("result") is not True:
        report.update(
            error=check.get("error", "compile"), timeout=int(check.get("error") == "timeout")
        )
        if details:
            report["detail"] = check.get("detail", "")
        return report
    for test in tests:
        got = box.run("case", source, input=test["input"], fn=fn)
        actual = got.get("result")
        expected = test["output"]
        if fn and isinstance(expected, str):
            try:
                expected = json.loads(expected)
            except ValueError:
                expected = test["output"]
        ok = actual == expected if fn else str(actual).split() == str(expected).split()
        if "result" in got and ok:
            report["passed"] += 1
        else:
            report["timeout"] += int(got.get("error") == "timeout")
            if not report["error"]:
                report["error"] = got.get("error", "wrong")
                if details:
                    report["counterexample"] = dict(test, observed=got)
            if not details:
                break
    report["seconds"] = time.perf_counter() - start
    return report


@dataclass(frozen=True)
class Submission:
    task: str
    value: str


class Judge:
    def __init__(self, box, labels, split):
        self.box, self.labels, self.split = box, labels, split

    def final(self, s, locked: Submission):
        if locked.task != s.task or locked.value != s.answer:
            raise ValueError("submission mismatch")
        if s.domain == "alfworld":
            return s.won, dict(steps=len(s.commands))
        if not s.valid:
            report = s.fields.get("report", {})
            return False, dict(
                error=report.get("error") or "invalid", timeout=report.get("timeout", 0)
            )
        gold = self.labels[s.task]
        if s.domain == "math":
            return equivalent(
                self.box, boxed(locked.value), gold["answer"], s.public.get("aime")
            ), {}
        tests = gold["hidden"]
        if not tests:
            raise ValueError("empty judge")
        result = matrix(self.box, locked.value, tests, s.public.get("fn"), False)
        return result["passed"] == len(tests), result

    def reward(self, s, c):
        if self.split == "test":
            raise PermissionError("no training on test")
        ok, _ = self.final(s, Submission(s.task, s.answer))
        return float(ok) * (1 - c.train.lambda_c * s.cost / c.train.depth)
