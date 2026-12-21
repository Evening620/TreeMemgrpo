"""CPU regressions use scripted agents and tool replies, never a benchmark result."""

import json

import pytest
import torch

from pilot.runner import main
from pilot.structures import Bank, confirm, trigger
from treemem.agents.registry import ROLES, prompt
from treemem.config import config
from treemem.environments.state import State


class Scripted:
    net = None
    dim = 5
    revision = "test"

    def __init__(self, c, key, meter):
        self.key, self.meter, self.domain = key, meter, c.domain
        self.cache = {}
        self.prompts = {prompt(c.domain, r): r for r in ROLES}

    def encode(self, texts, kind):
        self.meter.charge(kind, len(texts))
        return [torch.eye(5)[ROLES.index(self.prompts[x])] for x in texts]

    def state(self, s, depth, steps):
        self.meter.charge("state", 2)
        return torch.tensor(
            [1.0] * 5 + [float(depth - s.cost), float(s.decisions), 0.0, float(s.valid)]
        )

    def __call__(self, system, data):
        self.meter["calls"] += 1
        self.meter.charge("input", 3)
        self.meter.charge("output", 4)
        role = self.prompts[system]
        if self.domain == "math":
            return json.dumps(
                {
                    "P": {
                        "variables": [],
                        "domains": [],
                        "constraints": [],
                        "target": "",
                        "subgoals": [],
                    },
                    "N": {
                        "steps": {"1": "step"},
                        "final_answer": r"\boxed{2}" if data.get("model") else r"\boxed{1}",
                    },
                    "V": {
                        "candidate_version": 1,
                        "verdict": "PASS",
                        "first_fault": "",
                        "evidence": "",
                    },
                }[role]
            )
        assert "hidden-secret" not in str(data)
        if role == "C":
            return "```python\nprint(1)\n```"
        return json.dumps(
            {
                "P": {
                    "interface": "",
                    "input_format": "",
                    "output_format": "",
                    "bounds": [],
                    "resource_limits": [],
                },
                "N": {
                    "method": "",
                    "invariant": "",
                    "correctness_argument": "",
                    "time_complexity": "",
                    "space_complexity": "",
                },
                "V": [],
            }[role]
        )


@pytest.mark.parametrize("domain", ["math", "code"])
def test_both_arms_and_resume(tmp_path, monkeypatch, domain):
    monkeypatch.setattr("treemem.runtime.Frozen", Scripted)
    monkeypatch.setenv("MATH_SANDBOX", "docker")
    monkeypatch.setattr(
        "treemem.tools.sandbox.Sandbox.run",
        lambda self, mode, *args, **kwargs: {
            "result": {"compile": True, "equiv": False, "case": "1"}[mode]
        },
    )
    f = tmp_path / "examples.jsonl"
    f.write_text(
        "".join(
            json.dumps(
                {
                    "problem": f"q{i}",
                    "answer": "2",
                    "tests": [{"input": "hidden-secret", "output": "1"}],
                }
            )
            + "\n"
            for i in range(14)
        )
    )
    args = [
        "--input",
        str(f),
        "--out",
        str(tmp_path),
        "--sizes",
        "6",
        "4",
        "4",
        "--set",
        "memory.frequency=1",
        "memory.min_tasks=2",
        "model.hidden=8",
        "train.batch=3",
    ]
    main(domain, ["--stage", "discover", *args])
    main(domain, ["--stage", "all", *args])
    folder = tmp_path / domain / "42"
    report = json.loads((folder / "summary.json").read_text())
    for variant in ("train_flat", "train_tree"):
        row = report[variant]
        assert row["tokens"] == row["calls"] * 7 + row["routes"] * 2
        assert row["shared_agent_tokens"] == 7 * row["shared_calls"]
    assert report["train_flat"]["shared_calls"] == 0
    assert report["train_tree"]["shared_calls"] > 0
    assert report["frequency"]["selected"] > 0
    assert report["validation"]["pairs"] > 0
    if domain == "math":
        assert report["verified"]["fixed_prefix"]
        assert report["verified_minus_flat"]["wins"] == 4
        assert report["removed"] in report["verified"]["by_structure"]
    else:
        assert report["flat"]["score"] == 1
        assert report["memory_status"] == "no_registered_structure"
    assert report["tree"]["n"] == report["flat"]["n"] == 4
    main(domain, ["--stage", "all", *args])
    assert json.loads((folder / "summary.json").read_text()) == report


def test_registration_and_removal():
    m = config("math", "A").memory
    s = State("t", "math", "q")
    entry = {"id": "math:PN@start", "roles": ["P", "N"], "trigger": trigger(s)}

    def check(n, gain, overflow=False):
        rows = [
            {
                "pairs": {
                    entry["id"]: {
                        "task": str(i),
                        "gain": gain,
                        "cost": 2,
                        "completed": True,
                        "forced": gain,
                        "free": 0,
                        "overflow": overflow,
                    }
                }
            }
            for i in range(n)
        ]
        return confirm([entry], rows, m)[1]

    assert not check(7, 1) and not check(8, 0) and not check(8, 1, True)
    bank = Bank("math", check(8, 1))
    assert not list(bank.lookup(s, 1))
    assert not list(bank.lookup(State("t", "code", "q"), 2))
    key, macro = next(bank.lookup(s, 2))
    assert macro.roles == ("P", "N")
    bank.remove(key)
    assert not list(bank.lookup(s, 2))


def test_plan_excludes_duplicates_and_tests(tmp_path):
    path = tmp_path / "local.jsonl"
    rows = [{"problem": f"q{i}", "answer": i} for i in range(500)]
    rows += [{"problem": " q1 ", "answer": 1}, {"problem": "secret", "split": "test"}]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    main("math", ["--stage", "plan", "--input", str(path), "--out", str(tmp_path)])
    plan = json.loads((tmp_path / "math/42/plan.json").read_text())
    assert list(map(len, plan.values())) == [250, 100, 150]
    assert len(set().union(*plan.values())) == 500
    with pytest.raises(ValueError, match="distinct"):
        main(
            "math",
            [
                "--stage",
                "plan",
                "--input",
                str(path),
                "--out",
                str(tmp_path),
                "--sizes",
                "251",
                "100",
                "150",
            ],
        )
