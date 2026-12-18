import math

import pytest
import torch

from treemem.agents.registry import code, legal
from treemem.agents.registry import math as apply_math
from treemem.analysis.report import bootstrap
from treemem.config import config
from treemem.datasets.splits import fingerprint, partition
from treemem.environments.state import State
from treemem.evaluators.judge import Judge, Submission
from treemem.router.policy import Decision, Policy
from treemem.training.loss import loss
from treemem.tree.credit import Edge, Node


def test_original_eligibility_after_patch():
    s = State("q", "math", "task")
    apply_math(s, "N", dict(steps={"1": "x"}, final_answer=r"\boxed{1}"), None)
    with pytest.raises(ValueError):
        apply_math(s, "V", dict(candidate_version=0), None)
    apply_math(
        s,
        "V",
        dict(candidate_version=1, verdict="FAIL", first_fault="1", evidence="bad step"),
        None,
    )
    assert not s.valid and legal(s) == ["R"]
    apply_math(s, "R", dict(candidate_version=1, replacements={"1": "corrected"}), None)
    assert s.pending and legal(s) == ["V"] and not s.valid
    apply_math(s, "V", dict(candidate_version=2, verdict="PASS"), None)
    assert s.valid


def test_no_unverified_tests():
    s = State("q", "code", "statement")
    code(s, "V", [dict(input="in", expected_output="out")], None, None)
    assert not s.trusted


def test_split_and_label_boundary():
    c = config("math")
    task = fingerprint("a b")
    assert task == fingerprint("a   b")
    assert partition(c, task) == partition(config("math", "A", ["seed=1"]), task)
    s = State(task, "math", "a b", public={"aime": True}, answer=r"\boxed{42}")
    test = Judge(None, {task: dict(answer="42")}, "test")
    with pytest.raises(PermissionError):
        test.reward(s, c)
    with pytest.raises(ValueError):
        test.final(s, Submission(task, "changed"))
    assert test.final(s, Submission(task, s.answer))[0]
    s.cost = 4
    assert Judge(None, test.labels, "train").reward(s, c) == pytest.approx(1 - c.train.lambda_c / 2)


def test_variable_width_stop_column_and_gradients():
    net = Policy(5, 3, 8)
    c = config("math", "D", ["train.beta=0"])
    roots = []
    for k in (1, 4):
        d = Decision(
            torch.randn(5),
            tuple(["P"] * k + ["STOP"]),
            torch.randn(k, 3),
            torch.ones(k, dtype=torch.bool),
            True,
            0,
            None,
            None,
        )
        with torch.no_grad():
            d.old, d.act = d.predict(net)
        n = Node(k, State("a", "math", "q"), decision=d)
        n.edges = [
            Edge(
                k,
                "STOP",
                Node(k + 7, n.state.clone()),
                math.log(float(d.old[-1])),
                weight=0.5,
                advantage=1,
            )
        ]
        roots.append(n)
    obj, _ = loss(roots, net, c)
    assert float(obj.detach()) == pytest.approx(-1, abs=1e-5)
    obj.backward()
    assert net.halt[-1].bias.grad.abs().item() > 0
    assert net.act[-1].bias.grad.abs().item() < 1e-6


def test_independent_units():
    assert bootstrap([0.25, 0.25], 100) == [0.25, 0.25, 0.25]
    with pytest.raises(ValueError):
        bootstrap([0.5])
