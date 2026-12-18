import pytest
import torch

from treemem.config import config
from treemem.models.frozen import Exhausted, Meter, last
from treemem.router.policy import Decision, Policy, validate
from treemem.training.loss import clipped
from treemem.tree.explore import entropy, root_choices, score


def test_masks_and_registration():
    net = Policy(5, 3, 7)
    params = list(map(id, net.parameters()))
    validate(net, [])
    for n in (2, 5):
        mask = torch.ones(3, n, dtype=torch.bool)
        mask[0, 1] = False
        mask[2] = False
        joint, conditional = net(
            torch.ones(3, 5), torch.ones(3, n, 3), mask, torch.tensor([False, True, True])
        )
        assert torch.allclose(joint.sum(-1), torch.tensor([1.0, 1.0, 0.0]))
        assert joint[0, -1] == joint[0, 1] == 0 and joint[1, -1] > 0
        assert conditional[1, 0].item() == pytest.approx(1 / n)
        joint[2].sum().backward()
        assert all(p.grad.abs().sum() == 0 for p in net.halt.parameters())
    assert list(map(id, net.parameters())) == params


def test_last():
    hidden = torch.arange(8).view(2, 4, 1)
    mask = torch.tensor([[0, 0, 1, 1], [1, 1, 0, 0]])
    assert last(hidden, mask).flatten().tolist() == [3, 5]


def test_ratio_and_clip():
    d = Decision(
        None, (), None, None, False, 1, torch.tensor([0.2, 0.1, 0.7]), None, root_set=(0, 1)
    )
    old = d.distribution(d.old)
    new = d.distribution(torch.tensor([0.4, 0.4, 0.2]))
    assert old.tolist() == pytest.approx([2 / 3, 1 / 3, 0])
    assert (new[:2] / old[:2]).tolist() == pytest.approx([0.75, 1.5])
    assert clipped(
        torch.tensor([1.5, 0.5]), torch.tensor([1.0, -1.0]), 0.2
    ).tolist() == pytest.approx([1.2, -0.8])


def test_width_and_entropy():
    t = config("math").train
    assert entropy(torch.tensor([1.0, 0.0])) == entropy(torch.zeros(2)) == 0
    d = Decision(
        None,
        (),
        None,
        None,
        True,
        0,
        torch.tensor([0.25, 0.25, 0.5]),
        torch.tensor([0.5, 0.5]),
        (0, 0.6),
    )
    assert score(d, t) == pytest.approx(t.alpha * entropy(d.old) + (1 - t.alpha) * 0.3)
    assert len(root_choices(d.old, t, 1)[0]) == 1
    d.recommendation = None
    assert score(d, t) == entropy(d.old)


def test_reserve():
    meter = Meter()
    meter.reset(3, 40)
    meter.reserve_calls = 1
    meter.reserve_tokens = 10
    meter.check(2, 30)
    with pytest.raises(Exhausted):
        meter.check(3, 1)
    with pytest.raises(Exhausted):
        meter.check(1, 31)
