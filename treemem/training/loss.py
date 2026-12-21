import torch
from torch.nn.utils.rnn import pad_sequence


def clipped(ratio, advantage, eps):
    return torch.minimum(ratio * advantage, ratio.clamp(1 - eps, 1 + eps) * advantage)


def loss(roots, net, c):
    """Rescore each parent once, with one row per distinct decision snapshot."""
    nodes = [n for root in roots for n in root.walk() if n.edges and n.edges[0].index >= 0]
    zero = sum(p.sum() * 0 for p in net.parameters())
    if not nodes:
        return zero, zero.detach()
    device = next(net.parameters()).device
    decisions = [n.decision for n in nodes]
    states = torch.stack([d.state for d in decisions]).to(device)
    vectors = pad_sequence([d.vectors for d in decisions], batch_first=True).to(device)
    mask = pad_sequence([d.mask for d in decisions], batch_first=True).to(device)
    allowed = torch.tensor([d.allowed for d in decisions], device=device)
    joint, _ = net(states, vectors, mask, allowed, c.train.fixed_stop)
    entropy = -(joint * joint.clamp_min(1e-30).log()).sum(-1)
    total = zero
    regularizer = zero
    for j, n in enumerate(nodes):
        # Padding moves STOP to the last physical column. Restore original ID order.
        p = torch.cat((joint[j, : len(n.decision.ids) - 1], joint[j, -1:]))
        prob = n.decision.distribution(p)
        for e in n.edges:
            logp = prob[e.index].clamp_min(1e-30).log()
            ratio = (logp - e.logp).exp()
            value = (
                logp * e.advantage
                if c.method == "puppeteer"
                else clipped(ratio, e.advantage + e.recovery_bonus, c.train.clip)
            )
            total = total - e.weight * value
            regularizer = regularizer + e.weight * entropy[j]
    return total - c.train.beta * regularizer, regularizer.detach()
