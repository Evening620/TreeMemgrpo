from dataclasses import dataclass

import torch
from torch import nn


class Policy(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden: int):
        super().__init__()

        def mlp(n):
            return nn.Sequential(nn.Linear(n, hidden), nn.SiLU(), nn.Linear(hidden, 1))

        self.act = mlp(state_dim + action_dim)
        self.halt = mlp(state_dim)

    def forward(self, s, a, mask, allowed, fixed=False):
        # [batch, candidates, embedding], STOP is the last column
        z = (
            self.act(torch.cat((s[:, None, :].expand(-1, a.size(1), -1), a), -1))
            .squeeze(-1)
            .float()
        )
        active = mask.any(-1, keepdim=True)
        z = z.masked_fill(~mask, -torch.inf)
        conditional = torch.softmax(torch.where(active, z, 0.0), -1) * mask
        stop = self.halt(s).float().sigmoid()
        if fixed:
            stop = torch.ones_like(stop)
        stop = torch.where(active & allowed[:, None], stop, 0.0)
        return torch.cat(((1 - stop) * conditional, stop), 1), conditional


@dataclass
class Decision:
    state: torch.Tensor
    ids: tuple
    vectors: torch.Tensor
    mask: torch.Tensor
    allowed: bool
    version: int
    old: torch.Tensor
    act: torch.Tensor
    recommendation: tuple | None = None
    root_set: tuple = ()
    fixed: bool = False

    def predict(self, net):
        device = next(net.parameters()).device
        p, u = net(
            self.state[None].to(device),
            self.vectors[None].to(device),
            self.mask[None].to(device),
            torch.tensor([self.allowed], device=device),
            self.fixed,
        )
        # Sampling remains on CPU. Copy both distributions in one device sync.
        if p.is_cuda:
            joined = torch.cat((p[0], u[0])).cpu()
            return joined[: p.size(1)], joined[p.size(1) :]
        return p[0].cpu(), u[0].cpu()

    def distribution(self, p):
        if not self.root_set:
            return p
        keep = torch.zeros_like(p)
        keep[list(self.root_set)] = 1
        return keep * p / (keep * p).sum().clamp_min(1e-30)


def validate(net, frozen):
    if set(dict(net.named_children())) != {"act", "halt"} or any(
        p.requires_grad for m in frozen if m.net is not None for p in m.net.parameters()
    ):
        raise RuntimeError("trainable model boundary")
    if any(not p.requires_grad for p in net.parameters()):
        raise RuntimeError("frozen head")
