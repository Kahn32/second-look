"""Conditional transition model math (milestone 7)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def gain(p: torch.Tensor, r: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """p [B], r,d [B,A] -> expected accuracy change per action [B,A]."""
    return (1 - p[:, None]) * r - p[:, None] * d


def joint_masses(p: torch.Tensor, r: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """[B,A,4] masses for (wrong->wrong, wrong->right, right->wrong, right->right)."""
    q = p[:, None].expand_as(r)
    return torch.stack([(1 - q) * (1 - r), (1 - q) * r, q * d, q * (1 - d)], -1)


def transition_loss(base_logits, transition_logits, y0, ya, reduce=True):
    """base_logits [B]; transition_logits [B,A,2] (correction, damage); y0 [B]; ya [B,A] in {0,1}.

    Labels only select which conditional head is supervised; they never enter forward.
    """
    y0 = y0.float(); ya = ya.float()
    l0 = F.binary_cross_entropy_with_logits(base_logits, y0, reduction="none")
    corr = F.binary_cross_entropy_with_logits(transition_logits[..., 0], ya, reduction="none")
    dmg = F.binary_cross_entropy_with_logits(transition_logits[..., 1], 1 - ya, reduction="none")
    lt = torch.where(y0[:, None] == 0, corr, dmg).mean(1)
    tot = l0 + lt
    return (tot.mean(), l0.mean(), lt.mean()) if reduce else tot


def joint_nll(base_logits, transition_logits, y0, ya, eps=1e-7):
    p = torch.sigmoid(base_logits)
    r = torch.sigmoid(transition_logits[..., 0]); d = torch.sigmoid(transition_logits[..., 1])
    m = joint_masses(p, r, d).clamp_min(eps)
    k = (2 * y0.long()[:, None] + ya.long())  # 0 ww,1 wr,2 rw,3 rr
    return -torch.log(m.gather(-1, k[..., None]).squeeze(-1)).mean()


def outputs_to_prob(base_logits, transition_logits):
    p = torch.sigmoid(base_logits)
    return p, torch.sigmoid(transition_logits[..., 0]), torch.sigmoid(transition_logits[..., 1])
