"""Routers. No forward() takes labels, outcomes or teacher targets.

Outputs (all routers): base_logits [B], transition_logits [B,2,2] (side: before, after;
last axis: correction, damage).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import confidence_features

PRE, POST = (0, 1), (2, 3)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def _side_inputs(h, text, conf, no_change=False):
    """h [B,4,W] projected frames -> per-side input [B,2,F] (candidate, opposite, text, side id, conf)."""
    m = [(h[:, a] + h[:, b]) / 2 for a, b in (PRE, POST)]
    c = [h[:, b] - h[:, a] for a, b in (PRE, POST)]
    if no_change:
        c = [torch.zeros_like(x) for x in c]
    B = h.shape[0]
    out = []
    for s in (0, 1):
        o = 1 - s
        sid = torch.full((B, 1), float(s), device=h.device)
        out.append(torch.cat([m[s], c[s], m[o], c[o], text, sid, conf], -1))
    ctx = torch.cat([m[0], c[0], m[1], c[1], text, conf], -1)
    return torch.stack(out, 1), ctx


class PooledHead(nn.Module):
    """Milestone 6 comparison model (pooled per-frame features)."""

    def __init__(self, dv, dt, width=64, dropout=0.15, no_vision=False, no_change=False, linear=False):
        super().__init__()
        self.no_vision, self.no_change = no_vision, no_change
        self.vis = nn.Linear(dv, width); self.txt = nn.Linear(dt, width)
        fin = 5 * width + 1 + 3; cin = 5 * width + 3
        if linear:  # logistic transition baseline
            self.trans = nn.Linear(fin, 2); self.base = nn.Linear(cin, 1)
        else:
            self.trans = nn.Sequential(nn.Linear(fin, 64), nn.GELU(), nn.Dropout(dropout),
                                       nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 2))
            self.base = nn.Sequential(nn.Linear(cin, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, frames, prompt, scores, **_ignored_inputs):
        h = self.vis(frames)
        if self.no_vision:
            h = torch.zeros_like(h)
        x, ctx = _side_inputs(h, self.txt(prompt), confidence_features(scores), self.no_change)
        return {"base_logits": self.base(ctx).squeeze(-1), "transition_logits": self.trans(x)}


class DirectGain(nn.Module):
    """Neural direct gain regression baseline: predicts E[Ya - Y0] per side (MSE)."""

    def __init__(self, dv, dt, width=64, dropout=0.15):
        super().__init__()
        self.vis = nn.Linear(dv, width); self.txt = nn.Linear(dt, width)
        self.net = nn.Sequential(nn.Linear(5 * width + 4, 64), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, frames, prompt, scores, **_):
        x, _ = _side_inputs(self.vis(frames), self.txt(prompt), confidence_features(scores))
        return {"gain": torch.tanh(self.net(x).squeeze(-1))}


def center(z):
    return z - z.mean(-1, keepdim=True)


class SpatialStudent(nn.Module):
    """Version 2 primary model: 2x2 spatial tokens, two side queries, dense-view prediction."""

    def __init__(self, dv, dt, d=48, code=24, nhead=3, ff=96, dropout=0.1, change_mode="full",
                 query_prompt_drop=0.5, rel_keys=True, base_stopgrad=True):
        super().__init__()
        self.query_prompt_drop, self.rel_keys, self.base_stopgrad = query_prompt_drop, rel_keys, base_stopgrad
        assert change_mode in ("full", "detach", "omit")
        self.change_mode = change_mode
        self.vproj = nn.Linear(dv, d); self.tproj = nn.Linear(dt, d); self.pproj = nn.Linear(3, d)
        # DEVIATION (documented): separate, zero-initialized prompt projection for the queries. With a
        # shared randomly initialized projection the prompt term dominated the queries, randomizing
        # attention per example; on fixtures the model then fit noise instead of the planted cue.
        self.qtext = nn.Linear(dt, d); nn.init.zeros_(self.qtext.weight); nn.init.zeros_(self.qtext.bias)
        self.time_emb = nn.Linear(1, d)
        self.side_emb = nn.Parameter(torch.randn(2, d) * 0.02)
        self.cell_emb = nn.Parameter(torch.randn(4, d) * 0.02)
        self.gap = nn.Parameter(torch.randn(d) * 0.02)
        self.query_side = nn.Parameter(torch.randn(2, d) * 0.02)
        # DEVIATION from brief (documented): relative-side key embeddings (own / opposite / gap) per
        # query. Without them, routing side evidence to the matching query relies on a product of two
        # near-zero embeddings and the model failed to fit side signal even on training fixtures.
        self.rel_emb = nn.Parameter(torch.randn(3, d) * 0.5)
        self.register_buffer("rel_idx", torch.tensor([[0] * 8 + [2] + [1] * 8, [1] * 8 + [2] + [0] * 8]),
                             persistent=False)
        self.enc = nn.TransformerEncoderLayer(d, nhead, ff, dropout, activation="gelu",
                                              batch_first=True, norm_first=True)
        self.xattn = nn.MultiheadAttention(d, nhead, dropout=dropout, batch_first=True)
        self.qnorm = nn.LayerNorm(d)
        self.to_code = nn.Linear(d, code)
        self.delta = nn.Linear(code, 3)
        self.trans = nn.Sequential(nn.Linear(code + 3, 32), nn.GELU(), nn.Linear(32, 2))
        self.base = nn.Sequential(nn.Linear(2 * d + 3, 32), nn.GELU(), nn.Linear(32, 1))

    def tokens(self, grid, times):
        if grid is None or tuple(grid.shape[1:3]) != (4, 4):
            raise ValueError("SpatialStudent needs base_grid [B,4 frames,4 cells,D]; grid unavailable")
        B = grid.shape[0]
        side = torch.tensor([0, 0, 1, 1], device=grid.device)
        x = self.vproj(grid) + self.time_emb(times[..., None])[:, :, None] \
            + self.side_emb[side][None, :, None] + self.cell_emb[None, None]
        x = x.reshape(B, 16, -1)
        gap = self.gap.expand(B, 1, -1)
        return torch.cat([x[:, :8], gap, x[:, 8:]], 1)  # pre(8) | gap | post(8)

    def forward(self, base_grid, base_times, prompt_state, base_scores):
        tok = self.enc(self.tokens(base_grid, base_times))           # [B,17,d]
        probs = torch.softmax(base_scores, -1)
        qt = self.qtext(prompt_state)
        if self.training and self.query_prompt_drop > 0:  # drop the whole prompt vector per example
            keep = (torch.rand(qt.shape[0], 1, device=qt.device) >= self.query_prompt_drop).float()
            qt = qt * keep / (1 - self.query_prompt_drop)
        q = (qt + self.pproj(probs))[:, None] + self.query_side[None]
        B, L, D = tok.shape
        rel = self.rel_emb[self.rel_idx][None] if self.rel_keys else 0.0
        kv = (tok[:, None] + rel).expand(B, 2, L, D).reshape(B * 2, L, D)  # per-query keys
        a, _ = self.xattn(q.reshape(B * 2, 1, D), kv, kv, need_weights=False)
        a = a.reshape(B, 2, D)
        code = self.to_code(self.qnorm(q + a))                        # [B,2,code]
        delta = center(self.delta(code))                              # [B,2,3]
        dense = center(base_scores)[:, None] + delta
        change = torch.softmax(dense, -1) - probs[:, None]
        if self.change_mode == "detach":
            change = change.detach()
        elif self.change_mode == "omit":
            change = torch.zeros_like(change)
        trans = self.trans(torch.cat([code, change], -1))
        # DEVIATION (documented): the initial-correctness head reads stop-gradient tokens. Its dense,
        # easily memorized Y0 signal otherwise reshaped the shared evidence encoder and the model failed
        # to learn side evidence (fixture side accuracy 0.48 train -> 0.96 train with stop-gradient).
        tb = tok.detach() if self.base_stopgrad else tok
        ctx = torch.cat([tb.mean(1), self.tproj(prompt_state), confidence_features(base_scores)], -1)
        return {"base_logits": self.base(ctx).squeeze(-1), "transition_logits": trans,
                "dense_logits": dense, "codes": code}


class PooledStudent(nn.Module):
    """Capacity-matched pooled control: same heads, tokens are frame means (4 + gap)."""

    def __init__(self, dv, dt, **kw):
        super().__init__()
        self.inner = SpatialStudent(dv, dt, **kw)

    def forward(self, base_grid, base_times, prompt_state, base_scores):
        g = base_grid.mean(2, keepdim=True).expand_as(base_grid)
        return self.inner(g, base_times, prompt_state, base_scores)


class ResidualDecoder(nn.Module):
    """TRAINING ONLY: code + target time + cell -> residual of each added visible cell."""

    def __init__(self, code, dpca, hidden=64):
        super().__init__()
        self.cell = nn.Embedding(4, 16)
        self.net = nn.Sequential(nn.Linear(code + 1 + 16, hidden), nn.GELU(), nn.Linear(hidden, dpca))

    def forward(self, codes, extra_times):
        B = codes.shape[0]
        c = codes[:, :, None, None].expand(B, 2, 2, 4, -1)
        t = extra_times[:, :, :, None, None].expand(B, 2, 2, 4, 1)
        e = self.cell.weight[None, None, None].expand(B, 2, 2, 4, -1)
        return self.net(torch.cat([c, t, e], -1))  # [B,2,2,4,dpca]


def residual_targets(base_grid, base_times, extra_grid, extra_times):
    """Residual of each added cell from the nearest-in-time base frame of the SAME side, same cell.

    Side 0 (before) uses pre base frames 0,1; side 1 (after) uses post frames 2,3. Detached.
    """
    out = torch.empty_like(extra_grid)
    for s, frames in ((0, PRE), (1, POST)):
        bt = base_times[:, list(frames)]                       # [B,2]
        dist = (extra_times[:, s, :, None] - bt[:, None, :]).abs()  # [B,2 extra,2 base]
        near = dist.argmin(-1) + frames[0]                      # [B,2]
        ref = torch.stack([base_grid[torch.arange(len(near)), near[:, k]] for k in range(2)], 1)
        out[:, s] = extra_grid[:, s] - ref
    return out.detach()


def kl_teacher(pred_logits, teacher_logits, T=1.0):
    kl = F.kl_div((pred_logits / T).log_softmax(-1), (teacher_logits.detach() / T).softmax(-1),
                  reduction="none").sum(-1).mean()
    return kl * T * T


def cell_mask(res_target, mode="all", seed=0):
    """Training-only target selection over the 8 added cells per side: all | top4 | random4."""
    B = res_target.shape[0]
    if mode == "all":
        return torch.ones(B, 2, 2, 4, device=res_target.device)
    flat = res_target.norm(dim=-1).reshape(B, 2, 8)
    if mode == "top4":
        idx = flat.topk(4, -1).indices
    elif mode == "random4":
        g = torch.Generator().manual_seed(seed)
        idx = torch.rand(B, 2, 8, generator=g).argsort(-1)[..., :4].to(res_target.device)
    else:
        raise ValueError(mode)
    m = torch.zeros(B, 2, 8, device=res_target.device).scatter_(-1, idx, 1.0)
    return m.reshape(B, 2, 2, 4)


class BayesLinear(nn.Module):
    """Mean-field Gaussian linear layer. Because the layer is linear, the induced distribution over its
    outputs is exactly Gaussian: mean = x@mu + b, var = (x^2)@sigma^2 (local reparameterization).
    That makes a function-space KL at context points closed-form (FSVI for a Bayesian last layer)."""

    def __init__(self, fin, fout, init_logstd=-4.0):
        super().__init__()
        self.mu = nn.Linear(fin, fout)
        self.logstd = nn.Parameter(torch.full((fout, fin), init_logstd))

    def moments(self, x):
        m = self.mu(x)
        v = (x ** 2) @ torch.exp(2 * self.logstd).T + 1e-8
        return m, v

    def forward(self, x):
        m, v = self.moments(x)
        if self.training:
            return m + v.sqrt() * torch.randn_like(m), m, v
        return m, m, v


class BayesPooledHead(PooledHead):
    """PooledHead whose final transition layer is Bayesian (retry-value uncertainty);
    base (answer-correctness) head stays deterministic."""

    def __init__(self, dv, dt, width=64, dropout=0.15, **kw):
        super().__init__(dv, dt, width, dropout, **kw)
        body = list(self.trans.children())[:-1]
        self.trans_body = nn.Sequential(*body)
        self.trans_last = BayesLinear(32, 2)
        del self.trans

    def forward(self, frames, prompt, scores, **_ignored_inputs):
        h = self.vis(frames)
        if self.no_vision:
            h = torch.zeros_like(h)
        x, ctx = _side_inputs(h, self.txt(prompt), confidence_features(scores), self.no_change)
        s, m, v = self.trans_last(self.trans_body(x))
        return {"base_logits": self.base(ctx).squeeze(-1), "transition_logits": s,
                "trans_mean": m, "trans_var": v}


def corrupt_context(frames, prompt, scores, noise=1.0, gen=None):
    """Context points for function-space priors: frames shuffled across the batch (evidence no longer
    matches the question) plus Gaussian noise at the feature scale."""
    B = frames.shape[0]
    perm = torch.randperm(B, generator=gen)
    f = frames[perm]
    f = f + noise * f.std() * torch.randn(f.shape, generator=gen)
    return f, prompt, scores


def uap_penalty(trans_logits):
    """Uncertainty-aware prior: KL(Bernoulli(sigmoid(l)) || Bernoulli(0.5)) on context points,
    i.e. predictions about retry value should revert to maximal uncertainty off the data."""
    p = torch.sigmoid(trans_logits).clamp(1e-6, 1 - 1e-6)
    return (p * torch.log(2 * p) + (1 - p) * torch.log(2 * (1 - p))).mean()


def fsvi_kl(m, v, prior_var=1.0):
    """KL( N(m, v) || N(0, prior_var) ) per logit at context points, averaged."""
    return 0.5 * (v / prior_var + m ** 2 / prior_var - 1 - torch.log(v / prior_var)).mean()
