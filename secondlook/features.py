"""Train-only PCA + standardization and the feature/target/outcome containers.

Three stores are kept separate on purpose:
  Features  - what the student/router may see (base call only)
  Targets   - private teacher store (extra-frame grids, six-frame choice logits); training-only
  Outcomes  - correctness labels and observed costs (policies.Outcomes)
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace

import torch


@dataclass
class Features:
    grid: torch.Tensor | None   # [N,4,4,Dv] base frames (pre0,pre1,post0,post1) x 2x2 cells
    frames: torch.Tensor        # [N,4,Dv] pooled per-frame features
    times: torch.Tensor         # [N,4] normalized within-side timestamps
    prompt: torch.Tensor        # [N,Dt] last prompt-token hidden state
    scores: torch.Tensor        # [N,3] raw initial choice logits (uncalibrated)

    def index(self, idx):
        return replace(self, **{f.name: (None if getattr(self, f.name) is None else getattr(self, f.name)[idx])
                                for f in fields(self)})


@dataclass
class Targets:
    teacher_logits: torch.Tensor  # [N,2,3] six-frame choice logits for before/after
    extra_grid: torch.Tensor | None  # [N,2,2,4,Dv] added frames' cells (before: pre extras, after: post extras)
    extra_times: torch.Tensor     # [N,2,2] normalized times of added frames

    def index(self, idx):
        return Targets(self.teacher_logits[idx],
                       None if self.extra_grid is None else self.extra_grid[idx], self.extra_times[idx])


class PCA:
    def __init__(self, k: int = 32):
        self.k_req = k

    def fit(self, X: torch.Tensor, floor: float = 1e-3):
        X = X.double().reshape(-1, X.shape[-1])
        self.mean = X.mean(0)
        Xc = X - self.mean
        rank = int(torch.linalg.matrix_rank(Xc).item())
        self.k = max(1, min(self.k_req, rank, X.shape[1]))
        _, _, V = torch.linalg.svd(Xc, full_matrices=False)
        self.W = V[: self.k].T
        Z = Xc @ self.W
        self.mu = Z.mean(0); self.sd = Z.std(0).clamp_min(floor)
        return self

    def transform(self, X: torch.Tensor) -> torch.Tensor:
        sh = X.shape
        Z = ((X.double().reshape(-1, sh[-1]) - self.mean) @ self.W - self.mu) / self.sd
        return Z.float().reshape(*sh[:-1], self.k)

    def state(self):
        return {k: getattr(self, k) for k in ("k_req", "k", "mean", "W", "mu", "sd")}

    @classmethod
    def from_state(cls, s):
        p = cls(s["k_req"]); [setattr(p, k, v) for k, v in s.items()]; return p


@dataclass
class Prepared:
    feats: Features
    targets: Targets | None
    vis_pca: PCA
    txt_pca: PCA


def fit_transforms(train: Features, k: int = 32):
    """Fit on TRAINING BASE inputs only (never targets, never other splits)."""
    vis_src = train.grid if train.grid is not None else train.frames
    return PCA(k).fit(vis_src), PCA(k).fit(train.prompt)


def apply_transforms(f: Features, t: Targets | None, vis: PCA, txt: PCA) -> Prepared:
    f2 = replace(f, grid=None if f.grid is None else vis.transform(f.grid),
                 frames=vis.transform(f.frames), prompt=txt.transform(f.prompt))
    t2 = None
    if t is not None:
        t2 = Targets(t.teacher_logits, None if t.extra_grid is None else vis.transform(t.extra_grid),
                     t.extra_times)
    return Prepared(f2, t2, vis, txt)


def confidence_features(scores: torch.Tensor, T: float = 1.0) -> torch.Tensor:
    """Permutation-invariant: max prob, top-two margin, entropy."""
    p = torch.softmax(scores / T, -1)
    top = p.topk(2, -1).values
    ent = -(p * p.clamp_min(1e-12).log()).sum(-1)
    return torch.stack([top[:, 0], top[:, 0] - top[:, 1], ent], -1)
