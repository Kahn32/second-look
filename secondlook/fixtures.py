"""GENERATED FIXTURES ONLY. Planted structure so the pipeline is exercised end to end.
Nothing computed from these is a research result.
"""
from __future__ import annotations

import numpy as np
import torch

from .features import Features, Targets
from .policies import Outcomes

FIXTURE_BANNER = "SYNTHETIC FIXTURE - NOT A RESEARCH RESULT"


def make_fixture(n_videos=400, q_per_video=2, dv=96, dt=64, seed=0):
    rng = np.random.default_rng(seed)
    N = n_videos * q_per_video
    vids = [f"fakevid{i // q_per_video:05d}" for i in range(N)]
    qids = [f"fakeq{i:06d}" for i in range(N)]
    cue = rng.normal(size=dv); cue /= np.linalg.norm(cue)
    grid = rng.normal(size=(N, 4, 4, dv)) * 0.5
    prompt = rng.normal(size=(N, dt))
    # latent: which side holds the evidence (0 before, 1 after, 2 none) and the cue cell
    side = rng.choice(3, N, p=[0.35, 0.35, 0.3])
    cell = rng.integers(0, 4, N)
    for i in range(N):
        if side[i] < 2:
            f = [0, 1] if side[i] == 0 else [2, 3]
            grid[i, f[1], cell[i]] += 2.5 * cue   # faint local cue, diluted by pooling
    correct = rng.integers(0, 3, N)
    scores = rng.normal(size=(N, 3)) * 1.5
    y0 = (scores.argmax(1) == correct).astype(int)
    teacher = np.repeat(scores[:, None], 2, 1) + rng.normal(size=(N, 2, 3)) * 0.3
    y = np.zeros((N, 3), int)
    for i in range(N):
        for a in (0, 1):
            good = side[i] == a
            teacher[i, a, correct[i]] += 3.0 if good else 0.0
            if not good:
                teacher[i, a, rng.integers(0, 3)] += 1.2  # distractor drift
        for a in (0, 1):
            y[i, a] = int(teacher[i, a].argmax() == correct[i])
        y[i, 2] = int(rng.random() < (0.5 * y[i, 0] + 0.5 * y[i, 1] + 0.1 if side[i] < 2 else y0[i] * 0.9))
    extra = rng.normal(size=(N, 2, 2, 4, dv)) * 0.5 + grid[:, [[0, 1], [2, 3]]]
    for i in range(N):
        if side[i] < 2:
            extra[i, side[i], :, cell[i]] += 1.5 * cue
    times = np.tile([0.25, 0.75, 0.25, 0.75], (N, 1))
    ext_t = np.tile([[0.125, 0.875], [0.125, 0.875]], (N, 1, 1))
    base_ms = 400 + rng.normal(0, 20, N); retry_ms = 560 + rng.normal(0, 25, (N, 3))
    T = lambda a: torch.tensor(a, dtype=torch.float32)
    feats = Features(T(grid), T(grid.mean(2)), T(times), T(prompt), T(scores))
    targets = Targets(T(teacher), T(extra), T(ext_t))
    outcomes = Outcomes(qids, vids, y0, y, base_ms, retry_ms)
    return feats, targets, outcomes, correct
