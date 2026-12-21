"""Retry policies and offline evaluation.

Outcome table (all numpy, N questions):
  y0 [N]            initial four-frame correctness
  y  [N,3]          correctness after before / after / uniform six-frame calls
  base_ms [N]       observed initial-call latency
  retry_ms [N,3]    observed six-frame call latency per action
Actions: 0 keep, 1 before, 2 after, 3 uniform. Policy = int array [N].
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .data import stable_unit

KEEP, BEFORE, AFTER, UNIFORM = 0, 1, 2, 3


@dataclass
class Outcomes:
    qids: list
    vids: list
    y0: np.ndarray
    y: np.ndarray
    base_ms: np.ndarray
    retry_ms: np.ndarray

    def __len__(self):
        return len(self.y0)

    def subset(self, idx):
        idx = np.asarray(idx)
        return Outcomes([self.qids[i] for i in idx], [self.vids[i] for i in idx],
                        self.y0[idx], self.y[idx], self.base_ms[idx], self.retry_ms[idx])


def final_correct(o: Outcomes, actions: np.ndarray) -> np.ndarray:
    out = o.y0.astype(float).copy()
    m = actions > 0
    out[m] = o.y[np.nonzero(m)[0], actions[m] - 1]
    return out


def latency(o: Outcomes, actions: np.ndarray) -> np.ndarray:
    lat = o.base_ms.astype(float).copy()
    m = actions > 0
    lat[m] += o.retry_ms[np.nonzero(m)[0], actions[m] - 1]
    return lat


def tie_key(qids) -> np.ndarray:
    return np.array([stable_unit(q, "tie") for q in qids])


def quota_select(score: np.ndarray, q: float, qids) -> np.ndarray:
    """Exactly floor(q*N) indices with highest score; ties broken by stable hash of qid."""
    n = len(score); k = int(math.floor(q * n + 1e-9))
    order = np.lexsort((tie_key(qids), -np.asarray(score, float)))
    sel = np.zeros(n, bool); sel[order[:k]] = True
    return sel


def quota_policy(score, side_action, q, qids):
    """side_action [N] in {1,2,3}; returns (actions, forced_negative mask)."""
    sel = quota_select(score, q, qids)
    act = np.where(sel, side_action, KEEP)
    return act, sel & (np.asarray(score) <= 0)


def gain_side(g: np.ndarray):
    """g [N,2] predicted gains for (before, after) -> best gain, action in {1,2}."""
    best = np.argmax(g, 1)  # ties -> before (deterministic)
    return g[np.arange(len(g)), best], best + 1


def cost_aware(g: np.ndarray, cost_ms: np.ndarray, lam: float) -> np.ndarray:
    """Choose largest positive g_a - lam*cost_a (train-average costs); keep has 0."""
    net = g - lam * cost_ms[None, :]
    best = np.argmax(net, 1)
    return np.where(net[np.arange(len(g)), best] > 0, best + 1, KEEP)


def fit_threshold(best_gain_dev: np.ndarray, target_rate: float) -> float:
    """Deployable threshold from dev so ~target_rate retry; applied unchanged elsewhere."""
    if target_rate <= 0:
        return float("inf")
    return float(np.quantile(best_gain_dev, 1 - target_rate))


def entropy(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-12, 1)
    return -(p * np.log(p)).sum(-1)


def softmax(z, T=1.0):
    z = np.asarray(z, float) / T
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Scalar temperature by NLL grid+refine on held-out (calibration) data only."""
    def nll(T):
        p = softmax(logits, T)
        return -np.log(np.clip(p[np.arange(len(labels)), labels], 1e-12, 1)).mean()
    grid = np.exp(np.linspace(np.log(0.05), np.log(20), 400))
    T = grid[np.argmin([nll(t) for t in grid])]
    for _ in range(40):
        lo, hi = T / 1.05, T * 1.05
        T = min((lo, T, hi), key=nll)
    return float(T)


def summarize(o: Outcomes, actions: np.ndarray, name: str = "", forced_negative=None) -> dict:
    fc = final_correct(o, actions); lat = latency(o, actions)
    retried = actions > 0
    return {
        "policy": name, "n": int(len(o)), "accuracy": float(fc.mean()),
        "retries": int(retried.sum()),
        "rescues": int(((o.y0 == 0) & (fc == 1)).sum()),
        "damages": int(((o.y0 == 1) & (fc == 0)).sum()),
        "mean_ms": float(lat.mean()), "p95_ms": float(np.percentile(lat, 95)),
        "forced_negative": int(forced_negative.sum()) if forced_negative is not None else 0,
    }


def oracle_accuracy(o: Outcomes) -> float:
    return float(np.maximum(o.y0, np.maximum(o.y[:, 0], o.y[:, 1])).mean())


def paired_bootstrap(a: np.ndarray, b: np.ndarray, vids, reps=2000, seed=0) -> dict:
    """Mean(a-b) with percentile CI, resampling original videos (clusters) with replacement."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    uv, inv = np.unique(np.asarray(vids), return_inverse=True)
    dsum = np.bincount(inv, a - b, len(uv)); cnt = np.bincount(inv, minlength=len(uv))
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(uv), (reps, len(uv)))
    boots = dsum[pick].sum(1) / cnt[pick].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": float((a - b).mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "n_questions": int(len(a)), "n_videos": int(len(uv)), "reps": reps, "seed": seed}
