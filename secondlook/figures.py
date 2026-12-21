"""README figures. Static PNGs, light surface, validated categorical slots 1-3 + neutrals."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .policies import softmax
from .uncertainty import boot_auroc

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
ACTS = ("before", "after", "uniform")
NICE = {"before": "Look again before", "after": "Look again after", "uniform": "Look again, both sides"}


def _style():
    plt.rcParams.update({
        "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 10.5,
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": GRID, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "figure.dpi": 100,
        "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
    })


def _title(ax, t, sub=None):
    ax.set_title(t, loc="left", fontsize=13, fontweight="bold", color=INK, pad=24 if sub else 10)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=10, color=INK2, va="bottom")


def _arrays(O, labels, mask):
    y = np.asarray(labels)[mask]
    L = {a: np.stack([np.asarray(O[i][a]["scores"], float) for i in np.where(mask)[0]])
         for a in ("keep",) + ACTS}
    C = {a: np.array([O[i][a]["correct"] for i in np.where(mask)[0]]) for a in L}
    return y, L, C


def flips_not_fixes(O, labels, vids, mask, T, out):
    """AUROC of calibrated initial uncertainty (negative margin) for change / help / harm."""
    _style()
    y, L, C = _arrays(O, labels, mask)
    p = softmax(L["keep"], T); s = np.sort(p, 1); unc = -(s[:, -1] - s[:, -2])
    v = np.asarray(vids)[mask]
    events = [("changes right/wrong", lambda a: C["keep"] != C[a], BLUE),
              ("fixes a wrong answer", lambda a: (C["keep"] == 0) & (C[a] == 1), AQUA),
              ("breaks a right answer", lambda a: (C["keep"] == 1) & (C[a] == 0), ORANGE)]
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    rows, res = [], {}
    for i, a in enumerate(ACTS):
        for j, (name, fn, col) in enumerate(events):
            yy = i * 4 + j
            b = boot_auroc(unc, fn(a), v, reps=2000)
            res[f"{a}:{name}"] = b
            ax.plot([b["ci_lo"], b["ci_hi"]], [yy, yy], color=col, lw=2, solid_capstyle="round", alpha=0.9)
            ax.scatter([b["auroc"]], [yy], s=64, color=col, edgecolor=SURF, linewidth=2, zorder=3)
            ax.text(1.005, yy, f"{b['auroc']:.2f}  (n={b['n_pos']})", va="center", fontsize=9, color=INK2,
                    transform=ax.get_yaxis_transform())
        rows.append((i * 4 + 1, NICE[a]))
    ax.axvline(0.5, color=INK2, lw=1, ls=(0, (3, 3)))
    ax.text(0.495, 10.6, "chance", ha="right", fontsize=9, color=INK2)
    ax.set_yticks([r for r, _ in rows], [t for _, t in rows]); ax.invert_yaxis()
    ax.set_xlim(0.2, 1.0); ax.set_ylim(11, -1); ax.grid(axis="y", visible=False)
    ax.set_xlabel("AUROC of the model's first-look uncertainty  (dot = estimate, bar = 95% CI over videos)")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, markersize=8, label=n) for n, _, c in events]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, -0.42), ncol=3, fontsize=9.5,
              handletextpad=0.3, columnspacing=1.4)
    _title(ax, "Uncertainty predicts a flip, not which way it goes",
           f"How well does a wavering first answer predict what a second look will do? ({len(y)} held-out questions)")
    fig.tight_layout(); fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)
    return res


def budget_curve(O, labels, mask, T, out, action="after"):
    _style()
    y, L, C = _arrays(O, labels, mask)
    p = softmax(L["keep"], T); s = np.sort(p, 1); unc = -(s[:, -1] - s[:, -2])
    n = len(y); qs = np.linspace(0, 0.5, 51)
    order = np.argsort(-unc, kind="stable")
    gain = C[action] - C["keep"]
    o_order = np.argsort(-gain, kind="stable")
    rng = np.random.default_rng(0); perms = [rng.permutation(n) for _ in range(500)]

    def acc(ix):
        f = C["keep"].copy(); f[ix] = C[action][ix]; return f.mean()
    U = [acc(order[:int(q * n)]) for q in qs]
    R = [np.mean([acc(pm[:int(q * n)]) for pm in perms]) for q in qs]
    Orc = [acc(o_order[:int(q * n)]) for q in qs]
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.plot(qs * 100, Orc, color=INK2, lw=1.5, ls=(0, (4, 3)))
    ax.plot(qs * 100, R, color="#a3a3a3", lw=2)
    ax.plot(qs * 100, U, color=BLUE, lw=2)
    ax.axhline(C["keep"].mean(), color=GRID, lw=1.2)
    labs = [["if you knew which retries help", Orc[-1], INK2], ["retry at random", R[-1], "#7a7a7a"],
            ["retry the least confident", U[-1], BLUE]]
    labs.sort(key=lambda x: x[1])
    for k in range(1, len(labs)):                     # keep end labels >= 0.009 apart
        labs[k][1] = max(labs[k][1], labs[k - 1][1] + 0.009)
    for lab, yv, col in labs:
        ax.text(qs[-1] * 100 + 1.2, yv, lab, color=col, fontsize=9.5, va="center")
    ax.text(20, C["keep"].mean() - 0.006, f"never look again  {C['keep'].mean():.2f}", fontsize=9, color=INK2)
    ax.set_xlim(0, 75); ax.set_xticks([0, 10, 20, 30, 40, 50], [f"{x}%" for x in (0, 10, 20, 30, 40, 50)])
    ax.set_xlabel("share of questions given a second look (After, 6 extra frames)")
    ax.set_ylabel("final accuracy")
    ax.spines["bottom"].set_bounds(0, 50)
    _title(ax, "Retrying the least confident barely beats retrying at random",
           f"Held-out BlackSwan Detective questions (n={n}). The headroom is large; first-look uncertainty finds little of it.")
    fig.tight_layout(); fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)
    return {"keep": float(C["keep"].mean()), "q25": {"uncertainty": U[25], "random": R[25], "oracle": Orc[25]}}


def calibration(O, labels, mask, Ts, out):
    """ECE before -> after temperature scaling, per action (Ts: action -> T fit on calib)."""
    from .uncertainty import ece
    _style()
    y, L, C = _arrays(O, labels, mask)
    acts = ("keep",) + ACTS
    names = {"keep": "First look (4 frames)", **NICE}
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    for i, a in enumerate(acts):
        r, c = ece(softmax(L[a], 1.0), y), ece(softmax(L[a], Ts[a]), y)
        ax.plot([c, r], [i, i], color=GRID, lw=3, solid_capstyle="round", zorder=1)
        ax.scatter([r], [i], s=70, color=ORANGE, edgecolor=SURF, linewidth=2, zorder=3)
        ax.scatter([c], [i], s=70, color=BLUE, edgecolor=SURF, linewidth=2, zorder=3)
        ax.text(r + 0.01, i, f"{r:.2f}", va="center", fontsize=9, color=INK2)
        ax.text(c - 0.01, i, f"{c:.2f}", va="center", ha="right", fontsize=9, color=INK2)
        ax.text(0.405, i, f"T = {Ts[a]:.1f}", va="center", fontsize=9, color=INK2)
    ax.set_yticks(range(len(acts)), [names[a] for a in acts]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 0.45); ax.set_xlabel("expected calibration error (lower is better)")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, markersize=8, label=n)
               for n, c in (("raw", ORANGE), ("one temperature, fit on the calibration split", BLUE))]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, -0.62), ncol=2, fontsize=9.5)
    _title(ax, "One number fixes the overconfidence",
           "SmolVLM is far too sure of itself; a single temperature per action brings it in line.")
    fig.tight_layout(); fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)


def serving(bench, out):
    _style()
    m = bench["measured"]; Bs = sorted(m, key=int)
    vis = [m[b]["vision_ms"] / int(b) / 1000 for b in Bs]; lm = [m[b]["lm_ms"] / int(b) / 1000 for b in Bs]
    fig, ax = plt.subplots(figsize=(8.2, 3.4))
    yy = np.arange(len(Bs))
    ax.barh(yy, vis, color=BLUE, height=0.56, edgecolor=SURF, linewidth=2)
    ax.barh(yy, lm, left=vis, color=ORANGE, height=0.56, edgecolor=SURF, linewidth=2)
    for i, b in enumerate(Bs):
        ax.text(vis[i] + lm[i] + 0.2, i, f"{vis[i] + lm[i]:.1f} s per request", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(yy, [f"batch of {b}" for b in Bs]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(v + l for v, l in zip(vis, lm)) * 1.3)
    ax.set_xlabel("seconds per second-look request (10 frames, Apple M4, 16 GB)")
    ax.legend(["vision encoder", "language model"], loc="upper right", ncol=2,
              fontsize=9.5)
    _title(ax, "On a laptop, batching second looks makes each one slower",
           "Batched answers match serial ones to 1e-4. The memory wall arrives before the compute is shared.")
    fig.tight_layout(); fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)


def make_all(O, labels, vids, splits, Ts, bench_path, out_dir):
    T = Ts["keep"]
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    held = np.isin(np.asarray(splits), ["dev", "eval"])
    r = {"held_out_n": int(held.sum())}
    r["flips"] = flips_not_fixes(O, labels, vids, held, T, out / "flips_not_fixes.png")
    r["budget"] = budget_curve(O, labels, held, T, out / "budget.png")
    calibration(O, labels, held, Ts, out / "calibration.png")
    serving(json.loads(Path(bench_path).read_text()), out / "serving.png")
    (out / "figures.json").write_text(json.dumps(r, indent=1, default=float))
    return r
