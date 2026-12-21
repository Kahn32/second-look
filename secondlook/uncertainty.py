"""Answer uncertainty vs retry-value uncertainty (Rudner-style calibration analysis).

Two separate questions, reported separately:
  1. Answer uncertainty: is the frozen VLM's MCQ distribution calibrated, before and after
     scalar temperature scaling (fit on held-out data only)? ECE / NLL / Brier / AUROC(conf -> correct),
     for the initial (keep) answer and for every retry answer.
  2. Retry-value uncertainty: does initial-answer uncertainty predict whether a second look
     *changes correctness* (help or harm)? AUROC with video-clustered bootstrap CIs, plus the
     accuracy of "retry the least-confident q%" against random and oracle.

Temperature: fit on the calib split when it is present; otherwise (pilot caches hold train videos
only) cross-fitted over 5 video folds, and labelled as such. The locked eval split is never used
unless locked=True.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .data import split_of_video, stable_unit
from .policies import fit_temperature, softmax

ACTS = ("keep", "before", "after", "uniform")


def ece(p, y, bins=10):
    conf, pred = p.max(1), p.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def nll(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def brier(p, y):
    oh = np.eye(p.shape[1])[y]
    return float(((p - oh) ** 2).sum(1).mean())


def auroc(score, pos):
    """P(score_pos > score_neg) with ties = 0.5; nan if a class is empty."""
    score, pos = np.asarray(score, float), np.asarray(pos, bool)
    a, b = score[pos], score[~pos]
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    return float(((a[:, None] > b[None]).sum() + 0.5 * (a[:, None] == b[None]).sum()) / (len(a) * len(b)))


def boot_auroc(score, pos, vids, reps=2000, seed=0):
    uv, inv = np.unique(np.asarray(vids), return_inverse=True)
    groups = [np.where(inv == i)[0] for i in range(len(uv))]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        ix = np.concatenate([groups[i] for i in rng.integers(0, len(uv), len(uv))])
        v = auroc(score[ix], pos[ix])
        if not np.isnan(v):
            vals.append(v)
    lo, hi = (np.percentile(vals, [2.5, 97.5]) if vals else (np.nan, np.nan))
    return {"auroc": auroc(score, pos), "ci_lo": float(lo), "ci_hi": float(hi), "n_pos": int(np.sum(pos)),
            "n": int(len(pos))}


def aurc(conf, correct):
    """Area under risk-coverage (lower is better): abstain on least-confident first."""
    o = np.argsort(-conf, kind="stable")
    risk = np.cumsum(1 - correct[o]) / np.arange(1, len(o) + 1)
    return float(risk.mean())


def crossfit_T(logits, y, vids, folds=5):
    fold = np.array([int(stable_unit(v, "tfold") * folds) for v in vids])
    Ts = np.ones(len(y))
    for k in range(folds):
        tr = fold != k
        if (fold == k).any() and tr.sum() >= 5:
            Ts[fold == k] = fit_temperature(logits[tr], y[tr])
    return Ts


def _probs(logits, T):
    T = np.broadcast_to(np.asarray(T, float), (len(logits),))
    return np.stack([softmax(l[None], t)[0] for l, t in zip(logits, T)])


def analyze(O, labels, vids, splits, locked=False, reps=2000):
    """O: list of {action: outcome dict} (from pilot.load_tables); labels: correct indices."""
    y = np.asarray(labels); vids = np.asarray(vids); splits = np.asarray(splits)
    L = {a: np.stack([np.asarray(o[a]["scores"], float) for o in O]) for a in ACTS}
    C = {a: np.array([o[a]["correct"] for o in O]) for a in ACTS}
    P = {a: np.array([o[a]["pred"] for o in O]) for a in ACTS}
    has_calib = (splits == "calib").sum() >= 20
    report_split = "eval" if locked else ("dev" if (splits == "dev").any() else "train")
    ev = splits == report_split
    out = {"report_split": report_split, "n": int(ev.sum()), "n_videos": int(len(set(vids[ev]))),
           "temperature_mode": "fit on calib split" if has_calib else "cross-fitted over 5 video folds",
           "answer": {}, "retry_value": {}, "selective_retry": {}}
    if ev.sum() == 0:
        raise ValueError(f"no questions in report split {report_split}")
    for a in ACTS:
        if has_calib:
            cm = splits == "calib"; T = fit_temperature(L[a][cm], y[cm]); Tv = T
        else:
            Tv = crossfit_T(L[a][ev], y[ev], vids[ev]); T = float(np.median(Tv))
        row = {"T": T, "acc": float(C[a][ev].mean())}
        for tag, p in (("raw", _probs(L[a][ev], 1.0)), ("cal", _probs(L[a][ev], Tv))):
            row[tag] = {"ece": ece(p, y[ev]), "nll": nll(p, y[ev]), "brier": brier(p, y[ev]),
                        "auroc_conf_correct": auroc(p.max(1), C[a][ev] == 1), "aurc": aurc(p.max(1), C[a][ev])}
        out["answer"][a] = row
    # retry value: does initial uncertainty predict a correctness change?
    pk = _probs(L["keep"][ev], out["answer"]["keep"]["T"])
    srt = np.sort(pk, 1)
    unc = {"1-maxprob": 1 - pk.max(1), "entropy": -(pk * np.log(np.clip(pk, 1e-12, 1))).sum(1),
           "neg_margin": -(srt[:, -1] - srt[:, -2])}
    y0 = C["keep"][ev]
    for a in ("before", "after", "uniform"):
        ya = C[a][ev]
        ev_types = {"helps": (y0 == 0) & (ya == 1), "harms": (y0 == 1) & (ya == 0),
                    "changes_correctness": y0 != ya, "changes_answer": P["keep"][ev] != P[a][ev]}
        out["retry_value"][a] = {t: {"rate": float(m.mean()),
                                     **{u: boot_auroc(s, m, vids[ev], reps) for u, s in unc.items()}}
                                 for t, m in ev_types.items()}
    # selective retry: retry the q least-confident with each action
    o = np.argsort(-unc["1-maxprob"], kind="stable")
    rng = np.random.default_rng(0)
    for a in ("before", "after", "uniform"):
        res = {}
        for q in (0.1, 0.25, 0.5):
            k = int(np.floor(q * ev.sum()))
            fin = y0.copy(); fin[o[:k]] = C[a][ev][o[:k]]
            rnd = np.mean([np.where(np.isin(np.arange(len(y0)), rng.permutation(len(y0))[:k]),
                                    C[a][ev], y0).mean() for _ in range(200)])
            gain = np.clip(C[a][ev] - y0, 0, None)
            orc = y0.copy(); orc[np.argsort(-gain, kind="stable")[:k]] = np.maximum(y0, C[a][ev])[
                np.argsort(-gain, kind="stable")[:k]]
            res[str(q)] = {"uncertainty": float(fin.mean()), "random": float(rnd), "oracle": float(orc.mean())}
        out["selective_retry"][a] = res
    out["keep_acc"] = float(y0.mean())
    return out


def to_markdown(r, title="Uncertainty analysis"):
    f = lambda x: "nan" if x != x else f"{x:.3f}"
    s = [f"# {title}", "", f"Report split: **{r['report_split']}** — {r['n']} questions, {r['n_videos']} videos. "
         f"Temperature: {r['temperature_mode']}.", "", "## 1. Answer uncertainty (MCQ calibration)", "",
         "| action | acc | T | ECE raw→cal | NLL raw→cal | Brier raw→cal | AUROC(conf→correct) | AURC raw→cal |",
         "|---|---|---|---|---|---|---|---|"]
    for a, x in r["answer"].items():
        s.append(f"| {a} | {f(x['acc'])} | {x['T']:.2f} | {f(x['raw']['ece'])}→{f(x['cal']['ece'])} | "
                 f"{f(x['raw']['nll'])}→{f(x['cal']['nll'])} | {f(x['raw']['brier'])}→{f(x['cal']['brier'])} | "
                 f"{f(x['cal']['auroc_conf_correct'])} | {f(x['raw']['aurc'])}→{f(x['cal']['aurc'])} |")
    s += ["", "A single temperature does not change the max-prob ranking, so AUROC and AURC can only move if "
          "the temperature is cross-fitted per fold.", "",
          "## 2. Retry-value uncertainty: does initial uncertainty predict a correctness change?", "",
          "AUROC of the calibrated initial uncertainty for each event, with a 95% video-clustered bootstrap CI. "
          "0.5 means chance.", "",
          "| retry | event | rate | n_pos | 1-maxprob | entropy | neg margin |", "|---|---|---|---|---|---|---|"]
    for a, ev in r["retry_value"].items():
        for t, x in ev.items():
            c = lambda u: f"{f(x[u]['auroc'])} [{f(x[u]['ci_lo'])}, {f(x[u]['ci_hi'])}]"
            s.append(f"| {a} | {t} | {f(x['rate'])} | {x['1-maxprob']['n_pos']} | {c('1-maxprob')} | "
                     f"{c('entropy')} | {c('neg_margin')} |")
    s += ["", "## 3. Selective retry: retry the least-confident q% (final accuracy)", "",
          f"Keep-only accuracy: {f(r['keep_acc'])}", "", "| retry | q | uncertainty | random | oracle |",
          "|---|---|---|---|---|"]
    for a, qs in r["selective_retry"].items():
        for q, x in qs.items():
            s.append(f"| {a} | {q} | {f(x['uncertainty'])} | {f(x['random'])} | {f(x['oracle'])} |")
    return "\n".join(s) + "\n"


def run(O, labels, vids, out_dir, locked=False, title="Uncertainty analysis"):
    splits = [split_of_video(v) for v in vids]
    r = analyze(O, labels, vids, splits, locked=locked)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "uncertainty.json").write_text(json.dumps(r, indent=1))
    (out / "uncertainty.md").write_text(to_markdown(r, title))
    return r
