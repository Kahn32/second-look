"""Offline extraction + pilot diagnostics with the frozen VLM.

Per question, four independent deterministic calls: keep (4 frames), before, after, uniform (6 each).
Stores:
  features/ (keep only): base grid [4,4,D], pooled frames, prompt state, raw scores, timestamps
  targets/  (before/after): extra-frame grids [2,4,D] and full six-frame scores  [TRAINING ONLY]
  outcomes/ (all actions): scores, pred, correct, timestamps, token counts, timings
Online timings are measured per call after a warm-up call that is excluded.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .cache import Cache
from .data import Record, pilot_selection, split_of_video
from .features import Features, Targets
from .policies import Outcomes, oracle_accuracy
from .sampling import extra_positions, frame_plan, target_positions
from .video import probe_pts, decode_indices

ACTIONS = ("keep", "before", "after", "uniform")


def run_question(adapter, cache: Cache, r: Record, force=False):
    vid, qid = r.video_id, r.question_id
    if not force and all(cache.has("outcomes", vid, qid, a) for a in ACTIONS):
        return False
    td = time.perf_counter()
    pre_pts, post_pts = probe_pts(r.pre_path), probe_pts(r.post_path)
    probe_ms = (time.perf_counter() - td) * 1000
    pre_dur, post_dur = pre_pts[-1] - pre_pts[0], post_pts[-1] - post_pts[0]
    for a in ACTIONS:
        plan = frame_plan(pre_pts, post_pts, a)
        t = time.perf_counter()
        pre = decode_indices(r.pre_path, plan.pre.indices); post = decode_indices(r.post_path, plan.post.indices)
        dec_ms = (time.perf_counter() - t) * 1000
        res = adapter.score(pre, post, r.question, list(r.choices))
        norm = lambda ts, dur: [x / dur if dur > 0 else 0.0 for x in ts]
        pt, qt = norm(plan.pre.times, pre_dur), norm(plan.post.times, post_dur)
        timing = {"probe": probe_ms, "decode": dec_ms, **res["ms"]}
        if a == "keep":
            cache.put("features", vid, qid, a, {
                "grid": res["grid"], "frames": res["frames"], "prompt": res["prompt_state"],
                "scores": res["scores"], "times": torch.tensor(pt + qt)})
        elif a in ("before", "after"):
            side = plan.pre if a == "before" else plan.post
            nimg_pre = len(plan.pre.indices)
            ex = target_positions(plan, "pre" if a == "before" else "post")
            img_ix = [k if a == "before" else nimg_pre + k for k in ex]
            cache.put("targets", vid, qid, a, {
                "extra_grid": res["grid"][img_ix], "teacher_scores": res["scores"],
                "extra_times": torch.tensor([(pt if a == "before" else qt)[k] for k in ex])})
        cache.put("outcomes", vid, qid, a, {
            "scores": res["scores"], "pred": res["pred"], "correct": int(res["pred"] == r.correct_index),
            "pre_idx": plan.pre.indices, "post_idx": plan.post.indices, "pre_times": plan.pre.times,
            "post_times": plan.post.times, "duplicates": plan.pre.duplicates + plan.post.duplicates,
            "n_input_tokens": res["n_input_tokens"], "n_visual_tokens": res["n_visual_tokens"],
            "ms": timing, "video_id": vid, "split": split_of_video(vid)})
    return True


def load_tables(cache: Cache, recs: list[Record]):
    """Assemble Features / Targets / Outcomes from cache (only complete questions)."""
    F, T, O = [], [], []
    keep = []
    for r in recs:
        k = (r.video_id, r.question_id)
        if not all(cache.has("outcomes", *k, a) for a in ACTIONS):
            continue
        keep.append(r)
        F.append(cache.get("features", *k, "keep"))
        T.append([cache.get("targets", *k, a) for a in ("before", "after")])
        O.append({a: cache.get("outcomes", *k, a) for a in ACTIONS})
    st = lambda key: torch.stack([f[key] for f in F])
    feats = Features(st("grid"), st("frames"), st("times").float(), st("prompt"), st("scores"))
    targets = Targets(torch.stack([torch.stack([t[0]["teacher_scores"], t[1]["teacher_scores"]]) for t in T]),
                      torch.stack([torch.stack([t[0]["extra_grid"], t[1]["extra_grid"]]) for t in T]).reshape(
                          len(T), 2, 2, 4, -1),
                      torch.stack([torch.stack([t[0]["extra_times"], t[1]["extra_times"]]) for t in T]).float())
    call_ms = lambda o: o["ms"]["preprocess"] + o["ms"]["backbone"] + o["ms"]["decode"]
    outcomes = Outcomes([r.question_id for r in keep], [r.video_id for r in keep],
                        np.array([o["keep"]["correct"] for o in O]),
                        np.array([[o[a]["correct"] for a in ("before", "after", "uniform")] for o in O]),
                        np.array([call_ms(o["keep"]) for o in O]),
                        np.array([[call_ms(o[a]) for a in ("before", "after", "uniform")] for o in O]))
    return feats, targets, outcomes, [r.correct_index for r in keep], O


def controls(adapter, recs: list[Record], n=10, seed=0):
    """Text-only, shuffled visual evidence (other video's frames), option permutation."""
    rng = np.random.default_rng(seed)
    sub = recs[:n]
    rows = []
    frames = []
    for r in sub:
        plan = frame_plan(probe_pts(r.pre_path), probe_pts(r.post_path), "keep")
        frames.append((decode_indices(r.pre_path, plan.pre.indices), decode_indices(r.post_path, plan.post.indices)))
    for i, r in enumerate(sub):
        ch = list(r.choices)
        base = adapter.score(*frames[i], r.question, ch, keep_grid=False)
        txt = adapter.score([], [], r.question, ch, text_only=True)
        j = (i + 1 + int(rng.integers(0, max(1, len(sub) - 1)))) % len(sub) if len(sub) > 1 else i
        shuf = adapter.score(*frames[j], r.question, ch, keep_grid=False)
        perm = [ch[2], ch[0], ch[1]]  # cyclic shift: original k -> new (k+1)%3
        pr = adapter.score(*frames[i], r.question, perm, keep_grid=False)
        rows.append({"question_id": r.question_id, "pred": base["pred"], "text_only_pred": txt["pred"],
                     "shuffled_pred": shuf["pred"], "perm_consistent": int((pr["pred"] - 1) % 3 == base["pred"]),
                     "correct": int(base["pred"] == r.correct_index),
                     "text_only_correct": int(txt["pred"] == r.correct_index),
                     "shuffled_correct": int(shuf["pred"] == r.correct_index),
                     "score_change_vs_shuffled": float((base["scores"] - shuf["scores"]).abs().max())})
    return rows


def report(O, recs, ctrl=None):
    n = len(O)
    y0 = np.array([o["keep"]["correct"] for o in O])
    y = {a: np.array([o[a]["correct"] for o in O]) for a in ("before", "after", "uniform")}
    preds = {a: [o[a]["pred"] for o in O] for a in ACTIONS}
    vids_diff = {recs[i].video_id for i in range(n) if y["before"][i] != y["after"][i]}
    rep = {
        "n_questions": n, "n_videos": len({r.video_id for r in recs[:n]}),
        "option_frequencies": {a: dict(Counter("ABC"[p] for p in preds[a])) for a in ACTIONS},
        "accuracy": {"keep": float(y0.mean()), **{a: float(v.mean()) for a, v in y.items()}},
        "corrections": {a: int(((y0 == 0) & (v == 1)).sum()) for a, v in y.items()},
        "regressions": {a: int(((y0 == 1) & (v == 0)).sum()) for a, v in y.items()},
        "changed_answer": {a: int(sum(p != q for p, q in zip(preds["keep"], preds[a]))) for a in y},
        "changed_correctness": {a: int((y0 != v).sum()) for a, v in y.items()},
        "before_after_answer_disagree": int(sum(p != q for p, q in zip(preds["before"], preds["after"]))),
        "before_after_correctness_disagree_videos": len(vids_diff),
        "unique_success_before": int(((y["before"] == 1) & (y["after"] == 0)).sum()),
        "unique_success_after": int(((y["after"] == 1) & (y["before"] == 0)).sum()),
        "oracle_accuracy_max(y0,yb,ya)": float(np.maximum(y0, np.maximum(y["before"], y["after"])).mean()) if n else None,
        "duplicate_frame_indices": int(sum(o[a]["duplicates"] for o in O for a in ACTIONS)),
        "visual_tokens": sorted({o[a]["n_visual_tokens"] for o in O for a in ACTIONS}),
        "mean_ms": {a: {k: float(np.mean([o[a]["ms"][k] for o in O])) for k in O[0][a]["ms"]} for a in ACTIONS} if n else {},
    }
    warn = []
    if len(vids_diff) < 5:
        warn.append("LOW SIGNAL (tentative pilot heuristic): fewer than 5 pilot videos differ in correctness "
                    "between Before and After. Recommend a larger diagnostic sample or a binary keep/uniform fallback.")
    top = max(rep["option_frequencies"]["keep"].values()) if n else 0
    if n and top / n > 0.8:
        warn.append("Model predicts one letter for >80% of questions: check prompt/scoring before collecting labels.")
    if ctrl:
        rep["controls"] = {
            "n": len(ctrl), "acc": float(np.mean([c["correct"] for c in ctrl])),
            "text_only_acc": float(np.mean([c["text_only_correct"] for c in ctrl])),
            "shuffled_acc": float(np.mean([c["shuffled_correct"] for c in ctrl])),
            "pred_changed_vs_text_only": int(sum(c["pred"] != c["text_only_pred"] for c in ctrl)),
            "pred_changed_vs_shuffled": int(sum(c["pred"] != c["shuffled_pred"] for c in ctrl)),
            "permutation_consistency": float(np.mean([c["perm_consistent"] for c in ctrl])),
            "mean_max_score_change_vs_shuffled": float(np.mean([c["score_change_vs_shuffled"] for c in ctrl]))}
        if rep["controls"]["pred_changed_vs_shuffled"] == 0 and rep["controls"]["pred_changed_vs_text_only"] == 0:
            warn.append("Visual input barely matters on the control subset: diagnose feature alignment and prompt first.")
    rep["warnings"] = warn
    return rep


def run_pilot(adapter, recs, cache: Cache, out_dir, n_videos=50, n_controls=10, warmup=True, log=print):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    sel = pilot_selection(recs, n_videos)
    if not sel:
        raise RuntimeError("no training-split videos available for the pilot")
    if warmup:  # excluded from timings
        r = sel[0]; pl = frame_plan(probe_pts(r.pre_path), probe_pts(r.post_path), "keep")
        adapter.score(decode_indices(r.pre_path, pl.pre.indices), decode_indices(r.post_path, pl.post.indices),
                      r.question, list(r.choices), keep_grid=False)
    failures = []
    for i, r in enumerate(sel):
        try:
            did = run_question(adapter, cache, r)
            log(f"[{i+1}/{len(sel)}] {r.question_id} {'extracted' if did else 'cached'}")
        except Exception as e:  # count and continue
            failures.append({"question_id": r.question_id, "error": repr(e)})
            log(f"[{i+1}/{len(sel)}] FAILED {r.question_id}: {e!r}")
    feats, targets, outcomes, ci, O = load_tables(cache, sel)
    done = [r for r in sel if r.question_id in set(outcomes.qids)]
    ctrl = controls(adapter, done, n_controls) if n_controls else None
    rep = report(O, done, ctrl)
    rep["failures"] = failures
    rep["manifest"] = cache.write_manifest({"pilot_questions": len(done), "failures": len(failures)})
    (out / "pilot_report.json").write_text(json.dumps(rep, indent=1))
    return rep
