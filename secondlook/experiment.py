"""Full comparison: baselines, quotas, ablations, paired bootstrap, tables, figure.

Evaluation defaults to the DEV split. The locked `eval` split is only used with
`locked=True`, and nothing is ever fitted or selected on it.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from . import policies as P
from .data import SPLITS, split_of_video
from .features import fit_transforms, apply_transforms
from .train import TrainCfg, train_router, predict, fit_router_temperature, labels
from .transitions import joint_nll

QUOTAS = (0.10, 0.25, 0.50)

VARIANTS = {  # name -> TrainCfg overrides
    "pooled_head": dict(kind="pooled"),
    "logistic": dict(kind="logistic"),
    "direct_gain": dict(kind="direct"),
    "pooled_no_vision": dict(kind="pooled", no_vision=True),
    "pooled_no_change": dict(kind="pooled", no_change=True),
    "spatial_trans_only": dict(kind="spatial", w_kl=0.0, w_feat=0.0),
    "spatial_kl": dict(kind="spatial", w_kl=0.5, w_feat=0.0),
    "spatial_full": dict(kind="spatial"),
    "pooled_student_full": dict(kind="pooled_student"),
    "spatial_swap_control": dict(kind="spatial", swap_control=True),
    "spatial_change_detach": dict(kind="spatial", change_mode="detach"),
    "spatial_change_omit": dict(kind="spatial", change_mode="omit"),
    "spatial_top4cells": dict(kind="spatial", cell_mode="top4"),
    "spatial_random4cells": dict(kind="spatial", cell_mode="random4"),
    "pooled_head_selT": dict(kind="pooled", select_on="transition"),
    "spatial_full_selT": dict(kind="spatial", select_on="transition"),
    "spatial_trans_only_selT": dict(kind="spatial", w_kl=0.0, w_feat=0.0, select_on="transition"),
    # Rudner-style uncertainty variants (pooled head; retry-value uncertainty)
    "pooled_uap": dict(kind="pooled", prior="uap", w_prior=0.1),
    "bayes_pooled": dict(kind="bayes_pooled"),
    "bayes_pooled_fsvi": dict(kind="bayes_pooled", prior="fsvi", w_prior=0.1),
    "pooled_ens5": dict(kind="pooled"),   # deep ensemble: 5 seeds averaged into one predictor
    "spatial_swap_control_selT": dict(kind="spatial", swap_control=True, select_on="transition"),
}
CORE = ("pooled_head", "logistic", "direct_gain", "spatial_trans_only", "spatial_kl", "spatial_full",
        "pooled_student_full", "spatial_swap_control")
UNCERTAINTY = ("pooled_head", "pooled_uap", "bayes_pooled", "bayes_pooled_fsvi", "pooled_ens5")
ENS_SEEDS = (101, 202, 303, 404, 505)


def split_indices(vids):
    s = np.array([split_of_video(v) for v in vids])
    return {k: np.nonzero(s == k)[0] for k in SPLITS}


def soft_side(o, sel, side_probs_before=0.5):
    """Expected correctness/latency when retried cases pick a side uniformly at random."""
    fb = P.final_correct(o, np.where(sel, P.BEFORE, P.KEEP)); fa = P.final_correct(o, np.where(sel, P.AFTER, P.KEEP))
    lb = P.latency(o, np.where(sel, P.BEFORE, P.KEEP)); la = P.latency(o, np.where(sel, P.AFTER, P.KEEP))
    w = side_probs_before
    return w * fb + (1 - w) * fa, w * lb + (1 - w) * la


def row(name, o, fc, lat, retries, forced=0):
    return {"policy": name, "n": len(o), "accuracy": float(np.mean(fc)), "retries": int(retries),
            "rescues": float(((o.y0 == 0) * fc).sum()), "damages": float(((o.y0 == 1) * (1 - fc)).sum()),
            "mean_ms": float(np.mean(lat)), "p95_ms": float(np.percentile(lat, 95)), "forced_negative": int(forced)}


def run(feats, targets, outcomes, correct_index, out_dir, seeds=(17, 29, 43), variants=CORE,
        epochs=50, locked=False, fixture=False, boot_reps=2000):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    sp = split_indices(outcomes.vids)
    ev_name = "eval" if locked else "dev"
    tr, dv, ca, ev = sp["train"], sp["dev"], sp["calib"], sp[ev_name]
    empty = [k for k, v in (("train", tr), ("dev", dv), ("calib", ca), (ev_name, ev)) if len(v) < 2]
    if empty:
        raise SystemExit(f"splits {empty} have <2 cached questions. The pilot only extracts TRAIN videos; "
                         f"run `extract --yes-full` before training/evaluation.")
    for a in ("dev", "calib", "eval"):
        assert not set(np.array(outcomes.vids)[tr]) & set(np.array(outcomes.vids)[sp[a]])
    vis, txt = fit_transforms(feats.index(tr))
    prep = apply_transforms(feats, targets, vis, txt)
    F, Tg = prep.feats, prep.targets
    O = {k: outcomes.subset(v) for k, v in sp.items()}
    oe = O[ev_name]

    # train-only average costs for decisions; observed costs for evaluation
    train_cost = O["train"].retry_ms.mean(0)

    # ----- MCQ temperature for entropy baseline (calibration split only) -----
    raw = feats.scores.numpy()
    T_mcq = P.fit_temperature(raw[ca], np.asarray(correct_index)[ca]) if len(ca) else 1.0
    ent = {"uncal": P.entropy(P.softmax(raw[ev], 1.0)), "cal": P.entropy(P.softmax(raw[ev], T_mcq))}

    rows, preds, train_logs, models = [], {}, {}, {}
    n = len(oe)
    rows.append(row("always_four", oe, oe.y0.astype(float), oe.base_ms, 0))
    rows.append(row("one_shot_uniform_six", oe, oe.y[:, 2].astype(float), oe.retry_ms[:, 2], 0))
    rows.append({**row("fixed_before@100%", oe, oe.y[:, 0].astype(float), oe.base_ms + oe.retry_ms[:, 0], n)})
    rows.append({**row("fixed_after@100%", oe, oe.y[:, 1].astype(float), oe.base_ms + oe.retry_ms[:, 1], n)})
    rows.append({"policy": "oracle_side(mean max(y0,yb,ya))", "n": n, "accuracy": P.oracle_accuracy(oe)})

    # ----- train routers -----
    for name in variants:
        gs, aux = [], []
        for s in (ENS_SEEDS if name.endswith("_ens5") else seeds):
            cfg = TrainCfg(seed=s, epochs=epochs, **VARIANTS[name])
            m, log = train_router(cfg, F.index(tr), O["train"], F.index(dv), O["dev"], Tg.index(tr))
            Tr = fit_router_temperature(m, F.index(ca), O["calib"]) if len(ca) else 1.0
            g, extra = predict(m, F.index(ev), temperature=1.0)
            gs.append(g); aux.append(extra)
            models.setdefault(name, m)
            log.pop("history", None); log["router_temperature_calib"] = Tr
            train_logs.setdefault(name, []).append(log)
            if extra is not None:
                y0, ya = labels(oe)
                log["eval_joint_nll"] = joint_nll(extra["base_logits"], extra["trans_logits"], y0, ya).item()
                log["eval_brier_p"] = float(np.mean((extra["p"] - oe.y0) ** 2))
                pa = (1 - extra["p"][:, None]) * extra["r"] + extra["p"][:, None] * (1 - extra["d"])
                log["eval_brier_marginal_ya"] = float(np.mean((pa - oe.y[:, :2]) ** 2))
                from .uncertainty import auroc
                pch = (1 - extra["p"][:, None]) * extra["r"] + extra["p"][:, None] * extra["d"]  # P(change)
                ch = oe.y[:, :2] != oe.y0[:, None]
                log["eval_auroc_change"] = float(np.nanmean([auroc(pch[:, j], ch[:, j]) for j in (0, 1)]))
                ph = (1 - extra["p"][:, None]) * extra["r"]
                hl = (oe.y0[:, None] == 0) & (oe.y[:, :2] == 1)
                log["eval_auroc_help"] = float(np.nanmean([auroc(ph[:, j], hl[:, j]) for j in (0, 1)]))
                if extra["dense_logits"] is not None:
                    log.update(teacher_metrics(extra["dense_logits"], Tg.teacher_logits[ev],
                                               F.scores[ev], Tg.teacher_logits[tr], F.scores[tr]))
        if name.endswith("_ens5"):  # one predictor: average the members' gains
            gs = [np.mean(gs, 0)]
        preds[name] = gs

    # ----- policies at quotas -----
    rng_reps = 200
    fin = {}
    for q in QUOTAS:
        k = int(np.floor(q * n))
        tag = f"@{int(q*100)}%"
        # random retry + random side (averaged over fixed seeds)
        accs, lats = [], []
        for r in range(rng_reps):
            sel = P.quota_select(np.random.default_rng(r).random(n), q, oe.qids)
            fc, lat = soft_side(oe, sel); accs.append(fc); lats.append(lat)
        rows.append(row("random_retry_random_side" + tag, oe, np.mean(accs, 0), np.mean(lats, 0), k))
        for ek, e in ent.items():
            sel = P.quota_select(e, q, oe.qids)
            fc, lat = soft_side(oe, sel); rows.append(row(f"entropy_{ek}_random_side" + tag, oe, fc, lat, k))
            a = np.where(sel, P.UNIFORM, P.KEEP)
            rows.append(row(f"entropy_{ek}_uniform" + tag, oe, P.final_correct(oe, a), P.latency(oe, a), k))
            for sd, nm in ((P.BEFORE, "before"), (P.AFTER, "after")):
                a = np.where(sel, sd, P.KEEP)
                rows.append(row(f"entropy_{ek}_fixed_{nm}" + tag, oe, P.final_correct(oe, a), P.latency(oe, a), k))
            # oracle side on entropy-selected cases
            best = np.maximum(oe.y[:, 0], oe.y[:, 1])
            rows.append(row(f"entropy_{ek}_oracle_side" + tag, oe, np.where(sel, best, oe.y0).astype(float),
                            P.latency(oe, np.where(sel, P.BEFORE, P.KEEP)), k))
        for name, gs in preds.items():
            fcs, lats, forced, side_only, rank_only = [], [], [], [], []
            for g in gs:
                bg, side = P.gain_side(g)
                a, neg = P.quota_policy(bg, side, q, oe.qids)
                fcs.append(P.final_correct(oe, a)); lats.append(P.latency(oe, a)); forced.append(neg.sum())
                sel = a > 0
                rank_only.append(soft_side(oe, sel)[0])          # model ranking, random side
                es = P.quota_select(ent["cal"], q, oe.qids)       # entropy ranking, model side
                side_only.append(P.final_correct(oe, np.where(es, side, P.KEEP)))
            rows.append(row(f"{name}" + tag, oe, np.mean(fcs, 0), np.mean(lats, 0), k, int(np.mean(forced))))
            rows.append(row(f"{name}[rank]+random_side" + tag, oe, np.mean(rank_only, 0), np.mean(lats, 0), k))
            rows.append(row(f"entropy_cal[select]+{name}[side]" + tag, oe, np.mean(side_only, 0), np.mean(lats, 0), k))
            fin[(name, q)] = np.mean(fcs, 0)

    # ----- cost-aware deployable policy: lambda tuned on DEV, threshold applied unchanged -----
    deploy = []
    for name in preds:
        if name.startswith("_"):
            continue
        m = models[name]  # first seed's model
        gd, _ = predict(m, F.index(dv)); ge, _ = predict(m, F.index(ev))
        best_lam, best_acc = 0.0, -1
        for lam in [0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3]:
            acc = P.final_correct(O["dev"], P.cost_aware(gd, train_cost[:2], lam)).mean()
            if acc > best_acc + 1e-9:
                best_lam, best_acc = lam, acc
        a = P.cost_aware(ge, train_cost[:2], best_lam)
        deploy.append({**row(f"{name}_cost_aware(lambda_dev={best_lam})", oe, P.final_correct(oe, a),
                             P.latency(oe, a), int((a > 0).sum()))})
    rows += deploy

    # ----- side accuracy where exactly one side succeeds -----
    side_acc = {}
    one = np.nonzero(oe.y[:, 0] != oe.y[:, 1])[0]
    for name, gs in preds.items():
        if name.startswith("_"):
            continue
        hits = [((np.argmax(g[one], 1) == 0) == (oe.y[one, 0] == 1)).mean() if len(one) else float("nan") for g in gs]
        side_acc[name] = {"acc": float(np.mean(hits)), "denominator": int(len(one))}

    # ----- paired bootstrap at 25% (by original video) -----
    boots = {}
    sel25 = P.quota_select(ent["cal"], 0.25, oe.qids)
    ent_rand = soft_side(oe, sel25)[0]
    for name in preds:
        if name.startswith("_") or (name, 0.25) not in fin:
            continue
        if "pooled_head" in preds and name != "pooled_head":
            boots[f"{name} - pooled_head @25%"] = P.paired_bootstrap(fin[(name, 0.25)], fin[("pooled_head", 0.25)],
                                                                    oe.vids, boot_reps, 0)
        boots[f"{name} - entropy_cal_random_side @25%"] = P.paired_bootstrap(fin[(name, 0.25)], ent_rand,
                                                                             oe.vids, boot_reps, 0)
    for b in boots.values():
        b["policies_held_fixed"] = "yes: each policy's selections are fixed; only videos resampled"

    transitions_tbl = transition_table(oe)
    meta = {"fixture": fixture, "evaluated_split": ev_name, "n": {k: int(len(v)) for k, v in sp.items()},
            "mcq_temperature_calib": T_mcq, "seeds": list(seeds), "vis_pca_k": vis.k, "txt_pca_k": txt.k,
            "train_cost_ms": train_cost.tolist()}
    res = {"meta": meta, "rows": rows, "bootstrap": boots, "side_accuracy": side_acc,
           "transitions": transitions_tbl, "train_logs": train_logs}
    (out / "results.json").write_text(json.dumps(res, indent=1, default=float))
    write_tables(res, out)
    plot(rows, out / "accuracy_vs_latency.png", fixture)
    return res


def teacher_metrics(dense_ev, teacher_ev, base_ev, teacher_tr, base_tr):
    """Held-out KL(teacher||pred) vs zero-delta and train-mean-delta baselines."""
    from .heads import center
    def kl(pred):
        t = teacher_ev.softmax(-1)
        return (t * (t.clamp_min(1e-12).log() - pred.log_softmax(-1))).sum(-1).mean().item()
    zero = center(base_ev)[:, None].expand_as(teacher_ev)
    mean_delta = (center(teacher_tr) - center(base_tr)[:, None]).mean(0)
    return {"teacher_kl_model": kl(dense_ev), "teacher_kl_zero_delta": kl(zero),
            "teacher_kl_train_mean_delta": kl(zero + mean_delta[None])}


def transition_table(o):
    t = {}
    for j, a in enumerate(("before", "after", "uniform")):
        y = o.y[:, j]
        t[a] = {"wrong->right": int(((o.y0 == 0) & (y == 1)).sum()), "right->wrong": int(((o.y0 == 1) & (y == 0)).sum()),
                "right->right": int(((o.y0 == 1) & (y == 1)).sum()), "wrong->wrong": int(((o.y0 == 0) & (y == 0)).sum())}
    t["before_after_disagree_correctness"] = int((o.y[:, 0] != o.y[:, 1]).sum())
    t["n"] = len(o)
    return t


def write_tables(res, out):
    banner = "> **SYNTHETIC FIXTURE - NOT A RESEARCH RESULT**\n\n" if res["meta"]["fixture"] else ""
    L = [banner + f"Evaluated split: `{res['meta']['evaluated_split']}`  n={res['meta']['n']}\n",
         "| policy | n | acc | retries | rescues | damages | mean ms | p95 ms | forced≤0 |", "|---|---|---|---|---|---|---|---|---|"]
    for r in res["rows"]:
        L.append("| " + " | ".join(str(round(r[k], 4)) if isinstance(r.get(k), float) else str(r.get(k, ""))
                                   for k in ("policy", "n", "accuracy", "retries", "rescues", "damages",
                                             "mean_ms", "p95_ms", "forced_negative")) + " |")
    L += ["", "## Paired bootstrap (video clusters)", "| comparison | diff | 95% CI | n_q | n_vid |", "|---|---|---|---|---|"]
    for k, b in res["bootstrap"].items():
        L.append(f"| {k} | {b['diff']:+.4f} | [{b['ci_lo']:+.4f}, {b['ci_hi']:+.4f}] | {b['n_questions']} | {b['n_videos']} |")
    (out / "results.md").write_text("\n".join(L) + "\n")
    T = [banner + "| action | wrong→right | right→wrong | right→right | wrong→wrong |", "|---|---|---|---|---|"]
    for a in ("before", "after", "uniform"):
        d = res["transitions"][a]
        T.append(f"| {a} | {d['wrong->right']} | {d['right->wrong']} | {d['right->right']} | {d['wrong->wrong']} |")
    T.append(f"\nBefore/after disagree in correctness: {res['transitions']['before_after_disagree_correctness']} / {res['transitions']['n']}")
    (out / "transitions.md").write_text("\n".join(T) + "\n")


def plot(rows, path, fixture):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    fams = {}
    for r in rows:
        if "mean_ms" not in r or "[" in r["policy"] or "cost_aware" in r["policy"]:
            continue
        fam = r["policy"].split("@")[0]
        fams.setdefault(fam, []).append((r["mean_ms"], r["accuracy"]))
    for fam, pts in fams.items():
        if not any(k in fam for k in ("spatial_full", "pooled_head", "entropy_cal_random_side", "random_retry",
                                      "always_four", "one_shot", "entropy_cal_uniform")):
            continue
        pts.sort(); xs, ys = zip(*pts)
        ax.plot(xs, ys, marker="o", label=fam)
    ax.set_xlabel("mean latency (ms, observed per-question costs)"); ax.set_ylabel("accuracy")
    ax.set_title(("SYNTHETIC FIXTURE - NOT A RESULT\n" if fixture else "") + "Accuracy vs latency (quotas 10/25/50%)")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
