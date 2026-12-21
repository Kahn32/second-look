"""Router training. Labels select loss terms only; teacher targets only enter auxiliary losses."""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn.functional as F

from . import heads as H
from .data import stable_unit
from .features import Features, Targets
from .policies import Outcomes
from .transitions import transition_loss, joint_nll


@dataclass
class TrainCfg:
    kind: str = "spatial"        # spatial | pooled_student | pooled | logistic | direct
    lr: float = 1e-3
    weight_decay: float = 0.01
    batch: int = 32
    epochs: int = 50
    patience: int = 7
    seed: int = 17
    w_kl: float = 0.5
    w_feat: float = 0.1
    cell_mode: str = "all"       # all | top4 | random4
    change_mode: str = "full"    # full | detach | omit
    swap_control: bool = False   # negative control: swap teacher targets between sides
    select_on: str = "composite"  # composite (brief default) | transition (dev transition term only)
    no_vision: bool = False
    no_change: bool = False
    code: int = 24
    prior: str = "none"          # none | uap (uncertainty-aware prior) | fsvi (Bayesian last layer)
    w_prior: float = 0.1         # weight of the context-point regularizer
    prior_var: float = 1.0       # FSVI function-space prior variance on transition logits
    device: str = "cpu"


def set_seed(s):
    torch.manual_seed(s); np.random.seed(s)


def build(cfg: TrainCfg, dv, dt):
    if cfg.kind == "spatial":
        m = H.SpatialStudent(dv, dt, code=cfg.code, change_mode=cfg.change_mode)
    elif cfg.kind == "pooled_student":
        m = H.PooledStudent(dv, dt, code=cfg.code, change_mode=cfg.change_mode)
    elif cfg.kind == "bayes_pooled":
        m = H.BayesPooledHead(dv, dt)
    elif cfg.kind == "pooled":
        m = H.PooledHead(dv, dt, no_vision=cfg.no_vision, no_change=cfg.no_change)
    elif cfg.kind == "logistic":
        m = H.PooledHead(dv, dt, linear=True)
    elif cfg.kind == "direct":
        m = H.DirectGain(dv, dt)
    else:
        raise ValueError(cfg.kind)
    dec = H.ResidualDecoder(cfg.code, dv) if cfg.kind in ("spatial", "pooled_student") and cfg.w_feat > 0 else None
    return m, dec


def forward(model, f: Features):
    if isinstance(model, (H.SpatialStudent, H.PooledStudent)):
        return model(f.grid, f.times, f.prompt, f.scores)
    return model(frames=f.frames, prompt=f.prompt, scores=f.scores)


def labels(o: Outcomes, idx=None):
    idx = np.arange(len(o)) if idx is None else idx
    return torch.tensor(o.y0[idx], dtype=torch.float32), torch.tensor(o.y[idx, :2], dtype=torch.float32)


def swap_mask(qids):
    return torch.tensor([stable_unit(q, "swap") < 0.5 for q in qids])


def prepare_aux(f: Features, t: Targets, qids, cfg: TrainCfg):
    """Residual targets are computed BEFORE any swap; transition labels are never swapped."""
    teacher = t.teacher_logits.clone()
    res = None
    if t.extra_grid is not None and f.grid is not None:
        res = H.residual_targets(f.grid, f.times, t.extra_grid, t.extra_times)
    ext = t.extra_times.clone()
    if cfg.swap_control:
        m = swap_mask(qids)
        teacher[m] = teacher[m].flip(1)
        ext[m] = ext[m].flip(1)
        if res is not None:
            res[m] = res[m].flip(1)
    return teacher, res, ext


def loss_terms(cfg, out, y0, ya, teacher=None, res=None, ext=None, dec=None, step=0):
    if cfg.kind == "direct":
        l = F.mse_loss(out["gain"], ya - y0[:, None])
        return l, {"total": l.item(), "mse": l.item()}
    tot, l0, lt = transition_loss(out["base_logits"], out["transition_logits"], y0, ya)
    logs = {"base": l0.item(), "trans": lt.item()}
    if "dense_logits" in out and teacher is not None and cfg.w_kl > 0:
        kl = H.kl_teacher(out["dense_logits"], teacher)
        tot = tot + cfg.w_kl * kl; logs["kl"] = kl.item()
    if dec is not None and res is not None and cfg.w_feat > 0:
        pred = dec(out["codes"], ext)
        mask = H.cell_mask(res, cfg.cell_mode, seed=step)
        fl = (F.smooth_l1_loss(pred, res, reduction="none").mean(-1) * mask).sum() / mask.sum()
        tot = tot + cfg.w_feat * fl; logs["feat"] = fl.item()
    logs["total"] = tot.item()
    return tot, logs


def train_router(cfg: TrainCfg, ftr: Features, otr: Outcomes, fdev: Features, odev: Outcomes,
                 ttr: Targets | None = None):
    set_seed(cfg.seed)
    dv = (ftr.grid if ftr.grid is not None else ftr.frames).shape[-1]
    model, dec = build(cfg, dv, ftr.prompt.shape[-1])
    params = list(model.parameters()) + (list(dec.parameters()) if dec else [])
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    y0, ya = labels(otr); dy0, dya = labels(odev)
    aux = prepare_aux(ftr, ttr, otr.qids, cfg) if ttr is not None else (None, None, None)
    n = len(otr); g = torch.Generator().manual_seed(cfg.seed)
    best, best_state, bad, hist = float("inf"), None, 0, []
    t0 = time.perf_counter()
    for ep in range(cfg.epochs):
        model.train(); dec and dec.train()
        perm = torch.randperm(n, generator=g)
        ep_logs = []
        for i in range(0, n, cfg.batch):
            b = perm[i:i + cfg.batch]
            out = forward(model, ftr.index(b))
            a = [None if x is None else x[b] for x in aux]
            loss, logs = loss_terms(cfg, out, y0[b], ya[b], *a, dec=dec, step=ep * 10000 + i)
            if cfg.prior != "none":
                fb = ftr.index(b)
                cf = H.corrupt_context(fb.frames, fb.prompt, fb.scores, gen=g)
                co = model(frames=cf[0], prompt=cf[1], scores=cf[2])
                if cfg.prior == "uap":
                    reg = H.uap_penalty(co["transition_logits"])
                elif cfg.prior == "fsvi":
                    reg = H.fsvi_kl(co["trans_mean"], co["trans_var"], cfg.prior_var)
                else:
                    raise ValueError(cfg.prior)
                loss = loss + cfg.w_prior * reg; logs["prior"] = reg.item()
            opt.zero_grad(); loss.backward(); opt.step(); ep_logs.append(logs)
        dl = evaluate_loss(cfg, model, fdev, dy0, dya, cfg.select_on)
        hist.append({"epoch": ep, "dev": dl, **{k: float(np.mean([l[k] for l in ep_logs if k in l]))
                                               for k in ep_logs[0]}})
        if dl < best - 1e-6:
            best, best_state, bad = dl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state); model.eval()
    return model, {"cfg": asdict(cfg), "best_dev": best, "epochs_run": len(hist), "history": hist,
                   "trainable_params": H.n_params(model),
                   "decoder_params": H.n_params(dec) if dec else 0,
                   "train_seconds": time.perf_counter() - t0}


@torch.inference_mode()
def evaluate_loss(cfg, model, f, y0, ya, select_on="composite"):
    model.eval()
    out = forward(model, f)
    if cfg.kind == "direct":
        return F.mse_loss(out["gain"], ya - y0[:, None]).item()
    tot, _, lt = transition_loss(out["base_logits"], out["transition_logits"], y0, ya)
    return (lt if select_on == "transition" else tot).item()


@torch.inference_mode()
def predict(model, f: Features, temperature: float = 1.0):
    """Returns gains [N,2] (before, after) and (p, r, d) when available. Router logits may be
    divided by a shared positive temperature fitted on the calibration split."""
    model.eval()
    out = forward(model, f)
    if "gain" in out:
        return out["gain"].numpy(), None
    tl = out["transition_logits"]
    if "trans_var" in out:  # Bayesian last layer: probit approximation to the predictive mean
        tl = out["trans_mean"] / torch.sqrt(1 + np.pi * out["trans_var"] / 8)
    bl = out["base_logits"] / temperature; tl = tl / temperature
    p, r, d = torch.sigmoid(bl), torch.sigmoid(tl[..., 0]), torch.sigmoid(tl[..., 1])
    g = (1 - p[:, None]) * r - p[:, None] * d
    return g.numpy(), {"p": p.numpy(), "r": r.numpy(), "d": d.numpy(), "base_logits": bl, "trans_logits": tl,
                       "dense_logits": out.get("dense_logits")}


@torch.inference_mode()
def fit_router_temperature(model, f, o):
    """Shared positive temperature on frozen router logits, composite NLL on CALIBRATION only."""
    out = forward(model, f)
    if "base_logits" not in out:
        return 1.0
    y0, ya = labels(o)
    grid = np.exp(np.linspace(np.log(0.25), np.log(4), 81))
    losses = [joint_nll(out["base_logits"] / T, out["transition_logits"] / T, y0, ya).item() for T in grid]
    return float(grid[int(np.argmin(losses))])
