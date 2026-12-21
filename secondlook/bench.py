"""Serving benchmark for second-look requests (multi-client batching, after Vijaykumar et al.).

Measured on the device (MPS), with real BlackSwan frames:
  * service time of one forward pass for microbatches of B six-frame retry requests (B = 1, 2, 4, ...),
    split into vision encoder vs language model (forward hooks with device syncs),
  * a correctness check: batched answer scores must match serial ones (left padding).
Then an offline queue simulation driven by those *measured* service times: Poisson arrivals at
several loads, serial FIFO vs batch-up-to-B with a max wait window W. Reports throughput, mean
wait, p50 / p95 latency. The arrivals are simulated, not observed, and the report says so.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .sampling import frame_plan
from .video import decode_indices, probe_pts
from .vlm import sync


def _requests(recs, n, action="before"):
    out = []
    for r in recs[:n]:
        plan = frame_plan(probe_pts(r.pre_path), probe_pts(r.post_path), action)
        out.append((decode_indices(r.pre_path, plan.pre.indices), decode_indices(r.post_path, plan.post.indices),
                    r.question, list(r.choices)))
    return out


def _encode_batch(ad, reqs):
    from PIL import Image
    texts, images = [], []
    for pre, post, q, ch in reqs:
        imgs = [Image.fromarray(f).convert("RGB").resize((ad.side, ad.side), Image.BILINEAR)
                for f in list(pre) + list(post)]
        texts.append(ad.proc.apply_chat_template(ad.messages(len(pre), len(post), q, ch), add_generation_prompt=True))
        images.append(imgs)
    ad.proc.tokenizer.padding_side = "left"
    if type(ad).__name__ == "QwenVLAdapter":
        flat = [i for im in images for i in im]
        return ad.proc(text=texts, images=flat, return_tensors="pt", padding=True).to(ad.device)
    return ad.proc(text=texts, images=images, do_image_splitting=False, return_tensors="pt",
                   padding=True).to(ad.device)


def timed_forward(ad, enc):
    torch = ad.torch
    vis = ad._vision_module() if hasattr(ad, "_vision_module") else ad.model.model.vision_model
    st = {}

    def pre(m, i):
        sync(ad.device); st["v0"] = time.perf_counter()

    def post(m, i, o):
        sync(ad.device); st["v"] = st.get("v", 0) + time.perf_counter() - st["v0"]
    h1, h2 = vis.register_forward_pre_hook(pre), vis.register_forward_hook(post)
    try:
        sync(ad.device); t = time.perf_counter()
        with torch.inference_mode():
            out = ad.model(**enc)
        sync(ad.device); tot = time.perf_counter() - t
    finally:
        h1.remove(); h2.remove()
    scores = out.logits[:, -1].float()[:, ad.cand_ids].cpu()
    return scores, tot * 1000, st.get("v", 0) * 1000


def measure(ad, reqs, batch_sizes=(1, 2, 4), reps=3):
    res = {}
    serial = []
    for r in reqs:  # reference scores, one by one
        s, _, _ = timed_forward(ad, _encode_batch(ad, [r])); serial.append(s[0])
    serial = np.stack(serial)
    for B in batch_sizes:
        tots, viss, diffs, agree = [], [], [], []
        for _ in range(reps):
            for k in range(0, len(reqs) - B + 1, B):
                enc = _encode_batch(ad, reqs[k:k + B])
                s, tot, v = timed_forward(ad, enc)
                tots.append(tot); viss.append(v)
                diffs.append(float(np.abs(s.numpy() - serial[k:k + B]).max()))
                agree += list(s.numpy().argmax(1) == serial[k:k + B].argmax(1))
        res[B] = {"service_ms_mean": float(np.mean(tots)), "service_ms_p95": float(np.percentile(tots, 95)),
                  "per_request_ms": float(np.mean(tots) / B), "vision_ms": float(np.mean(viss)),
                  "lm_ms": float(np.mean(tots) - np.mean(viss)), "max_abs_score_diff_vs_serial": float(max(diffs)),
                  "argmax_agreement_vs_serial": float(np.mean(agree)), "n_batches": len(tots)}
    return res


def simulate(service, load, n=4000, max_wait_ms=50.0, seed=0):
    """service: {B: mean service ms}; load: arrivals as a fraction of serial capacity."""
    rng = np.random.default_rng(seed)
    s1 = service[1]
    rate = load / s1                       # arrivals per ms
    arr = np.cumsum(rng.exponential(1 / rate, n))
    out = {}
    # serial FIFO
    free, lat = 0.0, []
    for a in arr:
        start = max(a, free); free = start + s1; lat.append(free - a)
    out["serial"] = lat
    # dynamic batching: when the server frees, take up to Bmax queued; wait up to W for a fuller batch
    Bmax = max(service)
    free, i, lat = 0.0, 0, np.zeros(n)
    while i < n:
        t = max(free, arr[i])                                  # server ready and >=1 request queued
        full_at = arr[min(i + Bmax - 1, n - 1)]                 # when a full batch would be queued
        t = max(t, min(t + max_wait_ms, full_at)) if np.sum(arr[i:i + Bmax] <= t) < Bmax else t
        j = i + max(1, int(np.sum(arr[i:i + Bmax] <= t)))
        Bs = min(b for b in service if b >= j - i)
        free = t + service[Bs]
        lat[i:j] = free - arr[i:j]
        i = j
    out["batched"] = list(lat)
    summ = {}
    for k, l in out.items():
        l = np.asarray(l)
        summ[k] = {"mean_ms": float(l.mean()), "p50_ms": float(np.percentile(l, 50)),
                   "p95_ms": float(np.percentile(l, 95)), "throughput_rps": float(n / (max(arr[-1], 1) / 1000))}
    return summ


def run(ad, recs, out_dir, n_requests=8, batch_sizes=(1, 2, 4), loads=(0.5, 0.9, 1.5), max_wait_ms=50.0):
    reqs = _requests(recs, n_requests)
    _ = timed_forward(ad, _encode_batch(ad, reqs[:1]))   # warm-up, excluded
    m = measure(ad, reqs, batch_sizes)
    service = {B: m[B]["service_ms_mean"] for B in batch_sizes}
    sims = {str(l): simulate(service, l, max_wait_ms=max_wait_ms) for l in loads}
    rep = {"device": ad.device, "model": getattr(ad, "model_id", None), "n_requests": n_requests,
           "request": "Before retry (base 4 + 2 extra frames)", "measured": m,
           "simulation": {"note": "Poisson arrivals simulated offline; service times measured above; "
                                  "load is relative to serial capacity", "max_wait_ms": max_wait_ms, "loads": sims}}
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "bench.json").write_text(json.dumps(rep, indent=1, default=str))
    lines = ["# Serving benchmark (measured service, simulated arrivals)", "",
             f"Device {ad.device}; {n_requests} real Before-retry requests; batched scores compared to serial.", "",
             "| B | service ms | per-request ms | vision ms | LM ms | max |Δscore| vs serial | argmax agree |",
             "|---|---|---|---|---|---|---|"]
    for B, x in m.items():
        lines.append(f"| {B} | {x['service_ms_mean']:.0f} | {x['per_request_ms']:.0f} | {x['vision_ms']:.0f} | "
                     f"{x['lm_ms']:.0f} | {x['max_abs_score_diff_vs_serial']:.3g} | {x['argmax_agreement_vs_serial']:.2f} |")
    lines += ["", f"Queue simulation (max wait {max_wait_ms:.0f} ms):", "",
              "| load | policy | mean ms | p50 ms | p95 ms | throughput rps |", "|---|---|---|---|---|---|"]
    for l, s in sims.items():
        for k, x in s.items():
            lines.append(f"| {l} | {k} | {x['mean_ms']:.0f} | {x['p50_ms']:.0f} | {x['p95_ms']:.0f} | "
                         f"{x['throughput_rps']:.2f} |")
    (out / "bench.md").write_text("\n".join(lines) + "\n")
    return rep
