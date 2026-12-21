"""Minimal local video decoding (PyAV, imported lazily).

Only the pre and post segment files are ever opened. There is no API that takes
the full or middle video, so hidden footage cannot be decoded as evidence.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .sampling import FramePlan, frame_plan


def probe_pts(path: str | Path) -> list[float]:
    import av
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        pts = sorted(float(f.pts * s.time_base) for f in c.decode(s) if f.pts is not None)
    if not pts:
        raise ValueError(f"no frames in {path}")
    return pts


def decode_indices(path: str | Path, indices) -> list[np.ndarray]:
    """Decode frames at the given (sorted-by-PTS) indices; returns RGB uint8 arrays."""
    import av
    want = sorted(set(indices))
    got: dict[int, np.ndarray] = {}
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        frames = sorted((f for f in c.decode(s) if f.pts is not None), key=lambda f: f.pts)
        for i in want:
            got[i] = frames[i].to_ndarray(format="rgb24")
    return [got[i] for i in indices]


def load_plan_frames(pre_path, post_path, action, pts_cache=None):
    t = time.perf_counter()
    pre_pts = pts_cache[0] if pts_cache else probe_pts(pre_path)
    post_pts = pts_cache[1] if pts_cache else probe_pts(post_path)
    plan: FramePlan = frame_plan(pre_pts, post_pts, action)
    pre = decode_indices(pre_path, plan.pre.indices)
    post = decode_indices(post_path, plan.post.indices)
    return plan, pre, post, (pre_pts, post_pts), (time.perf_counter() - t) * 1000


def write_synthetic_clip(path: str | Path, n_frames: int, fps: int = 10, size=64, seed=0, color=None):
    """Tiny test clip whose frame k encodes k in pixel (0,0) red channel (k*4)."""
    import av
    rng = np.random.default_rng(seed)
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=fps)
        cc = s.codec_context; cc.width = cc.height = size; cc.pix_fmt = "yuv420p"
        base = rng.integers(0, 255, 3) if color is None else np.array(color)
        for k in range(n_frames):
            img = np.zeros((size, size, 3), np.uint8); img[:] = base
            img[: size // 2, : size // 2, 0] = min(255, k * 4)
            for p in s.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
