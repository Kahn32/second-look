"""Frame plans: which visible frames each action sees.

Fractions are of each *visible* segment. Base (keep) = 25%/75% on each side.
Before adds 12.5%/87.5% of pre; After adds them on post; Uniform adds 50% on each.
Every second pass has six frames and contains the four base frames unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass

BASE = (0.25, 0.75)
EXTRA = {"before": {"pre": (0.125, 0.875), "post": ()},
         "after": {"pre": (), "post": (0.125, 0.875)},
         "uniform": {"pre": (0.5,), "post": (0.5,)},
         "keep": {"pre": (), "post": ()}}
TARGET_FRACS = (0.125, 0.875)   # extras stored as distillation targets (present in every density)
DENSITIES = {
    "standard": EXTRA,
    # bigger second look: 6 extra frames on the chosen side (8 per side, 10 total); uniform 3+3
    "dense": {"before": {"pre": (0.0625, 0.125, 0.375, 0.5, 0.625, 0.875), "post": ()},
              "after": {"pre": (), "post": (0.0625, 0.125, 0.375, 0.5, 0.625, 0.875)},
              "uniform": {"pre": (0.125, 0.5, 0.875), "post": (0.125, 0.5, 0.875)},
              "keep": {"pre": (), "post": ()}},
}
_density = "standard"


def set_density(name: str):
    global _density, EXTRA
    if name not in DENSITIES:
        raise ValueError(name)
    _density = name; EXTRA = DENSITIES[name]


def density() -> str:
    return _density


GAP_MARKER = "[GAP: the main event is hidden]"


@dataclass(frozen=True)
class SidePlan:
    fractions: tuple      # sorted
    indices: tuple        # frame indices into the segment's decoded frame list
    times: tuple          # presentation timestamps (seconds, segment-relative)
    base_mask: tuple      # True where the frame is one of the two base frames
    duplicates: int       # number of index collisions (short clips)


@dataclass(frozen=True)
class FramePlan:
    action: str
    pre: SidePlan
    post: SidePlan

    @property
    def n_frames(self) -> int:
        return len(self.pre.indices) + len(self.post.indices)


def fractions_for(action: str, side: str) -> tuple:
    return tuple(sorted(BASE + EXTRA[action][side]))


def nearest_index(pts: list[float], frac: float) -> int:
    """Map a fraction of the segment's time span to the nearest decoded frame by PTS."""
    if not pts:
        raise ValueError("segment has no decodable frames")
    t0, t1 = pts[0], pts[-1]
    target = t0 + frac * (t1 - t0)
    return min(range(len(pts)), key=lambda i: (abs(pts[i] - target), i))


def side_plan(pts: list[float], action: str, side: str) -> SidePlan:
    if any(b < a for a, b in zip(pts, pts[1:])):
        raise ValueError("PTS must be sorted")
    fr = fractions_for(action, side)
    idx = [nearest_index(pts, f) for f in fr]
    base_idx = {nearest_index(pts, f) for f in BASE}
    base_mask = tuple(f in BASE for f in fr)
    dup = len(idx) - len(set(idx))
    # indices are monotone in fraction because nearest_index is monotone
    assert idx == sorted(idx)
    assert all(i in base_idx for i, m in zip(idx, base_mask) if m)
    return SidePlan(fr, tuple(idx), tuple(pts[i] - pts[0] for i in idx), base_mask, dup)


def frame_plan(pre_pts: list[float], post_pts: list[float], action: str) -> FramePlan:
    if action not in EXTRA:
        raise ValueError(action)
    p = FramePlan(action, side_plan(pre_pts, action, "pre"), side_plan(post_pts, action, "post"))
    assert p.n_frames == 4 + len(EXTRA[action]["pre"]) + len(EXTRA[action]["post"])
    return p


def extra_positions(plan: FramePlan, side: str) -> list[int]:
    sp = plan.pre if side == "pre" else plan.post
    return [k for k, m in enumerate(sp.base_mask) if not m]


def target_positions(plan: FramePlan, side: str) -> list[int]:
    """Positions of the 0.125/0.875 extras (the router's distillation targets) on `side`."""
    sp = plan.pre if side == "pre" else plan.post
    return [k for k, (f, m) in enumerate(zip(sp.fractions, sp.base_mask)) if not m and f in TARGET_FRACS]


def norm_time(t: float, seg_dur: float) -> float:
    return 0.0 if seg_dur <= 0 else t / seg_dur
