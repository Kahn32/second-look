"""Local data contract + deterministic grouped splits.

The real BlackSwanSuite-MCQ schema is gated and has NOT been inspected in this
environment. `load_jsonl` reads a documented *local* schema. Any adapter from the
real release into this schema is UNVERIFIED until the card, files, released loader
and one authorized sample are inspected (see README, "Unresolved access").

Local schema (one JSON object per line):
  video_id      str   original video id (grouping key)
  question_id   str   unique per question
  task          str   must be "detective"
  pre_path      str   local video file containing ONLY the pre-event segment
  post_path     str   local video file containing ONLY the post-event segment
  question      str
  choices       [str, str, str]
  correct_index int   0..2

Only pre/post segment files are ever referenced, so main-event footage cannot be
decoded. Fields outside the schema (captions, audio, annotations, metadata) are
rejected rather than silently carried along.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict
from pathlib import Path

ALLOWED_FIELDS = {"video_id", "question_id", "task", "pre_path", "post_path",
                  "question", "choices", "correct_index"}
SPLITS = ("train", "dev", "calib", "eval")
SPLIT_FRACTIONS = (0.60, 0.15, 0.10, 0.15)


class SchemaError(ValueError):
    pass


@dataclass(frozen=True)
class Record:
    video_id: str
    question_id: str
    task: str
    pre_path: str
    post_path: str
    question: str
    choices: tuple
    correct_index: int

    def router_view(self) -> dict:
        """What may reach prompts/features: no label."""
        d = asdict(self)
        d.pop("correct_index")
        return d


def validate(obj: dict, base_dir: Path | None = None, check_files: bool = True) -> Record:
    extra = set(obj) - ALLOWED_FIELDS
    if extra:
        raise SchemaError(f"disallowed fields (possible leakage): {sorted(extra)}")
    missing = ALLOWED_FIELDS - set(obj)
    if missing:
        raise SchemaError(f"missing fields: {sorted(missing)}")
    if str(obj["task"]).lower() != "detective":
        raise SchemaError(f"wrong task {obj['task']!r}; only Detective is allowed")
    ch = obj["choices"]
    if not (isinstance(ch, list) and len(ch) == 3 and all(isinstance(c, str) and c.strip() for c in ch)):
        raise SchemaError("choices must be three non-empty strings")
    ci = obj["correct_index"]
    if isinstance(ci, bool) or not isinstance(ci, int) or not 0 <= ci <= 2:
        raise SchemaError(f"malformed correct_index {ci!r}")
    for k in ("video_id", "question_id", "question", "pre_path", "post_path"):
        if not isinstance(obj[k], str) or not obj[k].strip():
            raise SchemaError(f"empty {k}")
    pre, post = obj["pre_path"], obj["post_path"]
    if pre == post:
        raise SchemaError("pre and post segment must be distinct files")
    if check_files:
        for p in (pre, post):
            path = Path(p) if base_dir is None else (base_dir / p)
            if not path.is_file():
                raise SchemaError(f"missing segment file {path}")
    return Record(obj["video_id"], obj["question_id"], "detective", pre, post,
                  obj["question"], tuple(ch), ci)


def load_jsonl(path: str | Path, check_files: bool = True) -> list[Record]:
    path = Path(path)
    recs, seen = [], set()
    for ln, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = validate(json.loads(line), path.parent, check_files)
        except SchemaError as e:
            raise SchemaError(f"{path}:{ln}: {e}") from None
        if r.question_id in seen:
            raise SchemaError(f"{path}:{ln}: duplicate question_id {r.question_id}")
        seen.add(r.question_id)
        recs.append(r)
    return recs


def resolve(rec: Record, base_dir: Path) -> Record:
    from dataclasses import replace
    return replace(rec, pre_path=str(base_dir / rec.pre_path), post_path=str(base_dir / rec.post_path))


def stable_unit(key: str, salt: str = "secondlook-v2") -> float:
    h = hashlib.sha256(f"{salt}:{key}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def split_of_video(video_id: str) -> str:
    """Deterministic group assignment by original video id (60/15/10/15)."""
    u, acc = stable_unit(video_id), 0.0
    for name, f in zip(SPLITS, SPLIT_FRACTIONS):
        acc += f
        if u < acc:
            return name
    return SPLITS[-1]


def assign_splits(recs: list[Record]) -> dict[str, list[Record]]:
    out = {s: [] for s in SPLITS}
    for r in recs:
        out[split_of_video(r.video_id)].append(r)
    return out


def split_hash(recs: list[Record]) -> str:
    ids = sorted(f"{r.video_id}/{r.question_id}:{split_of_video(r.video_id)}" for r in recs)
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()[:16]


def pilot_selection(recs: list[Record], n_videos: int = 50) -> list[Record]:
    """<= n distinct TRAIN videos, one question each, deterministic."""
    by_vid: dict[str, list[Record]] = {}
    for r in recs:
        if split_of_video(r.video_id) == "train":
            by_vid.setdefault(r.video_id, []).append(r)
    vids = sorted(by_vid, key=lambda v: stable_unit(v, "pilot"))[:n_videos]
    return [min(by_vid[v], key=lambda r: r.question_id) for v in vids]
