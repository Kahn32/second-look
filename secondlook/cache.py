"""Resumable keyed cache. Feature tensors, private teacher targets and outcomes live in
separate subdirectories. Keys include checkpoint revision, prompt hash, preprocessing
config, video/question id and action, so changing any of them invalidates entries.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch

STORES = ("features", "targets", "outcomes")


def config_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


class Cache:
    def __init__(self, root, revision: str, prompt_template: str, preprocess: dict):
        self.root = Path(root)
        self.ctx = {"revision": revision, "prompt_hash": config_hash(prompt_template),
                    "preprocess_hash": config_hash(preprocess)}
        for s in STORES:
            (self.root / s).mkdir(parents=True, exist_ok=True)

    def key(self, video_id, question_id, action) -> str:
        return config_hash({**self.ctx, "video": video_id, "question": question_id, "action": action})

    def path(self, store, video_id, question_id, action) -> Path:
        assert store in STORES
        return self.root / store / f"{self.key(video_id, question_id, action)}.pt"

    def has(self, store, *k) -> bool:
        return self.path(store, *k).exists()

    def put(self, store, video_id, question_id, action, obj):
        p = self.path(store, video_id, question_id, action)
        tmp = p.with_suffix(".tmp")
        torch.save(obj, tmp); tmp.replace(p)

    def get(self, store, *k):
        return torch.load(self.path(store, *k), weights_only=False)

    def write_manifest(self, extra: dict):
        m = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), **self.ctx, **extra,
             "counts": {s: len(list((self.root / s).glob("*.pt"))) for s in STORES}}
        (self.root / "manifest.json").write_text(json.dumps(m, indent=1))
        return m
