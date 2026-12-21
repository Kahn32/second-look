"""Frozen SmolVLM-500M-Instruct multi-image adapter (transformers imported lazily).

Verified against revision 753c1752602b5e739af7a7fa6947a635051897a3 (see self_check):
  * Idefics3Processor with do_image_splitting=False -> 64 visual tokens per image
  * frames are pre-resized to 512x512 RGB (bilinear) so the processor does no further
    resampling or padding; pixel_attention_mask is all ones
  * vision_model last_hidden_state is [n_images, 1024, 768] = 32x32 SigLIP patches, row-major;
    adaptive-avg-pooled to 2x2 (pre-language-fusion features)
  * candidates " A"/" B"/" C" are single tokens following "Assistant:", so choice scores are the
    final pre-answer logits at those ids
  * prompt_state = last-layer hidden state at the final prompt token (no candidate appended)
"""
from __future__ import annotations

import time

import numpy as np

from .sampling import GAP_MARKER

MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"
REVISION = "753c1752602b5e739af7a7fa6947a635051897a3"
SIDE = 512
LETTERS = ("A", "B", "C")
PREPROCESS = {"resize": f"{SIDE}x{SIDE} bilinear (aspect not preserved)", "do_image_splitting": False,
              "grid": "vision_model last_hidden_state 32x32 -> adaptive_avg_pool 2x2"}


def pick_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync(device):
    import torch
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def prompt_text(question, choices):
    opts = "\n".join(f"{l}. {c}" for l, c in zip(LETTERS, choices))
    return f"Question: {question}\n{opts}\nAnswer with the letter of the correct option."


class SmolVLMAdapter:
    cand_prefix = " "   # SmolVLM's template ends with "Assistant:", so the answer token is " A"
    def __init__(self, model_id=MODEL_ID, revision=REVISION, device=None, dtype="float32"):
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText
        self.torch = torch
        self.device = device or pick_device()
        self.revision = revision
        self.proc = AutoProcessor.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, revision=revision, dtype=getattr(torch, dtype)).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        tok = self.proc.tokenizer
        self.cand_ids = [tok(self.cand_prefix + l, add_special_tokens=False).input_ids for l in LETTERS]
        if not all(len(c) == 1 for c in self.cand_ids):
            raise RuntimeError(f"candidates not single tokens: {self.cand_ids}; implement summed log-probs")
        self.cand_ids = [c[0] for c in self.cand_ids]
        self.image_token_id = self.model.config.image_token_id
        cfg = self.model.config
        self.side = cfg.vision_config.image_size            # 512 (500M), 384 (2.2B)
        self.g = self.side // cfg.vision_config.patch_size  # 32 / 27 patch grid
        self.tok_per_img = (self.g // cfg.scale_factor) ** 2  # 64 / 81
        self.model_id = model_id
        self.preprocess = PREPROCESS if self.side == SIDE and dtype == "float32" else {
            "resize": f"{self.side}x{self.side} bilinear (aspect not preserved)", "do_image_splitting": False,
            "grid": f"vision_model last_hidden_state {self.g}x{self.g} -> adaptive_avg_pool 2x2",
            "model": model_id, "dtype": dtype}
        self.template = None

    # ---------------- prompt ----------------
    def messages(self, n_pre, n_post, question, choices, text_only=False):
        c = []
        if not text_only:
            c += [{"type": "text", "text": "Frames before the hidden event:"}] + [{"type": "image"}] * n_pre
            c += [{"type": "text", "text": GAP_MARKER + " Frames after the hidden event:"}] + [{"type": "image"}] * n_post
        c += [{"type": "text", "text": prompt_text(question, choices)}]
        return [{"role": "user", "content": c}]

    def template_string(self):
        """Canonical template text (for the cache prompt hash)."""
        return self.proc.apply_chat_template(self.messages(2, 2, "{q}", ["{a}", "{b}", "{c}"]),
                                             add_generation_prompt=True)

    # ---------------- call ----------------
    def score(self, pre_frames, post_frames, question, choices, text_only=False, keep_grid=True):
        torch = self.torch
        from PIL import Image
        t0 = time.perf_counter()
        imgs = [Image.fromarray(f).convert("RGB").resize((self.side, self.side), Image.BILINEAR)
                for f in list(pre_frames) + list(post_frames)]
        prompt = self.proc.apply_chat_template(
            self.messages(len(pre_frames), len(post_frames), question, choices, text_only),
            add_generation_prompt=True)
        kw = {"images": [imgs], "do_image_splitting": False} if not text_only else {}
        enc = self.proc(text=prompt, return_tensors="pt", **kw).to(self.device)
        n_img_tok = int((enc["input_ids"] == self.image_token_id).sum())
        if not text_only and n_img_tok != self.tok_per_img * len(imgs):
            raise RuntimeError(f"unexpected visual token count {n_img_tok} for {len(imgs)} images")
        t1 = time.perf_counter()
        cap = {}
        hook = self.model.model.vision_model.register_forward_hook(
            lambda m, i, o: cap.__setitem__("v", o.last_hidden_state))
        try:
            sync(self.device)
            tb = time.perf_counter()
            with torch.inference_mode():
                out = self.model(**enc, output_hidden_states=True)
            sync(self.device)
            tb = time.perf_counter() - tb
        finally:
            hook.remove()
        logits = out.logits[0, -1].float()
        scores = logits[self.cand_ids].cpu()
        res = {"scores": scores, "pred": int(scores.argmax()), "token_ids": self.cand_ids,
               "n_input_tokens": int(enc["input_ids"].shape[1]), "n_visual_tokens": n_img_tok,
               "resolution": self.side, "prompt_state": out.hidden_states[-1][0, -1].float().cpu(),
               "ms": {"preprocess": (t1 - t0) * 1000, "backbone": tb * 1000}}
        if not text_only:
            v = cap["v"]
            if v.shape[0] != len(imgs) or v.shape[1] != self.g * self.g:
                raise RuntimeError(f"vision output {tuple(v.shape)} does not match {len(imgs)} {self.g}x{self.g} grids")
            g = v.float().reshape(len(imgs), self.g, self.g, -1).permute(0, 3, 1, 2)
            grid = torch.nn.functional.adaptive_avg_pool2d(g, 2).permute(0, 2, 3, 1).reshape(len(imgs), 4, -1)
            res["grid"] = grid.cpu() if keep_grid else None      # [n_img, 4 cells (TL,TR,BL,BR), 768]
            res["frames"] = v.float().mean(1).cpu()              # pooled per-frame
        return res

    # ---------------- verification ----------------
    def self_check(self):
        """Fail clearly if any assumption above does not hold for this checkpoint."""
        torch = self.torch
        rep = {"candidate_token_ids": self.cand_ids, "revision": self.revision, "device": self.device}
        tok = self.proc.tokenizer
        p = self.proc.apply_chat_template(self.messages(2, 2, "q", ["a", "b", "c"]), add_generation_prompt=True)
        base = tok(p, add_special_tokens=False).input_ids
        for l, cid in zip(LETTERS, self.cand_ids):
            full = tok(p + self.cand_prefix + l, add_special_tokens=False).input_ids
            assert full[:len(base)] == base and full[len(base):] == [cid], "prompt/candidate boundary mismatch"
        rep["prompt_ends_with"] = tok.convert_ids_to_tokens(base[-3:])
        # spatial ordering: brighten only the top-left quadrant of frame 0
        rng = np.random.default_rng(0)
        a = [rng.integers(60, 120, (self.side, self.side, 3), dtype=np.uint8) for _ in range(4)]
        b = [x.copy() for x in a]; b[0][: self.side // 2, : self.side // 2] = 255
        ra = self.score(a[:2], a[2:], "q", ["a", "b", "c"]); rb = self.score(b[:2], b[2:], "q", ["a", "b", "c"])
        diff = (ra["grid"] - rb["grid"]).norm(dim=-1)  # [4 frames, 4 cells]
        rep["grid_change_frame0_cells"] = diff[0].tolist()
        rep["grid_change_other_frames"] = float(diff[1:].max())
        assert int(diff[0].argmax()) == 0, "2x2 cell order not verified (expected top-left)"
        assert diff[1:].max() < 1e-4, "frame groups leak into each other"
        rep["n_visual_tokens_4frames"] = ra["n_visual_tokens"]
        return rep


class QwenVLAdapter(SmolVLMAdapter):
    """Qwen2.5-VL with the same prompt, candidates and grid contract.

    Each frame is pre-resized to SIDE x SIDE (a multiple of 28) and min/max_pixels are pinned so the
    processor does not resize again: 336 -> 24x24 patches -> 12x12 merged tokens = 144 tokens per frame.
    The vision tower's merged output [sum tokens, D] is reshaped to [n, 12, 12, D] and pooled 2x2;
    self_check verifies the cell order (window attention is un-permuted inside the tower).
    """
    cand_prefix = ""   # template ends with "assistant\n", so the answer token is "A"

    def __init__(self, model_id="Qwen/Qwen2.5-VL-3B-Instruct", revision=None, device=None, dtype="float32",
                 side=336):
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText
        self.torch = torch
        self.device = device or pick_device()
        self.revision = revision
        self.side = side
        self.proc = AutoProcessor.from_pretrained(model_id, revision=revision,
                                                  min_pixels=side * side, max_pixels=side * side)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, revision=revision, dtype=getattr(torch, dtype)).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        tok = self.proc.tokenizer
        ids = [tok(self.cand_prefix + l, add_special_tokens=False).input_ids for l in LETTERS]
        if not all(len(c) == 1 for c in ids):
            raise RuntimeError(f"candidates not single tokens: {ids}")
        self.cand_ids = [c[0] for c in ids]
        self.image_token_id = self.model.config.image_token_id
        vc = self.model.config.vision_config
        self.g = side // (vc.patch_size * vc.spatial_merge_size)   # merged grid side (12)
        self.tok_per_img = self.g * self.g
        self.model_id = model_id
        self.preprocess = {"resize": f"{side}x{side} bilinear (aspect not preserved)",
                           "grid": f"visual merged tokens {self.g}x{self.g} -> adaptive_avg_pool 2x2",
                           "model": model_id, "dtype": dtype}
        self.template = None

    def _vision_module(self):
        m = self.model
        return m.model.visual if hasattr(m, "model") and hasattr(m.model, "visual") else m.visual

    def score(self, pre_frames, post_frames, question, choices, text_only=False, keep_grid=True):
        torch = self.torch
        from PIL import Image
        t0 = time.perf_counter()
        imgs = [Image.fromarray(f).convert("RGB").resize((self.side, self.side), Image.BILINEAR)
                for f in list(pre_frames) + list(post_frames)]
        prompt = self.proc.apply_chat_template(
            self.messages(len(pre_frames), len(post_frames), question, choices, text_only),
            add_generation_prompt=True)
        kw = {"images": imgs} if not text_only else {}
        enc = self.proc(text=[prompt], return_tensors="pt", **kw).to(self.device)
        n_img_tok = int((enc["input_ids"] == self.image_token_id).sum())
        if not text_only and n_img_tok != self.tok_per_img * len(imgs):
            raise RuntimeError(f"unexpected visual token count {n_img_tok} for {len(imgs)} images")
        t1 = time.perf_counter()
        cap = {}

        def grab(m, i, o):
            for x in (o if isinstance(o, (tuple, list)) else [getattr(o, "pooler_output", None),
                                                              getattr(o, "last_hidden_state", None), o]):
                if torch.is_tensor(x) and x.dim() == 2 and x.shape[0] == n_img_tok:
                    cap["v"] = x; return
        hook = self._vision_module().register_forward_hook(grab)
        try:
            sync(self.device)
            tb = time.perf_counter()
            with torch.inference_mode():
                out = self.model(**enc, output_hidden_states=True)
            sync(self.device)
            tb = time.perf_counter() - tb
        finally:
            hook.remove()
        scores = out.logits[0, -1].float()[self.cand_ids].cpu()
        res = {"scores": scores, "pred": int(scores.argmax()), "token_ids": self.cand_ids,
               "n_input_tokens": int(enc["input_ids"].shape[1]), "n_visual_tokens": n_img_tok,
               "resolution": self.side, "prompt_state": out.hidden_states[-1][0, -1].float().cpu(),
               "ms": {"preprocess": (t1 - t0) * 1000, "backbone": tb * 1000}}
        if not text_only:
            if "v" not in cap:
                raise RuntimeError("could not capture merged vision tokens")
            v = cap["v"].float().reshape(len(imgs), self.g * self.g, -1)
            g = v.reshape(len(imgs), self.g, self.g, -1).permute(0, 3, 1, 2)
            grid = torch.nn.functional.adaptive_avg_pool2d(g, 2).permute(0, 2, 3, 1).reshape(len(imgs), 4, -1)
            res["grid"] = grid.cpu() if keep_grid else None
            res["frames"] = v.mean(1).cpu()
        return res
