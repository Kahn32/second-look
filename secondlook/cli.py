"""secondlook CLI. Heavy libraries are imported inside commands."""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path


def _versions():
    import importlib
    v = {"python": sys.version.split()[0], "platform": platform.platform()}
    for m in ("torch", "numpy", "transformers", "av", "PIL"):
        try:
            v[m] = importlib.import_module(m).__version__
        except Exception:
            v[m] = None
    return v


def cmd_smoke(a):
    from .fixtures import make_fixture, FIXTURE_BANNER
    from .experiment import run, CORE, VARIANTS
    f, t, o, c = make_fixture(n_videos=a.videos, seed=0)
    variants = tuple(VARIANTS) if a.all_variants else (tuple(a.variants) if getattr(a, "variants", None) else CORE)
    res = run(f, t, o, c, a.out, seeds=tuple(a.seeds), variants=variants, epochs=a.epochs, fixture=True,
              boot_reps=a.boot)
    (Path(a.out) / "versions.json").write_text(json.dumps(_versions(), indent=1))
    print(FIXTURE_BANNER)
    print((Path(a.out) / "results.md").read_text()[:3000])


def cmd_demo_data(a):
    """Generate tiny synthetic clips + a local-schema JSONL with fake ids (for pipeline tests)."""
    import numpy as np
    from .video import write_synthetic_clip
    out = Path(a.out); (out / "clips").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    lines = []
    for i in range(a.videos):
        vid = f"fakevid{i:04d}"
        pre, post = f"clips/{vid}_pre.mp4", f"clips/{vid}_post.mp4"
        write_synthetic_clip(out / pre, int(rng.integers(8, 40)), seed=2 * i)
        write_synthetic_clip(out / post, int(rng.integers(8, 40)), seed=2 * i + 1)
        lines.append(json.dumps({"video_id": vid, "question_id": f"fakeq{i:05d}", "task": "detective",
                                 "pre_path": pre, "post_path": post,
                                 "question": "What most likely happened during the hidden part of the video?",
                                 "choices": ["Something fell over", "A person walked in", "Nothing changed"],
                                 "correct_index": int(rng.integers(0, 3))}))
    (out / "data.jsonl").write_text("\n".join(lines) + "\n")
    print(f"wrote {a.videos} synthetic records to {out}/data.jsonl (FIXTURE, fake ids)")


def cmd_audit(a):
    """Read-only check of dataset access. Never accepts terms, never downloads videos."""
    from huggingface_hub import HfApi
    from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError
    api = HfApi()
    rep = {"dataset": a.repo, "hf_user": None}
    try:
        rep["hf_user"] = api.whoami().get("name")
    except Exception as e:
        rep["auth"] = f"no HF authentication ({type(e).__name__})"
    try:
        info = api.dataset_info(a.repo)
        rep["gated"] = getattr(info, "gated", None)
        rep["card_data"] = str(getattr(info, "card_data", ""))[:2000]
        rep["files"] = api.list_repo_files(a.repo, repo_type="dataset")[:200]
    except (GatedRepoError, RepositoryNotFoundError) as e:
        rep["access"] = f"unavailable: {type(e).__name__}. Accept the conditions yourself at " \
                        f"https://huggingface.co/datasets/{a.repo} and log in; this tool never accepts terms."
    except Exception as e:
        rep["access"] = f"error: {e!r}"
    rep["next_step"] = ("Inspect the card, released loader and ONE authorized sample, then write a converter "
                        "into the local JSONL schema (see secondlook/data.py). The mapping is UNVERIFIED until then.")
    print(json.dumps(rep, indent=1))


def _make_adapter(a):
    from .vlm import SmolVLMAdapter, QwenVLAdapter
    cls = QwenVLAdapter if "qwen" in a.model.lower() else SmolVLMAdapter
    return cls(a.model, a.revision, device=a.device, dtype=a.dtype)


def _adapter_cache(a):
    from .vlm import SmolVLMAdapter
    from .cache import Cache
    from .sampling import set_density
    set_density(a.density)
    ad = _make_adapter(a)
    if a.density != "standard":
        ad.preprocess = {**ad.preprocess, "density": a.density}
    tmpl = ad.template_string()
    cache = Cache(a.cache, ad.revision, tmpl, ad.preprocess)
    (Path(a.cache) / "prompt_template.txt").write_text(tmpl)
    (Path(a.cache) / "model.json").write_text(json.dumps(
        {"model": ad.model_id, "revision": ad.revision, "preprocess": ad.preprocess}, indent=1))
    return ad, cache


def cmd_selfcheck(a):
    from .vlm import SmolVLMAdapter
    print(json.dumps(_make_adapter(a).self_check(), indent=1))


def cmd_pilot(a):
    from .data import load_jsonl, resolve
    from .pilot import run_pilot
    recs = [resolve(r, Path(a.data).parent) for r in load_jsonl(a.data)]
    ad, cache = _adapter_cache(a)
    rep = run_pilot(ad, recs, cache, a.out, n_videos=a.n_videos, n_controls=a.controls)
    (Path(a.out) / "versions.json").write_text(json.dumps(_versions(), indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "manifest"}, indent=1))


def cmd_extract(a):
    from .data import load_jsonl, resolve, split_of_video
    from .pilot import run_question
    if not a.yes_full:
        sys.exit("Full extraction is not run by default. Re-run with --yes-full after the pilot passes.")
    allowed = {"train", "dev", "calib"} | ({"eval"} if a.locked else set())
    recs = [resolve(r, Path(a.data).parent) for r in load_jsonl(a.data) if split_of_video(r.video_id) in allowed]
    if a.one_per_video:  # same pick as pilot_selection (min question_id), so pilot calls are reused
        best = {}
        for r in recs:
            if r.video_id not in best or r.question_id < best[r.video_id].question_id:
                best[r.video_id] = r
        recs = sorted(best.values(), key=lambda r: ({"calib": 0, "dev": 1}.get(split_of_video(r.video_id), 2),
                                                    r.video_id))
    ad, cache = _adapter_cache(a)
    for i, r in enumerate(recs):
        run_question(ad, cache, r)
        print(f"[{i+1}/{len(recs)}] {r.question_id}")
    print(json.dumps(cache.write_manifest({"extracted_splits": sorted(allowed)}), indent=1))


def cmd_evaluate(a):
    """Train all routers from the frozen cache and evaluate (dev by default; --locked for final)."""
    from .data import load_jsonl, resolve
    from .pilot import load_tables
    from .experiment import run, CORE, VARIANTS
    from .vlm import REVISION, PREPROCESS
    from .cache import Cache
    recs = [resolve(r, Path(a.data).parent) for r in load_jsonl(a.data, check_files=False)]
    tfile = Path(a.template_file or Path(a.cache) / "prompt_template.txt")
    if not tfile.exists():
        sys.exit(f"{tfile} missing: run pilot/extract first (it records the exact prompt template)")
    mfile = Path(a.cache) / "model.json"
    rev, pre = REVISION, PREPROCESS
    if mfile.exists():
        m = json.loads(mfile.read_text()); rev, pre = m["revision"], m["preprocess"]
    cache = Cache(a.cache, rev, tfile.read_text(), pre)
    f, t, o, ci, _ = load_tables(cache, recs)
    variants = tuple(VARIANTS) if a.all_variants else (tuple(a.variants) if getattr(a, "variants", None) else CORE)
    run(f, t, o, ci, a.out, seeds=tuple(a.seeds), variants=variants, epochs=a.epochs, locked=a.locked,
        fixture=a.fixture, boot_reps=a.boot)
    (Path(a.out) / "versions.json").write_text(json.dumps(_versions(), indent=1))
    print((Path(a.out) / "results.md").read_text())


def cmd_bench(a):
    from .data import load_jsonl, resolve, pilot_selection
    from .bench import run
    from .sampling import set_density
    set_density(a.density)
    recs = pilot_selection([resolve(r, Path(a.data).parent) for r in load_jsonl(a.data)], a.n)
    rep = run(_make_adapter(a), recs, a.out, n_requests=a.n, batch_sizes=tuple(a.batch))
    print((Path(a.out) / "bench.md").read_text())


def cmd_figures(a):
    from .data import load_jsonl, resolve, split_of_video
    from .pilot import load_tables
    from .figures import make_all
    from .cache import Cache
    m = json.loads((Path(a.cache) / "model.json").read_text())
    cache = Cache(a.cache, m["revision"], (Path(a.cache) / "prompt_template.txt").read_text(), m["preprocess"])
    recs = [resolve(r, Path(a.data).parent) for r in load_jsonl(a.data, check_files=False)]
    _, _, o, labels, O = load_tables(cache, recs)
    Ts = {k: v["T"] for k, v in json.loads(Path(a.uncertainty).read_text())["answer"].items()}
    make_all(O, labels, o.vids, [split_of_video(v) for v in o.vids], Ts, a.bench, a.out)


def cmd_uncertainty(a):
    from .data import load_jsonl, resolve
    from .pilot import load_tables
    from .uncertainty import run, to_markdown
    from .vlm import REVISION, PREPROCESS
    from .cache import Cache
    recs = [resolve(r, Path(a.data).parent) for r in load_jsonl(a.data, check_files=False)]
    m = json.loads((Path(a.cache) / "model.json").read_text()) if (Path(a.cache) / "model.json").exists() else \
        {"revision": REVISION, "preprocess": PREPROCESS}
    cache = Cache(a.cache, m["revision"], (Path(a.cache) / "prompt_template.txt").read_text(), m["preprocess"])
    _, _, o, labels, O = load_tables(cache, recs)
    r = run(O, labels, o.vids, a.out, locked=a.locked, title=f"Uncertainty analysis ({a.cache})")
    print(to_markdown(r))


def main(argv=None):
    p = argparse.ArgumentParser("secondlook")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("smoke", help="offline end-to-end run on generated fixtures")
    s.add_argument("--out", default="runs/smoke_fixture"); s.add_argument("--videos", type=int, default=400)
    s.add_argument("--epochs", type=int, default=50); s.add_argument("--seeds", type=int, nargs="+", default=[17])
    s.add_argument("--boot", type=int, default=2000); s.add_argument("--all-variants", action="store_true")
    s.set_defaults(fn=cmd_smoke)
    s = sub.add_parser("demo-data"); s.add_argument("--out", default="data/demo"); s.add_argument("--videos", type=int, default=12)
    s.set_defaults(fn=cmd_demo_data)
    s = sub.add_parser("uncertainty"); s.add_argument("--data", required=True); s.add_argument("--cache", required=True)
    s.add_argument("--out", required=True); s.add_argument("--locked", action="store_true"); s.set_defaults(fn=cmd_uncertainty)
    s = sub.add_parser("figures"); s.add_argument("--data", required=True); s.add_argument("--cache", required=True)
    s.add_argument("--uncertainty", required=True); s.add_argument("--bench", required=True)
    s.add_argument("--out", default="assets"); s.set_defaults(fn=cmd_figures)
    s = sub.add_parser("audit"); s.add_argument("--repo", default="UBC-ViL/BlackSwanSuite-MCQ"); s.set_defaults(fn=cmd_audit)
    for name, fn in (("selfcheck", cmd_selfcheck), ("pilot", cmd_pilot), ("extract", cmd_extract), ("bench", cmd_bench)):
        s = sub.add_parser(name); s.add_argument("--device", default=None); s.set_defaults(fn=fn)
        s.add_argument("--model", default="HuggingFaceTB/SmolVLM-500M-Instruct")
        s.add_argument("--revision", default="753c1752602b5e739af7a7fa6947a635051897a3")
        s.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
        s.add_argument("--density", default="standard", choices=["standard", "dense"])
        if name != "selfcheck":
            s.add_argument("--data", required=True); s.add_argument("--cache", default="cache/smolvlm")
        if name == "bench":
            s.add_argument("--out", default="runs/bench"); s.add_argument("--n", type=int, default=8)
            s.add_argument("--batch", type=int, nargs="+", default=[1, 2, 4])
        if name == "pilot":
            s.add_argument("--out", default="runs/pilot"); s.add_argument("--n-videos", type=int, default=50)
            s.add_argument("--controls", type=int, default=10)
        if name == "extract":
            s.add_argument("--yes-full", action="store_true"); s.add_argument("--one-per-video", action="store_true"); s.add_argument("--locked", action="store_true")
    s = sub.add_parser("evaluate", help="train routers from cache + evaluate")
    s.add_argument("--data", required=True); s.add_argument("--cache", default="cache/smolvlm")
    s.add_argument("--out", default="runs/eval_dev"); s.add_argument("--locked", action="store_true")
    s.add_argument("--fixture", action="store_true", help="label outputs as fixture (synthetic data)")
    s.add_argument("--template-file", default=None)
    s.add_argument("--epochs", type=int, default=50); s.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    s.add_argument("--boot", type=int, default=2000); s.add_argument("--all-variants", action="store_true")
    s.add_argument("--variants", nargs="+", default=None)
    s.set_defaults(fn=cmd_evaluate)
    a = p.parse_args(argv); a.fn(a)


if __name__ == "__main__":
    main()
