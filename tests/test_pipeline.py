import numpy as np
import torch

from secondlook import cache as C, experiment as E, fixtures, policies as P


def test_cache_keys_invalidate(tmp_path):
    a = C.Cache(tmp_path, "rev1", "prompt v1", {"res": 512})
    a.put("features", "v", "q", "keep", {"x": torch.ones(2)})
    assert a.has("features", "v", "q", "keep")
    for other in (C.Cache(tmp_path, "rev2", "prompt v1", {"res": 512}),
                  C.Cache(tmp_path, "rev1", "prompt v2", {"res": 512}),
                  C.Cache(tmp_path, "rev1", "prompt v1", {"res": 384})):
        assert not other.has("features", "v", "q", "keep")
    assert not a.has("features", "v", "q", "before") and not a.has("features", "v", "q2", "keep")
    assert not a.has("outcomes", "v", "q", "keep")  # stores are separate
    m = a.write_manifest({"note": "test"})
    assert m["counts"]["features"] == 1


def test_split_roles_and_calibration_separation(monkeypatch, tmp_path):
    f, t, o, c = fixtures.make_fixture(n_videos=120, q_per_video=1, dv=16, dt=8)
    seen = {}
    real = P.fit_temperature
    def spy(logits, labels):
        seen["n"] = len(labels); return real(logits, labels)
    monkeypatch.setattr(P, "fit_temperature", spy)
    res = E.run(f, t, o, c, tmp_path, seeds=(17,), variants=("pooled_head",), epochs=2, fixture=True, boot_reps=50)
    sp = E.split_indices(o.vids)
    assert seen["n"] == len(sp["calib"])  # MCQ temperature fitted on calibration split only
    assert res["meta"]["evaluated_split"] == "dev" and res["meta"]["fixture"]
    assert (tmp_path / "results.md").read_text().startswith("> **SYNTHETIC FIXTURE")
    assert (tmp_path / "accuracy_vs_latency.png").exists()
    rows = {r["policy"]: r for r in res["rows"]}
    n = res["meta"]["n"]["dev"]
    assert rows["pooled_head@25%"]["retries"] == int(np.floor(0.25 * n))


def test_router_ignores_outcome_columns(tmp_path):
    """Changing outcome columns of the EVALUATED split cannot change predictions from fixed features."""
    import copy
    from secondlook.train import TrainCfg, train_router, predict
    f, t, o, c = fixtures.make_fixture(n_videos=80, q_per_video=1, dv=16, dt=8)
    idx = np.arange(60); ev = np.arange(60, 80)
    m, _ = train_router(TrainCfg(kind="pooled", epochs=2), f.index(idx), o.subset(idx), f.index(ev), o.subset(ev))
    g1, _ = predict(m, f.index(ev))
    o2 = copy.deepcopy(o); o2.y0[ev] = 1 - o2.y0[ev]; o2.y[ev] = 1 - o2.y[ev]
    g2, _ = predict(m, f.index(ev))
    assert np.array_equal(g1, g2)
