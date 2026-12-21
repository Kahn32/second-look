import numpy as np
from secondlook import uncertainty as U


def test_auroc_basic():
    assert U.auroc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0
    assert U.auroc([0.5, 0.5], [1, 0]) == 0.5
    assert np.isnan(U.auroc([0.1, 0.2], [0, 0]))


def test_calibration_metrics():
    y = np.array([0, 1, 2, 0])
    perfect = np.eye(3)[y]
    assert U.ece(perfect, y) == 0 and U.brier(perfect, y) == 0 and U.nll(perfect, y) < 1e-9
    unif = np.full((4, 3), 1 / 3)
    assert abs(U.nll(unif, y) - np.log(3)) < 1e-9


def test_analyze_runs_on_train_only():
    rng = np.random.default_rng(0)
    O, labels, vids = [], [], []
    for i in range(60):
        y = int(rng.integers(3)); labels.append(y); vids.append(f"v{i}")
        o = {}
        for a in U.ACTS:
            s = rng.normal(size=3); s[y] += 1.0
            o[a] = {"scores": s, "pred": int(s.argmax()), "correct": int(s.argmax() == y)}
        O.append(o)
    r = U.analyze(O, labels, vids, ["train"] * 60, reps=50)
    assert r["report_split"] == "train" and "cross-fitted" in r["temperature_mode"]
    assert set(r["retry_value"]) == {"before", "after", "uniform"}


def test_bench_simulation_sane():
    from secondlook.bench import simulate
    svc = {1: 100.0, 2: 120.0, 4: 160.0}
    lo = simulate(svc, 0.3, n=2000)
    hi = simulate(svc, 1.5, n=2000)
    # under overload serial queue explodes, batching stays bounded
    assert hi["serial"]["p95_ms"] > 10 * hi["batched"]["p95_ms"]
    assert lo["serial"]["mean_ms"] >= 100 and lo["batched"]["mean_ms"] >= 100
