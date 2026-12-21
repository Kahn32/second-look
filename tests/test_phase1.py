import json
import math

import numpy as np
import pytest
import torch

from secondlook import data, sampling, transitions as T, policies as P


def _rec(**kw):
    d = dict(video_id="v1", question_id="q1", task="Detective", pre_path="a.mp4",
             post_path="b.mp4", question="What happened?", choices=["x", "y", "z"], correct_index=1)
    d.update(kw); return d


# ---------- data contract ----------
def test_validate_ok_and_rejections(tmp_path):
    (tmp_path / "a.mp4").write_bytes(b"0"); (tmp_path / "b.mp4").write_bytes(b"0")
    r = data.validate(_rec(), tmp_path)
    assert r.correct_index == 1 and "correct_index" not in r.router_view()
    bad = [_rec(task="reporter"), _rec(correct_index=3), _rec(correct_index=True),
           _rec(choices=["a", "b"]), _rec(pre_path="missing.mp4"), _rec(post_path="a.mp4"),
           _rec(caption="leak"), _rec(audio_path="x")]
    for b in bad:
        with pytest.raises(data.SchemaError):
            data.validate(b, tmp_path)


def test_duplicates_rejected(tmp_path):
    (tmp_path / "a.mp4").write_bytes(b"0"); (tmp_path / "b.mp4").write_bytes(b"0")
    f = tmp_path / "d.jsonl"
    f.write_text(json.dumps(_rec()) + "\n" + json.dumps(_rec()) + "\n")
    with pytest.raises(data.SchemaError, match="duplicate"):
        data.load_jsonl(f)


def test_disjoint_deterministic_splits():
    recs = [data.Record(f"vid{i//3}", f"q{i}", "detective", "a", "b", "?", ("a", "b", "c"), 0)
            for i in range(3000)]
    s1 = data.assign_splits(recs); s2 = data.assign_splits(recs)
    assert {k: [r.question_id for r in v] for k, v in s1.items()} == \
           {k: [r.question_id for r in v] for k, v in s2.items()}
    vsets = {k: {r.video_id for r in v} for k, v in s1.items()}
    for a in vsets:
        for b in vsets:
            if a < b:
                assert not vsets[a] & vsets[b]
    frac = len(vsets["train"]) / 1000
    assert 0.55 < frac < 0.65
    pil = data.pilot_selection(recs, 50)
    assert len(pil) == 50 and len({r.video_id for r in pil}) == 50
    assert all(data.split_of_video(r.video_id) == "train" for r in pil)


# ---------- sampling ----------
@pytest.mark.parametrize("n_pre,n_post", [(100, 100), (5, 40), (2, 3), (1, 1)])
def test_frame_plans_nested(n_pre, n_post):
    pre = [i / 30 for i in range(n_pre)]; post = [i / 25 for i in range(n_post)]
    keep = sampling.frame_plan(pre, post, "keep")
    assert keep.n_frames == 4
    for a in ("before", "after", "uniform"):
        p = sampling.frame_plan(pre, post, a)
        assert p.n_frames == 6
        for side, kside in ((p.pre, keep.pre), (p.post, keep.post)):
            assert list(side.indices) == sorted(side.indices)
            base = [i for i, m in zip(side.indices, side.base_mask) if m]
            assert base == list(kside.indices)  # base frames preserved
            assert all(0 <= i < len(pre if side is p.pre else post) for i in side.indices)
    b = sampling.frame_plan(pre, post, "before")
    assert len(b.pre.indices) == 4 and len(b.post.indices) == 2
    u = sampling.frame_plan(pre, post, "uniform")
    assert len(u.pre.indices) == 3 and len(u.post.indices) == 3
    if n_pre >= 100:
        assert b.pre.duplicates == 0 and b.pre.indices == (12, 25, 74, 87)


def test_short_clip_duplicates_reported():
    p = sampling.frame_plan([0.0, 0.1], [0.0, 0.1, 0.2], "before")
    assert p.pre.duplicates > 0


def test_unsorted_pts_rejected():
    with pytest.raises(ValueError):
        sampling.side_plan([0.0, 0.2, 0.1], "keep", "pre")


# ---------- transitions ----------
def test_hand_gain():
    g = T.gain(torch.tensor([0.6]), torch.tensor([[0.6, 0.3]]), torch.tensor([[0.1, 0.3]]))
    assert torch.allclose(g, torch.tensor([[0.18, -0.06]]), atol=1e-6)


def test_joint_masses_normalized_marginal():
    torch.manual_seed(0)
    p = torch.rand(7); r = torch.rand(7, 2); d = torch.rand(7, 2)
    m = T.joint_masses(p, r, d)
    assert torch.allclose(m.sum(-1), torch.ones(7, 2))
    assert torch.allclose(m[..., 2] + m[..., 3], p[:, None].expand(7, 2))  # P(Y0=1)
    # P(Ya=1) - P(Y0=1) == gain
    assert torch.allclose(m[..., 1] + m[..., 3] - p[:, None], T.gain(p, r, d), atol=1e-6)
    assert (m >= 0).all()


def test_transition_loss_masks():
    b = torch.zeros(2); t = torch.zeros(2, 2, 2, requires_grad=True)
    y0 = torch.tensor([0., 1.]); ya = torch.tensor([[1., 0.], [1., 0.]])
    loss, _, _ = T.transition_loss(b, t, y0, ya); loss.backward()
    g = t.grad
    assert (g[0, :, 1] == 0).all() and (g[0, :, 0] != 0).all()  # wrong initially -> correction only
    assert (g[1, :, 0] == 0).all() and (g[1, :, 1] != 0).all()  # right initially -> damage only


# ---------- policies / evaluation ----------
def test_latency_accounting():
    o = P.Outcomes([f"q{i}" for i in range(4)], list("aabb"), np.ones(4), np.ones((4, 3)),
                   np.full(4, 40.0), np.full((4, 3), 70.0))
    acts = np.array([1, 0, 2, 0])
    assert P.latency(o, acts).mean() == pytest.approx(75.0)


def test_quota_exact_and_ties():
    qids = [f"q{i}" for i in range(10)]
    score = np.zeros(10)
    s1 = P.quota_select(score, 0.25, qids); s2 = P.quota_select(score, 0.25, qids)
    assert s1.sum() == 2 and (s1 == s2).all()
    act, neg = P.quota_policy(score, np.full(10, 1), 0.25, qids)
    assert neg.sum() == 2  # zero-gain forced retries are labeled
    sc = np.arange(10.0)
    assert set(np.nonzero(P.quota_select(sc, 0.5, qids))[0]) == {5, 6, 7, 8, 9}


def test_cost_aware_worked_example():
    g = np.array([[0.18, -0.06]])
    assert P.cost_aware(g, np.array([50.0, 50.0]), 0.002)[0] == P.BEFORE
    assert P.cost_aware(g, np.array([50.0, 50.0]), 0.01)[0] == P.KEEP


def test_paired_bootstrap():
    rng = np.random.default_rng(1)
    vids = np.repeat(np.arange(50), 2)
    a = rng.integers(0, 2, 100); b = a.copy()
    r0 = P.paired_bootstrap(a, b, vids, 500, 0)
    assert r0["diff"] == 0 and r0["ci_lo"] == 0 and r0["ci_hi"] == 0
    r1 = P.paired_bootstrap(np.ones(100), np.zeros(100), vids, 500, 0)
    assert r1["diff"] == 1 and r1["ci_lo"] == 1
    assert P.paired_bootstrap(a, 1 - a, vids, 500, 3) == P.paired_bootstrap(a, 1 - a, vids, 500, 3)


def test_temperature_recovers():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(4000, 3)) * 3
    y = np.array([rng.choice(3, p=p) for p in P.softmax(z, 3.0)])
    assert abs(P.fit_temperature(z, y) - 3.0) < 0.4


def test_oracle():
    o = P.Outcomes(["a", "b"], ["a", "b"], np.array([0, 0]), np.array([[1, 0, 0], [0, 0, 1]]),
                   np.zeros(2), np.zeros((2, 3)))
    assert P.oracle_accuracy(o) == 0.5  # uniform success does not count for the side oracle
