import inspect

import numpy as np
import pytest
import torch

from secondlook import heads as H, train as TR, features as FE, fixtures, policies as P
from secondlook.transitions import transition_loss


def _inputs(B=3, dv=32, dt=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    grid = torch.randn(B, 4, 4, dv, generator=g)
    times = torch.tensor([[0.25, 0.75, 0.25, 0.75]]).repeat(B, 1)
    return grid, times, torch.randn(B, dt, generator=g), torch.randn(B, 3, generator=g)


@pytest.mark.parametrize("B", [1, 5])
def test_shapes_all_routers(B):
    grid, times, prompt, scores = _inputs(B)
    out = H.SpatialStudent(32, 16).eval()(grid, times, prompt, scores)
    assert out["base_logits"].shape == (B,) and out["transition_logits"].shape == (B, 2, 2)
    assert out["dense_logits"].shape == (B, 2, 3) and out["codes"].shape == (B, 2, 24)
    o2 = H.PooledHead(32, 16).eval()(frames=grid.mean(2), prompt=prompt, scores=scores)
    assert o2["base_logits"].shape == (B,) and o2["transition_logits"].shape == (B, 2, 2)
    assert H.DirectGain(32, 16).eval()(grid.mean(2), prompt, scores)["gain"].shape == (B, 2)
    assert H.PooledStudent(32, 16).eval()(grid, times, prompt, scores)["dense_logits"].shape == (B, 2, 3)
    dec = H.ResidualDecoder(24, 32)
    assert dec(out["codes"], torch.rand(B, 2, 2)).shape == (B, 2, 2, 4, 32)


def test_student_signature_has_no_teacher_or_labels():
    params = set(inspect.signature(H.SpatialStudent.forward).parameters)
    assert params == {"self", "base_grid", "base_times", "prompt_state", "base_scores"}


def test_missing_grid_fails_clearly():
    _, times, prompt, scores = _inputs()
    with pytest.raises(ValueError, match="grid"):
        H.SpatialStudent(32, 16)(None, times, prompt, scores)


def test_kl_zero_at_equal_and_offset_invariance():
    z = torch.randn(4, 2, 3)
    assert H.kl_teacher(z, z).abs() < 1e-6
    assert H.kl_teacher(z, z + 5.0).abs() < 1e-6  # logit offset invariance
    grid, times, prompt, scores = _inputs()
    m = H.SpatialStudent(32, 16).eval()
    a = m(grid, times, prompt, scores); b = m(grid, times, prompt, scores + 7.0)
    assert torch.allclose(a["dense_logits"], b["dense_logits"], atol=1e-5)
    assert torch.allclose(a["dense_logits"].mean(-1), torch.zeros(3, 2), atol=1e-5)


def test_teacher_gradient_isolation_and_student_grads():
    grid, times, prompt, scores = _inputs()
    m = H.SpatialStudent(32, 16)
    teacher = torch.randn(3, 2, 3, requires_grad=True)
    out = m(grid, times, prompt, scores)
    loss = H.kl_teacher(out["dense_logits"], teacher) + transition_loss(
        out["base_logits"], out["transition_logits"], torch.tensor([0., 1, 0]), torch.ones(3, 2))[0]
    loss.backward()
    assert teacher.grad is None
    named = dict(m.named_parameters())
    for k in ("vproj.weight", "delta.weight", "trans.0.weight", "base.0.weight", "xattn.in_proj_weight"):
        assert named[k].grad is not None and named[k].grad.abs().sum() > 0, k


def test_grid_time_ordering_matters():
    grid, times, prompt, scores = _inputs()
    m = H.SpatialStudent(32, 16).eval()
    a = m(grid, times, prompt, scores)["transition_logits"]
    swapped = grid[:, [2, 3, 0, 1]]  # pre<->post
    b = m(swapped, times, prompt, scores)["transition_logits"]
    assert not torch.allclose(a, b)


def test_side_specific_residuals():
    B, D = 2, 5
    base = torch.zeros(B, 4, 4, D)
    for f in range(4):
        base[:, f] = f + 1.0  # frame f has value f+1
    bt = torch.tensor([[0.25, 0.75, 0.25, 0.75]]).repeat(B, 1)
    et = torch.tensor([[[0.125, 0.875], [0.125, 0.875]]]).repeat(B, 1, 1)
    extra = torch.full((B, 2, 2, 4, D), 10.0)
    r = H.residual_targets(base, bt, extra, et)
    # before side: nearest pre frames 0 (val 1) and 1 (val 2); after: post frames 2 (3), 3 (4)
    assert torch.allclose(r[:, 0, 0], torch.full((B, 4, D), 9.0))
    assert torch.allclose(r[:, 0, 1], torch.full((B, 4, D), 8.0))
    assert torch.allclose(r[:, 1, 0], torch.full((B, 4, D), 7.0))
    assert torch.allclose(r[:, 1, 1], torch.full((B, 4, D), 6.0))


def test_cell_masks():
    r = torch.randn(3, 2, 2, 4, 6)
    for mode in ("all", "top4", "random4"):
        m = H.cell_mask(r, mode)
        assert m.shape == (3, 2, 2, 4)
        assert (m.reshape(3, 2, 8).sum(-1) == (8 if mode == "all" else 4)).all()


def _small_data(seed=0):
    f, t, o, c = fixtures.make_fixture(n_videos=60, q_per_video=1, dv=24, dt=12, seed=seed)
    return f, t, o


def test_training_runs_and_decoder_drop_leaves_inference_unchanged():
    f, t, o = _small_data()
    idx = np.arange(40); dv = np.arange(40, 60)
    cfg = TR.TrainCfg(kind="spatial", epochs=2, batch=16)
    m, log = TR.train_router(cfg, f.index(idx), o.subset(idx), f.index(dv), o.subset(dv), t.index(idx))
    assert log["decoder_params"] > 0 and log["trainable_params"] > 0
    g1, _ = TR.predict(m, f.index(dv))
    g2, _ = TR.predict(m, f.index(dv))  # decoder is not part of the model at all
    assert np.allclose(g1, g2)
    assert not any("ResidualDecoder" in type(x).__name__ for x in m.modules())


def test_predictions_independent_of_targets_and_outcomes():
    f, t, o = _small_data()
    idx = np.arange(40); dv = np.arange(40, 60)
    cfg = TR.TrainCfg(kind="spatial", epochs=2, batch=16)
    m, _ = TR.train_router(cfg, f.index(idx), o.subset(idx), f.index(dv), o.subset(dv), t.index(idx))
    g1, _ = TR.predict(m, f.index(dv))
    # shuffle teacher targets and outcome columns AFTER training: fixed features => identical predictions
    t.teacher_logits[:] = t.teacher_logits[torch.randperm(len(t.teacher_logits))]
    o.y[:] = o.y[::-1]; o.y0[:] = 1 - o.y0
    g2, _ = TR.predict(m, f.index(dv))
    assert np.array_equal(g1, g2)
    # evaluation without any target store
    assert TR.predict(m, f.index(dv))[0].shape == (20, 2)


def test_swap_control_swaps_targets_not_labels():
    f, t, o = _small_data()
    cfg = TR.TrainCfg(swap_control=True)
    teacher, res, ext = TR.prepare_aux(f, t, o.qids, cfg)
    m = TR.swap_mask(o.qids)
    assert 0 < m.sum() < len(m)
    assert torch.equal(teacher[m], t.teacher_logits[m].flip(1))
    assert torch.equal(teacher[~m], t.teacher_logits[~m])
    res0 = H.residual_targets(f.grid, f.times, t.extra_grid, t.extra_times)
    assert torch.equal(res[m], res0[m].flip(1))  # residuals computed before swap


def test_pca_train_only_rank_cap():
    X = torch.randn(10, 50)
    p = FE.PCA(32).fit(X)
    assert p.k <= 9
    Z = p.transform(torch.randn(3, 50))
    assert Z.shape == (3, p.k)


def test_confidence_features_permutation_invariant():
    s = torch.randn(5, 3)
    a = FE.confidence_features(s); b = FE.confidence_features(s[:, [2, 0, 1]])
    assert torch.allclose(a, b)


def test_rudner_pieces():
    import torch
    from secondlook import heads as H
    assert abs(H.uap_penalty(torch.zeros(4, 2)).item()) < 1e-6          # uniform = prior
    assert H.uap_penalty(torch.full((4, 2), 5.0)).item() > 0.5
    assert abs(H.fsvi_kl(torch.zeros(3), torch.ones(3), 1.0).item()) < 1e-6
    bl = H.BayesLinear(8, 2); x = torch.randn(5, 8)
    bl.eval(); a, m, v = bl(x); assert torch.equal(a, m) and (v > 0).all()
    bl.train(); s, _, _ = bl(x); assert not torch.equal(s, m)
    h = H.BayesPooledHead(16, 8).eval()
    out = h(frames=torch.randn(3, 4, 16), prompt=torch.randn(3, 8), scores=torch.randn(3, 3))
    assert out["trans_var"].shape == (3, 2, 2) and out["base_logits"].shape == (3,)
