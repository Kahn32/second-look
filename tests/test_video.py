import numpy as np
import pytest

av = pytest.importorskip("av")
from secondlook import video, sampling


@pytest.mark.parametrize("n_pre,n_post", [(40, 40), (3, 25)])
def test_decoded_frames_match_plan(tmp_path, n_pre, n_post):
    pre = tmp_path / "pre.mp4"; post = tmp_path / "post.mp4"
    video.write_synthetic_clip(pre, n_pre, seed=1); video.write_synthetic_clip(post, n_post, seed=2)
    plan, fpre, fpost, pts, ms = video.load_plan_frames(pre, post, "before")
    assert len(pts[0]) == n_pre and len(pts[1]) == n_post
    assert len(fpre) == 4 and len(fpost) == 2
    # frame identity: red channel of top-left quadrant encodes frame index*4
    for idx, fr in zip(plan.pre.indices, fpre):
        assert abs(int(fr[4, 4, 0]) - min(255, idx * 4)) <= 8
    assert ms >= 0


def test_only_segment_files_opened(tmp_path, monkeypatch):
    pre = tmp_path / "pre.mp4"; post = tmp_path / "post.mp4"
    video.write_synthetic_clip(pre, 10); video.write_synthetic_clip(post, 10)
    opened = []
    real = av.open
    monkeypatch.setattr(av, "open", lambda p, *a, **k: (opened.append(p), real(p, *a, **k))[1])
    video.load_plan_frames(pre, post, "uniform")
    assert set(opened) <= {str(pre), str(post)}
