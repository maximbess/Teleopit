from pathlib import Path

import imageio.v2 as imageio
import numpy as np


def test_swing_camera_replays_the_same_native_sample(tmp_path):
    from scripts.g1_o6_ascent_native_verify import verify
    from scripts.view.view_native_ascent import render

    run = Path("docs/g1_o6/one_rung_ascent/native_raw")
    verify(run, tmp_path)
    receipt = tmp_path / "verification.json"
    conventional = tmp_path / "hands.mp4"
    swing = tmp_path / "swing.mp4"
    old = render(run, receipt, conventional, fps=2)
    new = render(run, receipt, swing, fps=2, foot_detail=True)
    assert new["views"] == ["whole_body", "left_hand", "left_foot_and_tread_3"]
    assert new["native_frames"] == old["native_frames"]
    assert new["final_fz_N"] == old["final_fz_N"]
    with imageio.get_reader(conventional) as hands, imageio.get_reader(swing) as feet:
        a, b = hands.get_data(0), feet.get_data(0)
    np.testing.assert_allclose(a[32:416, 20:780], b[32:416, 20:780], atol=12)
    assert np.mean(np.abs(a[32:416, 820:].astype(float) - b[32:416, 820:])) > 8
