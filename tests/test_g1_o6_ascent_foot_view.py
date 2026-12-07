import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pytest


def test_video_finger_caption_uses_the_recorded_commands(tmp_path):
    from scripts.view.view_native_ascent import finger_caption

    audit = tmp_path / "load_audit.json"
    recording = {"command_sha256": "abc", "recording_sha256": "def"}
    (tmp_path / "recording.json").write_text(json.dumps(recording))
    audit.write_text(
        json.dumps(
            {
                "command_sha256": "abc",
                "finger_limits": {
                    "left_pinky_peak_resultant_N": {"value": 23.6942},
                    "right_thumb_peak_excursion_deg": {"value": 2.28276},
                },
            }
        )
    )
    caption = finger_caption(tmp_path, "def", audit)
    assert "23.694 N" in caption and "2.283" in caption and "overtravel" in caption
    with pytest.raises(ValueError, match="different"):
        finger_caption(tmp_path, "unrelated", audit)
    recording["command_sha256"] = "other"
    (tmp_path / "recording.json").write_text(json.dumps(recording))
    with pytest.raises(ValueError, match="different"):
        finger_caption(tmp_path, "def", audit)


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
