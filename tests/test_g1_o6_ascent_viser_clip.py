import hashlib
import json

import numpy as np
import pytest


def test_viser_uses_the_measured_ascent_archive(tmp_path):
    from scripts.view.view_one_rung_ascent import native_clip

    path = tmp_path / "ascent_commands.npz"
    clock = np.array([0.0, 0.02])
    poses = np.array([[1.0], [1.01]])
    np.savez(path, time=clock, phase=["left_hand_close", "final_hold"], qpos=poses)
    record = {
        "command_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "recording_sha256": "native-trace",
    }
    (tmp_path / "ascent_recording.json").write_text(json.dumps(record))
    receipt = {"matches_recorded_state": True, "recording_sha256": "native-trace"}
    (tmp_path / "ascent_verification.json").write_text(json.dumps(receipt))
    time, phase, qpos = native_clip(tmp_path)
    np.testing.assert_array_equal(time, clock)
    np.testing.assert_array_equal(qpos, poses)
    assert phase[-1] == "final_hold"
    np.savez(path, time=clock, phase=phase, qpos=poses + 1)
    with pytest.raises(ValueError, match="archive"):
        native_clip(tmp_path)
