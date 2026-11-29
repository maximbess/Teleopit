"""Phase boundaries and whole-body IK are part of the public ascent trajectory."""

import numpy as np


def test_schedule_has_one_swing_and_preserves_prefix():
    from teleopit.sim.g1_o6_support.ascent import schedule

    order = (0, 3, 1, 2)
    prefix = schedule(order[:2])
    full = schedule(order)
    assert [p for p in full[: len(prefix)]] == prefix
    assert full[0].rungs == (7, 7, 2, 2)
    assert full[-1].rungs == (8, 8, 3, 3)
    assert full[-1].duration >= 2
    assert all(sum(r == 0 for r in p.rungs) <= 1 for p in full)
    assert all(p.rungs[p.limb] == 0 for p in full if p.stage == "traverse")


def test_quaternion_velocity_uses_the_short_rotation():
    import mujoco

    from teleopit.sim.g1_o6_support.ascent import velocities

    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>'
    )
    q = np.tile(model.qpos0, (3, 1))
    q[:, 0] = [0, 0.01, 0.02]
    q[1, 3:7] *= -1
    v = velocities(model, q, 0.02)
    np.testing.assert_allclose(v[:, 0], 0.5)
    np.testing.assert_allclose(v[:, 1:], 0, atol=1e-10)


def test_a_changed_prefix_cannot_be_extended(tmp_path):
    import hashlib
    import json

    import pytest

    from scripts.g1_o6_ascent_reference import read_prefix

    folder = tmp_path
    manifest = {
        "order": [3, 2],
        "com_shift_m": 0.045,
        "spread_patch": True,
        "events": [],
    }
    (folder / "manifest.json").write_text(json.dumps(manifest))
    trajectory = folder / "trajectory.npz"
    np.savez(trajectory, qpos=np.zeros((2, 58)), ctrl=np.zeros((2, 41)))
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (trajectory, folder / "manifest.json")
    }
    (folder / "prefix_check.json").write_text(
        json.dumps({"passed": True, "sha256": hashes})
    )
    np.savez(trajectory, qpos=np.ones((2, 58)), ctrl=np.zeros((2, 41)))
    with pytest.raises(ValueError, match="checked prefix"):
        read_prefix(folder, (3, 2, 1, 0), 0.045, True, {})
