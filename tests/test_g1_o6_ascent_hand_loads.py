import mujoco
import numpy as np
import pytest

from scripts.g1_o6_ascent_hand_loads import audit, check_boundary, summarize_hand
from scripts.g1_o6_ascent_physics import DEFAULT_FIXTURE, prepare


def test_finger_limits_use_friction_and_all_right_thumb_axes():
    from scripts.g1_o6_ascent_hand_loads import finger_limits

    left = {"pinky": {"resultant_all_segments_N": {"value": 24.9, "at_s": 1.0}}}
    angles = {
        f"right_o6_rh_thumb_{axis}": {
            end: {"value": 0.0, "at_s": 0.0}
            for end in ("undertravel_deg", "overtravel_deg")
        }
        for axis in ("cmc_pitch", "cmc_yaw", "ip")
    }
    assert finger_limits(left, angles)["passed"]
    left["pinky"]["resultant_all_external_N"] = {"value": 25.2, "at_s": 0.8}
    assert not finger_limits(left, angles)["left_pinky_below_25_N"]
    del left["pinky"]["resultant_all_external_N"]
    left["pinky"]["resultant_all_segments_N"]["value"] = 25.0
    result = finger_limits(left, angles)
    assert not result["passed"] and not result["left_pinky_below_25_N"]
    left["pinky"]["resultant_all_segments_N"]["value"] = 23.0
    angles["right_o6_rh_thumb_ip"]["undertravel_deg"] = {"value": 0.15, "at_s": 2.0}
    result = finger_limits(left, angles)
    assert not result["passed"] and result["left_pinky_below_25_N"]
    assert result["right_thumb_peak_excursion_deg"]["at_s"] == 2.0
    angles["right_o6_rh_thumb_cmc_yaw"]["overtravel_deg"] = {"value": 0.4, "at_s": 2.5}
    assert finger_limits(left, angles)["right_thumb_peak_excursion_deg"][
        "joint"
    ].endswith("cmc_yaw")


def test_exact_boundary_includes_velocity_and_reports_tick():
    sample = {"qpos": np.zeros((2, 3)), "qvel": np.zeros((2, 2))}
    sample["qvel"][1, 0] = 1e-7
    with pytest.raises(ValueError, match="qvel.*boundary 1"):
        check_boundary(np.zeros(3), np.zeros(2), sample, 1)
    sample["qvel"][1, 0] = np.nan
    with pytest.raises(ValueError, match="qvel.*boundary 1"):
        check_boundary(np.zeros(3), np.zeros(2), sample, 1)


def test_left_little_force_includes_friction_on_a_ladder_rail():
    from scripts.g1_o6_ascent_hand_loads import contact_pairs, measure_contacts

    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <geom name="rail" type="plane" size="1 1 .1"/>
          <body name="pelvis" pos="0 0 .009">
            <freejoint/><geom name="pad" size=".01" mass=".1"/><site name="tip"/>
          </body>
        </worldbody></mujoco>
    """)
    data = mujoco.MjData(model)
    data.qvel[0] = 0.1
    mujoco.mj_step(model, data)
    assert data.ncon == 1
    wrench = np.empty(6)
    mujoco.mj_contactForce(model, data, 0, wrench)
    contact = data.contact[0]
    sign = 1 if contact.geom[1] == model.geom("pad").id else -1
    expected = sign * contact.frame.reshape(3, 3).T @ wrench[:3]
    assert np.linalg.norm(expected) > wrench[0]
    pairs = contact_pairs(model, {model.geom("pad").id: (0, 0)}, {0})
    sample = (np.zeros(1), np.zeros((1, 3)), np.full(1, np.inf), np.zeros(1))
    little = np.zeros(3)
    measure_contacts(model, data, pairs, sample, little, wrench)
    np.testing.assert_allclose(little, expected)
    np.testing.assert_array_equal(sample[1], 0.0)


def test_segment_forces_and_terminal_mount_metrics():
    normal = np.zeros((3, 5, 2))
    normal[:, 0] = [[2, 8], [5, 2], [1, 6]]
    force = np.zeros((3, 5, 2, 3))
    force[0, 0, :, 0] = [2, -8]
    force[1, 0, 0] = [3, 4, 0]
    mount = np.zeros((3, 2, 3))
    mount[:, 0, 0] = [100, 4, -2]
    distance = np.full_like(normal, np.inf)
    far = np.zeros_like(normal)
    summary = summarize_hand(normal, force, mount, distance, far, 0.002, 2)
    assert summary["thumb"]["max_normal_N"]["value"] == 10
    assert summary["thumb"]["distal_and_proximal_normal_N_at_peak"] == [2, 8]
    assert summary["thumb"]["distal_peak_resultant_N"] == {"value": 5.0, "at_s": 0.002}
    assert summary["thumb"]["proximal_peak_normal_N"]["value"] == 8
    assert summary["thumb"]["resultant_all_segments_N"]["value"] == 6
    assert summary["terminal"]["mean_mount_force_norm_N"] == 3
    assert summary["terminal"]["mean_sum_digit_normals_N"] == 7
    assert summary["terminal"]["mean_digit_contact_resultant_norm_N"] == 2.5


def test_replays_20_native_samples_per_command_and_rejects_bad_terminal(tmp_path):
    env, _ = prepare(None, DEFAULT_FIXTURE)
    model, data = env.model, env.data
    qpos, qvel, ctrl = data.qpos.copy(), data.qvel.copy(), data.ctrl.copy()
    mujoco.mj_step(model, data, nstep=20)
    mujoco.mj_forward(model, data)
    archive = dict(
        time=[0, 0.020],
        qpos=np.stack([qpos, data.qpos]),
        qvel=np.stack([qvel, data.qvel]),
        ctrl=np.stack([ctrl, ctrl]),
        phase=["baseline_hold"] * 2,
        moving=[-1] * 2,
        support=[[7, 7, 2, 2]] * 2,
        grip=np.zeros((2, 2)),
    )
    path = tmp_path / "short.npz"
    np.savez(path, **archive)
    result = audit(path, tmp_path / "good", trace=True)
    assert result["source"] == "short.npz"
    assert result["native_samples"] == 20
    assert result["terminal_window_s"] == pytest.approx(0.020)
    with np.load(tmp_path / "good" / "load_trace.npz") as measurements:
        np.testing.assert_array_equal(measurements["time"], np.arange(20) * 0.001)
        assert measurements["normal"][:, :, :, 0].max() > 0
    archive["qvel"][-1, 0] += 0.001
    np.savez(path, **archive)
    with pytest.raises(ValueError, match="qvel.*boundary 1"):
        audit(path, tmp_path / "bad")
    assert not (tmp_path / "bad" / "load_audit.json").exists()
