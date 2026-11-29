"""Use the measured four-support state when the redistributed run is available."""

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from scripts.g1_o6_ascent_check import check_run, sensitivity_checks
from teleopit.sim.g1_o6_support.ladder_campaign import file_hash


@pytest.fixture
def recorded_hold(tmp_path):
    scene = Path("outputs/g1_o6/g6_thumb_reference/runs/control_screen/scene.mjb")
    recorded = Path(
        "outputs/g1_o6/rung7_redistribution_verified/free_left_1/release/commands.npz"
    )
    if not scene.exists() or not recorded.exists():
        pytest.skip("Reproduce the verified rung-7 recording first")
    model = mujoco.MjModel.from_binary_path(str(scene))
    manifest = {
        "scene": scene.as_posix(),
        "scene_sha256": file_hash(scene),
        "joint_names": [model.joint(j).name for j in range(model.njnt)],
        "thresholds": {},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with np.load(recorded) as archive:
        keep = (archive["time"] >= 6.87999) & (archive["time"] <= 7.00001)
        values = {key: archive[key][keep] for key in ("time", "qpos", "qvel", "ctrl")}
        grip = archive["grip_request"][keep]
    values["time"] -= values["time"][0]
    n = len(grip)
    support = np.tile([7, 7, 2, 2], (n, 1))
    np.savez(
        tmp_path / "trajectory.npz",
        **values,
        grip=grip,
        support=support,
        phase=np.where(np.arange(n) < n // 2, "initial_hold", "hold"),
        moving=np.full(n, -1),
        source_rung=support,
        destination_rung=support,
    )
    return tmp_path


def test_measured_prefix_and_mutations(recorded_hold):
    report = check_run(recorded_hold, prefix=True)
    assert report["passed"], report["first_failure"]
    assert report["samples"] == 121
    for mutation in sensitivity_checks(recorded_hold).values():
        assert mutation["detected"], mutation
        assert mutation["observed"]["interval_s"] == pytest.approx(
            mutation["expected_interval_s"]
        )


def test_partial_motion_cannot_pass_full_ascent(recorded_hold):
    report = check_run(recorded_hold)
    assert not report["passed"]
    assert "terminal_support" in report["violations"]
    assert "terminal_hold" in report["violations"]


def test_video_keeps_final_sample_and_three_views(recorded_hold):
    import imageio.v2 as imageio
    from scripts.view.view_one_rung_ascent import render

    output = recorded_hold / "replay.mp4"
    render(recorded_hold, output, fps=10)
    with imageio.get_reader(output) as reader:
        assert reader.count_frames() == 3
        h, w, channels = reader.get_data(0).shape
    assert w == 3 * h and channels == 3


def test_submillimetre_grasps_at_native_distance_zero(recorded_hold):
    from scripts.g1_o6_ascent_check import Geometry, read_run

    model, a, _ = read_run(recorded_hold)
    geometry = Geometry(model)
    for offset in np.linspace(0, 0.0001, 31):
        q = a["qpos"][-1].copy()
        q[2] += offset
        geometry.update(q)
        rows, _ = geometry.contacts()
        for k in (0, 1):
            assert geometry.patch(k, 7, rows.get((k, 7), []), 0.001), (k, offset)


@pytest.mark.parametrize("collision", ["leg_rail", "self"])
def test_leg_collisions_report_actual_hulls(recorded_hold, collision):
    from scripts.g1_o6_ascent_check import read_run

    model, a, _ = read_run(recorded_hold)
    if collision == "leg_rail":
        a["qpos"][:, 0] += 0.06
        a["qpos"][:, 1] += 0.15
        names = ("left_ladder_rail_02", "left_knee_omni_060_collision")
    else:
        a["qpos"][:, model.joint("left_hip_roll_joint").qposadr[0]] -= 0.2
        a["qpos"][:, model.joint("right_hip_roll_joint").qposadr[0]] += 0.2
        names = ("left_knee_omni_061_collision", "right_knee_omni_152_collision")
    np.savez(recorded_hold / "trajectory.npz", **a)
    report = check_run(recorded_hold, prefix=True, stop_after="unintended_collision")
    hit = report["violations"]["unintended_collision"]
    assert hit["time_s"] == pytest.approx(0.0)
    assert any(
        set(pair) == set(names) for pair in hit["active_contacts"]["other_pairs"]
    )


def test_inconsistent_exported_velocity(recorded_hold):
    from scripts.g1_o6_ascent_check import read_run

    _, arrays, _ = read_run(recorded_hold)
    arrays["qvel"][:, 6] += 0.15
    np.savez(recorded_hold / "trajectory.npz", **arrays)
    report = check_run(recorded_hold, prefix=True)
    assert report["violations"]["velocity_consistency_rad_s"]["time_s"] == 0.0


def test_manifest_cannot_relax_frozen_project_thresholds(recorded_hold):
    from scripts.g1_o6_ascent_check import read_run

    path = recorded_hold / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["thresholds"]["terminal_position_m"] = 1.0
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="threshold"):
        read_run(recorded_hold)


def test_bundle_loads_reference_with_archived_scene_missing(recorded_hold):
    import gzip
    from scripts.g1_o6_ascent_check import read_run

    path = recorded_hold / "manifest.json"
    manifest = json.loads(path.read_text())
    source = Path(manifest["scene"])
    with gzip.open(recorded_hold / "scene.mjb.gz", "wb", compresslevel=1) as bundle:
        bundle.write(source.read_bytes())
    manifest["scene"] = "absent/scene.mjb"
    path.write_text(json.dumps(manifest))
    model, _, _ = read_run(recorded_hold)
    assert model.nq == 58
    mutations = sensitivity_checks(recorded_hold)
    assert all(case["detected"] for case in mutations.values())
    with gzip.open(recorded_hold / "scene.mjb.gz", "wb") as bundle:
        bundle.write(b"invalid scene")
    with pytest.raises(ValueError, match="SHA-256"):
        read_run(recorded_hold)
