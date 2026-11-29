"""Native command replay tests use the archived failure and a fresh hold control."""

from pathlib import Path

import numpy as np
import pytest


def test_archived_failure_is_recovered_from_native_controls(tmp_path):
    from scripts.g1_o6_ascent_native_verify import verify

    run = Path("docs/g1_o6/one_rung_ascent/native_raw")
    result = verify(run, tmp_path)
    assert result["verdict"] == "FAIL"
    assert result["first_failure"]["time_s"] == pytest.approx(1.123)
    assert result["first_failure"]["limb"] == "left_hand"
    assert result["first_failure"]["missing_ordered_digits"] == ["pinky"]
    assert result["zero_assistance"]["passed"]
    assert result["zero_assistance"]["steps"] == 7000 + 1124
    assert result["matches_recorded_state"]
    assert result["terminal"]["available"] is False


def test_native_baseline_has_measured_loads_and_no_external_assistance(tmp_path):
    from scripts.g1_o6_ascent_native_verify import verify
    from scripts.g1_o6_ascent_physics import run
    from teleopit.sim.g1_o6_support.ascent_launch import DEFAULT_FIXTURE

    run(None, DEFAULT_FIXTURE, tmp_path, None)
    result = verify(tmp_path, tmp_path / "audit", baseline=True)
    assert result["verdict"] == "PASS"
    assert result["mode"] == "baseline_hold" and not result["transfers"]
    assert result["zero_assistance"]["steps"] == 9000
    assert result["zero_assistance"]["passed"]
    with np.load(tmp_path / "physics.npz") as trace:
        np.testing.assert_allclose(
            result["terminal"]["mean_fz_N"], trace["fz"].mean(axis=0), atol=1e-7
        )
        np.testing.assert_allclose(
            result["last_two_seconds_observed"]["mean_fz_N"],
            trace["fz"].mean(axis=0),
            atol=1e-7,
        )


def test_native_video_uses_exact_observed_failure_pose_and_load(tmp_path):
    import imageio.v2 as imageio

    from scripts.g1_o6_ascent_native_verify import verify
    from scripts.view.view_native_ascent import render

    run = Path("docs/g1_o6/one_rung_ascent/native_raw")
    verify(run, tmp_path)
    metadata = render(run, tmp_path / "verification.json", tmp_path / "native.mp4", 15)
    assert metadata["final_native_sample"] == 1123
    assert metadata["final_native_time_s"] == pytest.approx(1.123)
    assert metadata["final_fz_N"][0] == pytest.approx(3.2543056675)
    assert metadata["failure"]["limb"] == "left_hand"
    with imageio.get_reader(tmp_path / "native.mp4") as reader:
        assert reader.count_frames() == metadata["frames"]
        assert reader.get_data(0).shape == (480, 1200, 3)


def test_audit_detects_injected_root_force_and_disabled_coupling():
    import mujoco

    from teleopit.sim.g1_o6_support.ascent_launch import load_launch_model
    from teleopit.sim.g1_o6_support.ascent_native_audit import AssistanceAudit

    model = load_launch_model()
    data = mujoco.MjData(model)
    audit = AssistanceAudit(model)
    data.qfrc_applied[0] = 3.0
    data.xfrc_applied[model.body("pelvis").id, 2] = 12.0
    data.eq_active[0] = 0
    audit.step(data)
    report = audit.result()
    assert not report["passed"] and report["first_bad_step"] == 0
    assert report["max"][:3] == [3.0, 12.0, 0.0]
    assert report["min"][3:5] == [9.0, 9.0]


def test_rung_change_needs_ordered_measured_milestones():
    from scripts.g1_o6_ascent_native_verify import Verdict, transfer

    # One foot unloads from 150 N, clears both rungs, then holds 500 ms.
    n = 504
    a = {
        "time": np.arange(n) * 0.001,
        "phase": np.array(
            [
                "left_foot_shift",
                "left_foot_lift",
                "left_foot_traverse",
                "left_foot_land",
            ]
            + ["left_foot_load"] * 500
        ),
    }
    m = {
        "force": np.zeros((n, 4, 2, 3)),
        "touched": np.zeros((n, 4, 2), bool),
        "loaded": np.zeros((n, 4, 2), bool),
        "stable": np.zeros((n, 4, 2), bool),
        "gap": np.full(n, np.nan),
    }
    m["force"][:2, 2, 0, 2] = [150, 8]
    m["touched"][:2, 2, 0] = True
    m["gap"][2] = 0.007
    m["loaded"][3:, 2, 1] = True
    m["force"][3:, 2, 1, 2] = 75.0
    m["stable"][4:, 2, 1] = True
    v = Verdict(a["time"])
    result = transfer(a, m, v, 0, n, 2)
    assert result["complete"] and result["events_s"][
        "destination_confirmed"
    ] == pytest.approx(0.503)
    assert result["minimum_traverse_clearance_m"] == 0.007
    assert result["destination_fz_at_confirmation_N"] == 75
    m["stable"][-1, 2, 1] = False
    assert not transfer(a, m, v, 0, n, 2)["complete"]


@pytest.mark.parametrize(
    ("fault", "expected"),
    [
        ("unload", "source_load_at_departure"),
        ("clearance", "swing_clearance"),
        ("confirmation", "incomplete_transfer"),
    ],
)
def test_rejects_each_transfer_gate(fault, expected):
    from scripts.g1_o6_ascent_native_verify import Verdict, transfer

    n = 507
    a = {
        "time": np.arange(n) * 0.001,
        "phase": np.array(
            [
                "left_foot_shift",
                "left_foot_lift",
                "left_foot_traverse",
                "left_foot_traverse",
                "left_foot_land",
            ]
            + ["left_foot_load"] * 501
            + ["right_hand_release"]
        ),
    }
    m = {
        "force": np.zeros((n, 4, 2, 3)),
        "touched": np.zeros((n, 4, 2), bool),
        "loaded": np.zeros((n, 4, 2), bool),
        "stable": np.zeros((n, 4, 2), bool),
        "gap": np.full(n, np.nan),
    }
    m["force"][:2, 2, 0, 2] = [150, 8]
    m["touched"][:2, 2, 0] = True
    m["gap"][2:4] = 0.007
    m["loaded"][4:, 2, 1] = True
    m["stable"][5:, 2, 1] = True
    if fault == "unload":
        m["force"][1, 2, 0, 2] = 140
    if fault == "clearance":
        m["gap"][2] = 0.004
    if fault == "confirmation":
        m["stable"][6, 2, 1] = False
    verdict = Verdict(a["time"])
    entry = transfer(a, m, verdict, 0, n - 1, 2)
    assert verdict.first()["check"] == expected
    assert not entry["complete"]


def test_native_state_and_load_tampering_are_localized(tmp_path):
    from scripts.g1_o6_ascent_native_verify import verify

    path = Path("docs/g1_o6/one_rung_ascent/native_raw/physics.npz")
    with np.load(path) as stream:
        a = {k: stream[k][:40].copy() for k in stream}
    a["grasp"][15, 0] = False
    a["qpos"][25, 0] += 0.02
    a["fz"][30, 3] += 30.0
    np.savez(tmp_path / "physics.npz", **a)
    result = verify(tmp_path, tmp_path / "audit")
    assert result["verdict"] == "FAIL" and not result["matches_recorded_state"]
    assert result["first_failure"]["time_s"] == pytest.approx(0.015)
    assert result["violations"]["recorded_grasp_mismatch"]["limb"] == "left_hand"
    assert result["violations"]["recorded_state_mismatch"]["frame"] == 25
    assert result["violations"]["recorded_support_force_mismatch"]["frame"] == 30


@pytest.mark.parametrize("fault", [None, "closed", "anchor", "early_touch"])
def test_native_hand_transfer_requires_open_digits_and_three_anchors(fault):
    from scripts.g1_o6_ascent_native_verify import Verdict, transfer_evidence
    from teleopit.sim.g1_o6_support.ascent_native_audit import START

    n = 505
    a = {
        "time": np.arange(n) * 0.001,
        "phase": np.array(
            [
                "left_hand_" + phase
                for phase in ["release", "retreat", "traverse", "approach", "close"]
            ]
            + ["left_hand_hold"] * 500
        ),
        "moving": np.zeros(n, dtype=int),
        "support": np.tile(START, (n, 1)),
    }
    m = {
        "force": np.zeros((n, 4, 2, 3)),
        "touched": np.zeros((n, 4, 2), bool),
        "loaded": np.zeros((n, 4, 2), bool),
        "stable": np.zeros((n, 4, 2), bool),
        "peaks": np.zeros((n, 4, 2)),
        "slip": np.zeros((n, 4, 2)),
        "gap": np.zeros(n),
        "encoders": np.zeros((n, 2, 6)),
    }
    m["force"][:2, 0, 0, 2] = [4, 0.1]
    m["touched"][:2, 0, 0] = True
    m["encoders"][0, 0] = 0.6
    m["encoders"][4:, 0] = 0.6
    m["gap"][2:4] = 0.01
    m["loaded"][4:, 0, 1] = True
    m["stable"][5:, 0, 1] = True
    m["stable"][:, 1:, 0] = True
    if fault == "closed":
        m["encoders"][1, 0, 3] = 0.6
    if fault == "anchor":
        m["stable"][3, 2, 0] = False
    if fault == "early_touch":
        m["loaded"][1, 0, 1] = True
    verdict = Verdict(a["time"])
    entries, end = transfer_evidence(a, m, verdict)
    assert entries[0]["complete"] == (fault is None)
    assert entries[0]["all_three_anchors_persisted"] == (fault != "anchor")
    assert end[0] == (8 if fault is None else 7)


def test_terminal_rejects_unfinished_ascent_and_missing_support():
    from scripts.g1_o6_ascent_native_verify import Verdict, evaluate_terminal

    v = Verdict(np.arange(2000) * 0.001)
    planted = np.ones((2000, 4), bool)
    planted[400, 2] = False
    evaluate_terminal(
        v, 2000, False, [], planted, np.array([0.0, 0.0, 0.265]), np.zeros(3), 0.0
    )
    assert set(v.failures) == {
        "terminal_support",
        "terminal_pose",
        "missing_four_transfers",
    }


def test_native_audit_localizes_assistance_after_preparation():
    from scripts.g1_o6_ascent_native_verify import Verdict, check_execution

    trace = {"time": np.arange(4) * 0.001, "phase": np.full(4, "initial_hold")}
    measures = {"stable": np.ones((4, 4, 2), bool)}
    measures["stable"][0, 3, 0] = False
    audit = {"passed": False, "steps": 7004, "first_bad_step": 7002}
    v = Verdict(trace["time"])
    check_execution(
        trace, measures, v, True, [], audit, {"qpos": 0, "qvel": 0.01, "ctrl": 0}
    )
    assert v.failures["external_assistance"]["time_s"] == pytest.approx(0.002)
    assert v.failures["initial_four_supports"]["limb"] == "right_foot"
    assert {"wrong_baseline_schedule", "initial_state"} <= v.failures.keys()


@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("time", [0.0, 0.02]),
        ("moving", [4, -1]),
        ("native_forward_after", [1]),
        ("native_forward_after", [0, 0]),
    ],
)
def test_native_recording_rejects_invalid_clock_and_schedule(field, bad_value):
    from scripts.g1_o6_ascent_native_verify import validate_native_clock

    trace = {"time": np.array([0, 0.001]), "moving": np.array([-1, -1])}
    trace[field] = np.array(bad_value)
    with pytest.raises(ValueError):
        validate_native_clock(trace, 2)


def test_diagnostic_recording_keeps_steps_after_first_failure(tmp_path):
    from scripts.g1_o6_ascent_native_record import record
    from scripts.g1_o6_ascent_physics import baseline_hold
    from teleopit.sim.g1_o6_support.ascent_launch import DEFAULT_FIXTURE

    short = {
        key: values[:3].copy() for key, values in baseline_hold(DEFAULT_FIXTURE).items()
    }
    short["moving"][:] = 3
    short["phase"] = np.full(3, "right_foot_lift")
    short["qvel"] = np.zeros((3, 57))
    np.savez(tmp_path / "commands.npz", **short)
    receipt = record(tmp_path / "commands.npz", tmp_path)
    assert receipt["first_runner_failure"]["time_s"] == 0
    assert (
        receipt["first_runner_failure"]["reason"]
        == "source still loaded before lift: right_foot"
    )
    with np.load(tmp_path / "physics.npz") as trace:
        assert trace["time"][-1] == pytest.approx(0.039)


def test_video_distinguishes_verified_prefix_from_contact_failure():
    from scripts.view.view_native_ascent import verdict_label

    receipt = {
        "first_failure": {
            "check": "missing_two_second_terminal_window",
            "time_s": 10,
            "limb": "robot",
        },
        "transfers": [{"complete": True, "events_s": {"destination_confirmed": 8.3}}],
    }
    assert "0/4" in verdict_label(receipt, 7.0)[0]
    assert "1/4" in verdict_label(receipt, 9.0)[0]


@pytest.mark.parametrize(
    "force,touch,expected",
    [
        (84.515, True, "Left foot carries 84.5 N on rung 2. Unload threshold 60.9 N."),
        (
            50.9,
            True,
            "Left foot still touches rung 2 at 50.9 N, below the 60.9 N unload threshold.",
        ),
        (0.0, False, "Left foot has no contact with rung 2. Source load 0.0 N."),
    ],
)
def test_video_reports_measured_load_during_unfinished_weight_shift(
    force, touch, expected
):
    from scripts.view.view_native_ascent import unfinished_shift_label

    trace = {"phase": np.array(["left_foot_shift"]), "force": np.zeros((1, 4, 2, 3))}
    trace["force"][0, 2, 0, 2] = force
    trace["touched"] = np.zeros((1, 4, 2), bool)
    trace["touched"][0, 2, 0] = touch
    receipt = {
        "transfers": [
            {"limb": "right_foot", "complete": True},
            {
                "limb": "left_foot",
                "complete": False,
                "initial_source_fz_N": 304.389,
                "source_rung": 2,
            },
        ]
    }
    assert unfinished_shift_label(trace, 0, receipt) == expected


def test_moving_foot_contact_on_unassigned_rung_is_localized():
    from scripts.g1_o6_ascent_native_verify import Verdict, compare_observation

    a = {
        "support": np.array([[7, 7, 2, 0]]),
        "fz": np.zeros((1, 4)),
        "slip": np.zeros((1, 4)),
        "measured_rung": np.zeros((1, 4), int),
        "grasp": np.zeros((1, 2), bool),
    }
    obs = {
        "force": np.zeros((4, 2, 3)),
        "loaded": np.zeros((4, 2), bool),
        "grasp": np.zeros((2, 2), bool),
        "slip": np.zeros((4, 2)),
        "wrong": [],
        "peaks": np.zeros((4, 2)),
    }
    obs["peaks"][3, 0] = 3
    v = Verdict(np.array([0.0]))
    compare_observation(a, 0, obs, "land", 3, v)
    assert v.first()["check"] == "unintended_rung"
    assert v.first()["limb"] == "right_foot"


def test_liftoff_replay_labels_certified_gap_and_continuing_source_contact():
    from scripts.view.view_native_ascent import unfinished_shift_label

    a = {
        "phase": np.array(["left_foot_lift", "left_foot_lift"]),
        "force": np.zeros((2, 4, 2, 3)),
        "touched": np.zeros((2, 4, 2), bool),
        "gap": np.array([0, 0.03]),
    }
    a["touched"][0, 2, 0] = True
    a["force"][0, 2, 0, 2] = 43.2
    receipt = {
        "transfers": [
            {
                "limb": "left_foot",
                "complete": False,
                "source_rung": 2,
                "initial_source_fz_N": 286.0,
            }
        ]
    }
    assert (
        unfinished_shift_label(a, 0, receipt)
        == "Left foot still touches rung 2 at 43.2 N."
    )
    assert (
        unfinished_shift_label(a, 1, receipt)
        == "Left foot has left rung 2. Certified clearance at least 30.0 mm."
    )


@pytest.mark.parametrize(
    "last_step, passed", [(0.02000000000000002, True), (0.024576, False)]
)
def test_twenty_ms_control_slew_includes_every_motor(last_step, passed):
    from scripts.g1_o6_ascent_native_verify import Verdict, check_native_commands

    clock = np.arange(47) * 0.001
    targets = np.array([[0.01, 0.0], [0.02, 0.02], [0.01, 0.02 + last_step]])
    trace = {"time": clock, "ctrl": np.repeat(targets, 20, axis=0)[: len(clock)]}
    v = Verdict(clock)
    report = check_native_commands(trace, np.zeros(2), ["knee", "elbow"], v)
    assert report["passed"] == passed
    assert report["tested_target_motor_transitions"] == 6
    assert report["peak"]["rate_rad_s"] == pytest.approx(last_step / 0.02)
    if not passed:
        assert v.first()["check"] == "command_slew"
        assert v.first()["time_s"] == pytest.approx(0.04)
        assert v.first()["limb"] == "elbow"
        assert report["over_limit_motor_transitions"] == 1


def test_checks_first_target_against_launch_and_detects_offclock_edits():
    from scripts.g1_o6_ascent_native_verify import Verdict, check_native_commands

    clock = np.arange(40) * 0.001
    ctrl = np.zeros((40, 2))
    ctrl[13:20, 0] = 0.005
    v = Verdict(clock)
    report = check_native_commands(
        {"time": clock, "ctrl": ctrl}, np.array([0.0, 0.03]), ["knee", "elbow"], v
    )
    assert v.first()["check"] == "command_slew" and v.first()["frame"] == 0
    assert v.failures["offclock_control_change"]["frame"] == 13
    assert report["offclock_motor_changes"] == 1 and not report["passed"]
