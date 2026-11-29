import json

import numpy as np
import pytest


def test_measured_four_contact_hold_replays_from_one_native_reset(tmp_path):
    from scripts.g1_o6_ascent_physics import run
    from teleopit.sim.g1_o6_support.ascent_launch import DEFAULT_FIXTURE

    result = run(None, DEFAULT_FIXTURE, tmp_path, trajectory=None)
    assert result["verdict"] == "PASS"
    assert result["duration_s"] == pytest.approx(2)
    assert result["launch_qpos_error_rad_or_m"] < 1e-9
    assert json.loads((tmp_path / "physics.json").read_text()) == result
    with np.load(tmp_path / "physics.npz") as trace:
        assert trace["fz"].shape == (2000, 4)
        assert trace["loaded"].all() and trace["grasp"].all()
        assert np.max(trace["pelvis_error_m"][::20]) < 1e-9
        assert np.all(trace["fz"][:, 2:] > 100)


def test_loaded_source_foot_blocks_lift_and_missing_anchored_finger_blocks_shift():
    from scripts.g1_o6_ascent_physics import TransferGates

    gate = object.__new__(TransferGates)
    gate.dt = 0.001
    gate.limb = -1
    gate.confirmed_s = 0.0
    gate.finished, gate.events, gate.last_phase = [], [], None
    obs = {
        "loaded": np.ones(4, dtype=bool),
        "grasp": np.ones(2, dtype=bool),
        "slip": np.zeros(4),
        "fz": np.array([4.0, 5.0, 160.0, 160.0]),
    }
    stance = np.array([7, 7, 2, 2])
    assert gate.check(None, "right_foot_shift", 3, stance, obs, [], 0.0)[0] is None
    reason, _ = gate.check(None, "right_foot_lift", 3, stance, obs, [], 2.0)
    assert "source still loaded" in reason
    obs["grasp"][0] = False
    assert (
        "left_hand" in gate.check(None, "right_foot_shift", 3, stance, obs, [], 0.1)[0]
    )


def test_compact_launch_fixture_recovers_measured_commands_and_grips():
    from teleopit.sim.g1_o6_support.ascent_launch import (
        DEFAULT_FIXTURE,
        measured_launch,
        open_template,
    )

    qpos, qvel, ctrl = measured_launch()
    assert (
        DEFAULT_FIXTURE.is_file()
        and qpos.shape == (58,)
        and qvel.shape == (57,)
        and ctrl.shape == (41,)
    )
    for side in ("left", "right"):
        q, c = open_template(DEFAULT_FIXTURE, side)
        assert q.shape == qpos.shape and c.shape == ctrl.shape
        assert np.all((c[29:35] if side == "left" else c[35:]) == 0)


def test_swing_foot_receives_zero_commanded_force_during_traverse():
    import mujoco

    from teleopit.sim.g1_o6_support.ascent_launch import (
        load_launch_model,
        measured_launch,
    )
    from teleopit.sim.g1_o6_support.ascent_servos import AscentServos

    model = load_launch_model()
    data = mujoco.MjData(model)
    data.qpos[:], data.qvel[:], data.ctrl[:] = measured_launch()
    mujoco.mj_forward(model, data)
    controller = AscentServos(model, data, {"phase": np.array(["right_foot_traverse"])})
    mujoco.mj_copyData(controller.ref, model, data)
    centers = data.site_xpos[controller.sites] + controller.patch_offsets
    for moving in (2, 3):
        f = controller.desired_forces(data, centers, moving, "right_foot_traverse", 0.5)
        np.testing.assert_array_equal(f[moving], np.zeros(3))
        assert f[5 - moving, 2] > 0


def test_native_reactions_keep_sign_and_reject_wrong_tread_and_self_contact():
    from scripts.g1_o6_ascent_physics import support_reactions

    def contact(regions, geoms, normal, force):
        return {
            "regions": regions,
            "geoms": geoms,
            "normal_force": normal,
            "force_on_second_world": force,
            "slip_m_s": 0.003,
        }

    rows = [
        contact(
            ["environment", "left_foot"], ["rung2", "heel"], 72.0, [1.0, 2.0, 72.0]
        ),
        contact(
            ["left_foot", "environment"], ["toe", "rung2"], 28.0, [-1.0, -2.0, -28.0]
        ),
        contact(
            ["environment", "left_hand"], ["rung7", "thumb"], 0.01, [0.0, 0.0, -0.01]
        ),
        contact(["environment", "left_foot"], ["rung3", "heel"], 5.0, [0.0, 0.0, 5.0]),
        contact(["left_foot", "right_foot"], ["toe", "shoe"], 1.0, [0.0, 0.0, 1.0]),
    ]
    forces, slip, loaded, wrong = support_reactions(
        rows, {"left_hand": "rung7", "left_foot": "rung2"}
    )
    np.testing.assert_array_equal(forces[2], [2.0, 4.0, 100.0])
    assert forces[0, 2] == -0.01 and not loaded[0]
    assert loaded[2] and slip[2] == 0.003
    assert wrong == [["rung3", "heel"], ["toe", "shoe"]]


@pytest.mark.parametrize(
    ("field", "replacement", "message"),
    [
        ("ctrl", np.zeros((2, 2)), "shape"),
        ("time", np.array([0.0, 0.03]), "20 ms"),
        ("moving", np.array([-1, 4]), "limb index"),
        ("qpos", np.array([[0.5], [0.0]]), "measured launch"),
    ],
)
def test_native_replay_rejects_incompatible_command_streams(
    field, replacement, message
):
    from types import SimpleNamespace

    from scripts.g1_o6_ascent_physics import validate

    env = SimpleNamespace(
        model=SimpleNamespace(nu=1, nq=1), data=SimpleNamespace(qpos=np.zeros(1))
    )
    stream = {
        "time": np.array([0.0, 0.02]),
        "ctrl": np.zeros((2, 1)),
        "qpos": np.zeros((2, 1)),
        "moving": np.array([-1, -1]),
        "phase": np.array(["hold", "hold"]),
        "support": np.tile([7, 7, 2, 2], (2, 1)),
        "grip": np.zeros((2, 2)),
    }
    stream[field] = replacement
    with pytest.raises(ValueError, match=message):
        validate(stream, env)
