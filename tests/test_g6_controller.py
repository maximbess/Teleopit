"""Physical G6 controller: opening, capture, timeout, reset and stale state."""

from __future__ import annotations

import numpy as np

from teleopit.sim.g1_o6_support.hand_profiles import HOLD_REQUEST, OPEN_REQUEST
from train_mimic.tasks.tracking.mdp.g6_controller import ACTION_DIM, G6ClimbEnv
from train_mimic.tasks.tracking.mdp.g6_windows import build_native_windows


def test_native_windows_keep_fingers_velocities_and_grip_events() -> None:
    windows = build_native_windows()
    assert windows["qpos"].shape[1] == 58
    assert windows["qvel"].shape[1] == 57
    assert windows["ctrl"].shape[1] == 41
    assert windows["grip"].shape[1] == 2
    assert windows["window_start"].size >= 8
    assert np.any(windows["grip_events"] != 0)
    starts = windows["window_start"]
    ends = windows["window_end"]
    assert np.all(ends - starts == windows["window"])
    if len(starts) > 1:
        assert np.all(starts[1:] >= ends[:-1] + windows["margin"])


def test_requested_opening_is_allowed_and_failed_grasp_is_not_success() -> None:
    env = G6ClimbEnv(episode_length_s=2.0)
    env.reset()
    hold = env.hold_action()
    obs, _reward, _done, info = env.step(hold)
    assert obs["grasp"].tolist() == [True, True]
    assert info["success"] is False

    open_right = env.hold_action()
    open_right[30] = OPEN_REQUEST
    opened = False
    for _ in range(60):
        obs, reward, done, info = env.step(open_right)
        if not obs["grasp"][1]:
            opened = True
            break
        assert info["lost_grasp"] == []
        assert reward != 0.0 or done
    assert opened
    assert info["requested_open"][1]
    assert "right" not in info["lost_grasp"]

    env.reset()
    retract = env.hold_action()
    retract[30] = OPEN_REQUEST
    for _ in range(40):
        env.step(retract)
    close_air = env.hold_action()
    close_air[22] = float(env.data.qpos[env.model.joint("right_shoulder_pitch_joint").qposadr[0]]) - 0.4
    # Retract while open. Closing during retraction can recapture the rung.
    close_air[30] = OPEN_REQUEST
    for _ in range(15):
        obs, _, _, _ = env.step(close_air)
    assert not obs["grasp"][1]
    close_air[30] = 1.0
    for _ in range(40):
        obs, _reward, _done, info = env.step(close_air)
    assert not (obs["grasp"][1] and obs["loaded"][1])
    assert info["capture"] == 0.0
    assert info["success"] is False
    env.episode_length_s = env.time_s
    _obs, _reward, done, info = env.step(close_air)
    assert done
    assert info["timeout"]
    assert info["capture"] == 0.0
    assert info["success"] is False


def test_timeout_ground_contact_and_reset_clear_stale_grasp_state() -> None:
    env = G6ClimbEnv(episode_length_s=0.10)
    env.reset()
    hold = env.hold_action()
    done = False
    info = {}
    for _ in range(8):
        _obs, _reward, done, info = env.step(hold)
        if done:
            break
    assert done
    assert info["timeout"]
    assert info["capture"] == 1.0
    assert info["success"] is True

    env.reset()
    env.last_grasp[:] = True
    env.contact_age[:] = 1.5
    env.release_cause = 1
    env.reset()
    assert env.last_grasp.tolist() == [False, False]
    assert env.contact_age.tolist() == [0.0, 0.0, 0.0, 0.0]
    assert env.release_cause == 0
    assert env.time_s == 0.0

    env.data.qpos[2] = 0.20
    mujoco_forward = __import__("mujoco").mj_forward
    mujoco_forward(env.model, env.data)
    _obs, reward, done, info = env.step(env.hold_action())
    assert done
    assert info["ground_contact"]
    assert info["reward_terms"]["target_pos"] == 0.0
    assert info["reward_terms"]["target_gain"] == 0.0
    assert reward == sum(info["reward_terms"].values()) <= 0.0
    assert info["success"] is False


def test_head_point_follows_torso_frame() -> None:
    env = G6ClimbEnv()
    obs = env.reset()
    head = obs["points"][4]
    torso = env.data.body("torso_link")
    expected = torso.xpos + torso.xmat.reshape(3, 3) @ [0.0, 0.0, 0.43]
    assert np.allclose(head, expected, atol=1e-6)
    head_geoms = [
        env.data.geom_xpos[index]
        for index in range(env.model.ngeom)
        if "head" in (env.model.geom(index).name or "")
    ]
    assert head_geoms
    assert float(np.linalg.norm(head - np.mean(head_geoms, axis=0))) < 0.12


def test_static_pool_reset_and_action_layout() -> None:
    env = G6ClimbEnv()
    assert ACTION_DIM == 31
    obs = env.reset()
    assert obs["grip_request"].tolist() == [1.0, 1.0]
    if env.static_poses:
        pose = env.static_poses[0]
        obs = env.reset(pose, seed_launch=False)
        assert obs["points"].shape == (5, 3)
        hold = env.hold_action()
        hold[29:] = HOLD_REQUEST
        env.step(hold)
        if len(env.static_poses) > 1:
            other = env.static_poses[1]
            env.reset(other, seed_launch=False)
            assert env.contact_age.tolist() == [0.0, 0.0, 0.0, 0.0]


def test_timeout_with_missed_goal_is_not_success():
    env = G6ClimbEnv(episode_length_s=0.2)
    obs = env.reset()
    goal = obs["points"].copy()
    goal[2, 2] += 1.0
    env.set_targets(goal)
    for _ in range(10):
        _, _, done, info = env.step(env.hold_action())
    assert done and info["capture"]
    assert not info["tracked"] and not info["success"]


def test_archived_static_bank_holds_saved_actuator_commands():
    env = G6ClimbEnv(episode_length_s=2, archive=True)
    assert env.static_poses
    for pose in env.static_poses:
        env.reset(pose)
        assert env.data.time == 0
        hold = env.hold_action()
        np.testing.assert_allclose(hold[:29], pose["ctrl"][:29])
        for _ in range(100):
            obs, _, done, info = env.step(hold)
            assert not info["ground_contact"], pose["name"]
        assert done and info["supported"], pose["name"]
        np.testing.assert_array_equal(obs["grasp"], pose["latched"])


def test_single_open_request_persists_until_close():
    env = G6ClimbEnv()
    env.reset()
    action = env.hold_action()
    action[30] = OPEN_REQUEST
    env.step(action)
    for _ in range(40):
        obs, _, _, info = env.step(env.hold_action())
        assert info["requested_open"][1] and "right" not in info["lost_grasp"]
        # The commanded right hand is exempt. The supporting left hand can slip.
        expected = 0.0 if obs["grasp"][0] else -0.02
        np.testing.assert_allclose(info["reward_terms"]["latch_break"], expected)
    assert not obs["grasp"][1]


def test_manual_open_and_regrip_same_rung_both_hands():
    env = G6ClimbEnv(episode_length_s=6)
    for hand in (0, 1):
        env.reset()
        action = env.hold_action()
        for tick in range(215):
            action[29 + hand] = -1 if tick == 0 else (1 if tick == 65 else 0)
            obs, _, _, info = env.step(action)
            assert not info["ground_contact"]
            if tick == 64:
                assert not obs["grasp"][hand]
        assert all(obs["grasp"]) and all(obs["loaded"])


def test_refitted_bank_holds_without_stance_compensation():
    from train_mimic.tasks.tracking.pose_bank.g6_validate import SLIP_M, control_substeps

    env = G6ClimbEnv()
    assert control_substeps(env.model) == 4
    assert env.static_poses
    signatures = set()
    assert sum(p["validation_s"] == 5 for p in env.static_poses) == 11
    assert sum(p["validation_s"] == .3 for p in env.static_poses) == 12
    assert sum(p["actual_rungs_1based"][3] < 0 for p in env.static_poses) == 6
    from train_mimic.tasks.tracking.mdp.g6_sample import mirror_poses
    poses = env.static_poses + mirror_poses(env.static_poses)
    for pose in poses:
        initial = env.reset(pose)
        signatures.add(tuple(env.data.qpos.round(6)))
        active = np.array(pose["actual_rungs_1based"]) > 0
        origin = initial["points"][:4][active]
        action = env.hold_action()
        ticks = round(pose["validation_s"] / .02)
        np.testing.assert_array_equal(initial["loaded"], active)
        np.testing.assert_array_equal(initial["grasp"], pose["latched"])
        assert not initial["unintended"]
        for tick in range(1, ticks + 1):
            obs, _, done, info = env.step(action)
            np.testing.assert_allclose(env.data.ctrl, pose["ctrl"], atol=1e-10)
            assert not info["ground_contact"]
            assert done == (tick == 250)
            drift = np.linalg.norm(obs["points"][:4][active] - origin, axis=1)
            assert drift.max() <= SLIP_M, pose["source"]
            if tick in (100, ticks):
                np.testing.assert_array_equal(obs["grasp"], pose["latched"])
                np.testing.assert_array_equal(obs["loaded"], active)
                assert not obs["unintended"]
    assert len(signatures) == len(poses)
