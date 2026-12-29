"""Physical G6 five-point controller with persistent OPEN/GRIP requests."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from scripts.g1_o6_ascent_physics import observe
from teleopit.sim.g1_o6_support.ascent_launch import fixture
from teleopit.sim.g1_o6_support.grip_control import PersistentGrip
from teleopit.sim.g1_o6_support.hand_profiles import (
    CLOSE_REQUEST,
    FINGER_SLICES,
    HOLD_REQUEST,
    OPEN_REQUEST,
    SIDES,
    fit_hand_profiles,
)
from .g6_rewards import LadderRewards, collision_slots, native_substeps
from train_mimic.tasks.tracking.pose_bank.g6_validate import (
    load_g6,
    support_points,
    write_named_qpos,
)

ROOT = Path(__file__).resolve().parents[4]
ARCHIVE_POOL = ROOT / "train_mimic/data/g6/static_resets"
REFIT_PROFILE = "mjlab-5ms-symmetric-limbs"
STATIC_POOL = ROOT / "outputs/g6_poses/mjlab_resets"
CONTROL_DT = 0.02
EPISODE_SECONDS = 5.0
EPISODE_STEPS = round(EPISODE_SECONDS / CONTROL_DT)
ACTION_DIM = 31  # 29 body commands and two planner channels
BODY_DIM = 29
TRACK_TOLERANCE_M = 0.03
SETTLE_STEPS = 5
POINT_NAMES = ("left_hand", "right_hand", "left_foot", "right_foot", "head")
SITE_NAMES = (
    "left_o6_palm_frame",
    "right_o6_palm_frame",
    "left_foot",
    "right_foot",
    "head_site",
)


def _head_site(model, data) -> np.ndarray:
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "head_site") >= 0:
        return np.array(data.site("head_site").xpos, dtype=float)
    torso = data.body("torso_link")
    rotation = np.array(torso.xmat, dtype=float).reshape(3, 3)
    return np.array(torso.xpos, dtype=float) + rotation @ np.array([0.0, 0.0, 0.43])


def five_points(model, data) -> np.ndarray:
    points = []
    for name in SITE_NAMES:
        if name == "head_site":
            points.append(_head_site(model, data))
        else:
            points.append(np.array(data.site(name).xpos, dtype=float))
    return np.stack(points)


def load_static_poses(directory: Path | None = None) -> list[dict]:
    folder = Path(directory) if directory is not None else STATIC_POOL
    poses = []
    local = folder / "manifest.json"
    # Skip local fits validated against the previous limb collision meshes.
    if directory is None and (not local.exists() or
            json.loads(local.read_text()).get("profile") in {
                "mjlab-5ms-fixed-5s", "mjlab-5ms-static-and-transitional"}):
        folder = ROOT / "train_mimic/data/g6/mjlab_resets"
    if not folder.is_dir():
        return poses
    manifest = folder / "manifest.json"
    if not manifest.exists():
        return []
    metadata = json.loads(manifest.read_text())
    if directory is None and metadata.get("profile") != REFIT_PROFILE:
        raise ValueError(f"Refit static poses for mjlab before loading {manifest}")
    names = metadata["poses"]
    if directory is None and (len(set(names)) != len(names) or metadata["count"] != len(names)):
        raise ValueError(f"Inconsistent reset manifest {manifest}")
    expected = str(fixture()["scene_sha256"])
    for name in sorted(names):
        pose = json.loads((folder / name).read_text())
        if directory is None and not pose.get("nominal_hold"):
            raise ValueError(f"Unfitted reset in mjlab pool: {name}")
        if pose["scene_sha256"] != expected:
            raise ValueError(f"Scene mismatch for {name}")
        poses.append(pose)
    return poses


class G6ClimbEnv:
    """One floating G6 robot with five targets and two persistent grip requests."""

    def __init__(self, *, episode_length_s: float = EPISODE_SECONDS, template=None, independent_model=False, archive=False) -> None:
        if template is None:
            if archive:
                self.env, self.residual, self.profiles = load_g6()
            else:
                from types import SimpleNamespace
                from ..config.g6 import playback_model
                model = playback_model()
                data = mujoco.MjData(model)
                launch = fixture()
                data.qpos[:] = launch["launch_qpos"]
                data.qvel[:] = launch["launch_qvel"]
                data.ctrl[:] = launch["launch_ctrl"]
                mujoco.mj_forward(model, data)
                self.env = SimpleNamespace(model=model, data=data)
                self.residual, self.profiles = {}, fit_hand_profiles()
        else:
            from types import SimpleNamespace
            from copy import copy
            model = copy(template.model) if independent_model else template.model
            data = mujoco.MjData(model)
            data.qpos[:] = template.launch_qpos
            data.qvel[:] = template.launch_qvel
            data.ctrl[:] = template.launch_ctrl
            mujoco.mj_forward(model, data)
            self.env = SimpleNamespace(model=model, data=data)
            self.residual, self.profiles = template.residual, template.profiles
        self.model = self.env.model
        self.data = self.env.data
        from .g6_policy import body_mapping
        self.offset, self.scale = body_mapping(self.model)
        self.legacy_actions = False
        # The recording doubled/tripled stance stiffness. Preserve the reset
        # torque for manual holds with the nominal G1 servos used by the policy.
        source = fixture()
        ids = self.stance_ids = source["stance_ids"]
        self.stance_q = self.model.jnt_qposadr[self.model.actuator_trnid[ids, 0]]
        self.stance_ratio = source["gain_ratio"] if not archive else np.ones(len(ids))
        self.stance_v = self.model.jnt_dofadr[self.model.actuator_trnid[ids, 0]]
        self.manual_damping = ((np.sqrt(self.stance_ratio) - 1)
                               * self.model.actuator_biasprm[ids, 2]
                               / self.model.actuator_gainprm[ids, 0])
        self.substeps = round(CONTROL_DT / self.model.opt.timestep)
        self.floor_id = self.model.geom("floor").id
        self.rewards = LadderRewards(self.model, 1, "cpu", CONTROL_DT, torch.float64)
        self.collision_slots = collision_slots(self.model)
        self.launch_qpos = self.data.qpos.copy()
        self.launch_qvel = self.data.qvel.copy()
        self.launch_ctrl = self.data.ctrl.copy()
        self.finger_qpos = {
            side: self.model.jnt_qposadr[self.model.actuator_trnid[sl, 0]]
            for side, sl in FINGER_SLICES.items()
        }
        self.episode_length_s = float(episode_length_s)
        self.static_poses = load_static_poses(ARCHIVE_POOL if archive else None) if template is None else template.static_poses
        self.grip = PersistentGrip(self.profiles)
        self.targets = five_points(self.model, self.data)
        self.weights = np.ones(5)
        self.time_s = 0.0
        self.steps = 0
        self.contact_age = np.zeros(4)
        self.last_grasp = np.zeros(2, dtype=bool)
        self.requested_open = np.zeros(2, dtype=bool)
        self.release_cause = 0
        self.capture = 0.0
        self.hold_body = np.zeros(29)
        self.support_rungs = (7, 7, 2, 2)
        self.last_sample: dict | None = None
        self.sampler = None

    def _support_rungs(self) -> tuple[int, int, int, int]:
        return tuple(int(v) for v in self.support_rungs)

    def _observe_rungs(self) -> np.ndarray:
        return np.array(
            [rung if rung > 0 else 1 for rung in self._support_rungs()], dtype=int
        )

    def reset(
        self,
        pose: dict | None = None,
        *,
        seed_launch: bool = True,
        sample: dict | None = None,
    ) -> dict:
        if sample is not None:
            return self.reset_sample(sample)
        mujoco.mj_resetData(self.model, self.data)
        self.last_sample = None
        self.nominal_hold = bool(pose and pose.get("nominal_hold"))
        if pose is None and seed_launch:
            self.data.qpos[:] = self.launch_qpos
            self.data.qvel[:] = self.launch_qvel
            self.data.ctrl[:] = self.launch_ctrl
            self.support_rungs = (7, 7, 2, 2)
            grip = (CLOSE_REQUEST, CLOSE_REQUEST)
        elif pose is not None:
            write_named_qpos(
                self.model,
                self.data,
                pose["joint_pos"],
                pose["root_pos"],
                pose["root_rot"],
                pose.get("qvel"),
            )
            self.data.ctrl[:] = np.asarray(pose["ctrl"], dtype=float)
            self.support_rungs = tuple(
                -1 if int(v) <= 0 else int(v) for v in pose.get("actual_rungs_1based", (7, 7, 2, 2))
            )
            latched = pose.get("latched", (True, True))
            grip = tuple(CLOSE_REQUEST if flag else OPEN_REQUEST for flag in latched)
        else:
            raise ValueError("reset needs the launch stance, a pose, or a training sample")
        return self._finish_reset(grip_request=grip, targets=None, weights=None)

    def reset_sample(self, sample: dict) -> dict:
        mujoco.mj_resetData(self.model, self.data)
        self.last_sample = sample
        self.nominal_hold = bool((sample.get("pose") or {}).get("nominal_hold"))
        self.support_rungs = tuple(int(v) for v in sample["support"])
        if sample["stream"] == "random":
            pose = sample["pose"]
            write_named_qpos(
                self.model,
                self.data,
                pose["joint_pos"],
                pose["root_pos"],
                pose["root_rot"],
                pose.get("qvel"),
            )
            self.data.ctrl[:] = np.asarray(pose["ctrl"], dtype=float)
            # write_named_qpos already refreshed positions. Match direct pose reset.
            points = five_points(self.model, self.data)
            targets = points.copy()
            if "targets" in sample:
                targets = sample["targets"].copy()
                # A returning foot must be measured against its destination rung.
                self.support_rungs = tuple(max(a, b) for a, b in
                                           zip(self.support_rungs, sample["goal_support"]))
            else:
                targets[sample["swing"]] += sample["offset"]
            weights = np.asarray(sample["weights"], dtype=float)
        elif sample["stream"] == "demo":
            self.data.qpos[:] = np.asarray(sample["qpos"], dtype=float)
            self.data.qvel[:] = np.asarray(sample["qvel"], dtype=float)
            self.data.ctrl[:] = np.asarray(sample["ctrl"], dtype=float)
            mujoco.mj_forward(self.model, self.data)
            start_qpos = self.data.qpos.copy()
            start_qvel = self.data.qvel.copy()
            start_ctrl = self.data.ctrl.copy()
            self.data.qpos[:] = np.asarray(sample["end_qpos"], dtype=float)
            self.data.qvel[:] = np.asarray(sample["end_qvel"], dtype=float)
            mujoco.mj_forward(self.model, self.data)
            targets = five_points(self.model, self.data) + sample["target_noise"]
            weights = np.asarray(sample["weights"], dtype=float)
            self.data.qpos[:] = start_qpos
            self.data.qvel[:] = start_qvel
            self.data.ctrl[:] = start_ctrl
        else:
            raise ValueError(f"unknown training stream {sample['stream']!r}")
        grip = tuple(float(v) for v in sample["grip"])
        return self._finish_reset(grip_request=grip, targets=targets, weights=weights)

    def _finish_reset(self, *, grip_request, targets, weights) -> dict:
        mujoco.mj_forward(self.model, self.data)
        initial = []
        for value in grip_request:
            if float(value) < -0.33:
                initial.append(OPEN_REQUEST)
            else:
                initial.append(CLOSE_REQUEST)
        profiles = self.profiles
        if self.last_sample is None or self.last_sample["stream"] != "demo":
            # A same-rung regrasp must recover the validated starting grasp.
            # The demonstration close profile was fitted to a different rung.
            hands = {side: dict(hand) for side, hand in profiles["hands"].items()}
            for side, request in zip(SIDES, initial):
                if request == CLOSE_REQUEST:
                    hands[side]["close_traj"] = [self.data.ctrl[FINGER_SLICES[side]].copy()]
            profiles = {**profiles, "hands": hands}
        elif self.last_sample.get("mirrored"):
            # Phase lengths and servo trajectories differ between hands.
            hands = profiles["hands"]
            profiles = {**profiles, "hands": {"left": hands["right"], "right": hands["left"]}}
        self.grip = PersistentGrip(profiles, initial=tuple(initial))
        self.grip.sync(self.data.ctrl)
        self.grip.hold()
        if self.last_sample is not None and self.last_sample["stream"] == "demo":
            self._advance_demo(0)
        points = five_points(self.model, self.data)
        self.targets = points.copy() if targets is None else np.asarray(targets, dtype=float)
        self.weights = np.ones(5) if weights is None else np.asarray(weights, dtype=float)
        self.time_s = 0.0
        self.steps = 0
        self.contact_age[:] = 0.0
        self.last_grasp[:] = False
        self.requested_open[:] = False
        self.release_cause = 0
        self.capture = 0.0
        # Settled joint angles differ from the commands supporting the pose.
        self.reset_body = self.data.ctrl[:BODY_DIM].copy()
        self.hold_body = self.reset_body.copy()
        q = self.hold_q = self.data.qpos[self.stance_q]
        if not self.nominal_hold:
            self.hold_body[self.stance_ids] = q + (self.hold_body[self.stance_ids] - q) * self.stance_ratio
        self.rewards.reset(0)
        self.settled_steps = 0
        self.requested_open[:] = [self.grip.request[side] == OPEN_REQUEST for side in SIDES]
        obs = self.observe()
        self.initial_grasp = obs["grasp"].copy()
        return obs

    def _advance_demo(self, step):
        sample = self.last_sample
        if sample is None or sample["stream"] != "demo":
            return
        self.support_rungs = tuple(sample["rung_sequence"][step])
        for i, side in enumerate(SIDES):
            mode = sample["mode_sequence"][step][i]
            if mode == "approach":
                if self.grip.mode[side] != mode:
                    self.grip.begin_approach(side)
            elif mode != self.grip.mode[side]:
                self.grip.set_request(side, {"open": OPEN_REQUEST, "close": CLOSE_REQUEST,
                                             "hold": HOLD_REQUEST}[mode])
            # Pin the servo target too when the clip ends mid-profile.
            self.grip.progress[side] = int(sample["progress_sequence"][step, i])

    def set_targets(self, targets: np.ndarray, weights: np.ndarray | None = None) -> None:
        self.settled_steps = 0
        self.targets = np.asarray(targets, dtype=float).reshape(5, 3)
        if weights is not None:
            self.weights = np.asarray(weights, dtype=float).reshape(5)

    def observe(self) -> dict:
        points = five_points(self.model, self.data)
        measured, unintended, _rows = observe(self.env, self._observe_rungs())
        aperture = []
        for side in SIDES:
            aperture.append(float(np.max(np.abs(self.data.qpos[self.finger_qpos[side]]))))
        return {
            "qpos": self.data.qpos.copy(),
            "qvel": self.data.qvel.copy(),
            "points": points,
            "targets": self.targets.copy(),
            "weights": self.weights.copy(),
            "grip_request": np.array(
                [self.grip.request[side] for side in SIDES], dtype=float
            ),
            "aperture": np.asarray(aperture, dtype=float),
            "grasp": measured["grasp"].astype(bool),
            "loaded": measured["loaded"].astype(bool),
            "unintended": len(unintended),
            "time_s": self.time_s,
        }

    def _decode_grip(self, value: float) -> float:
        request = float(np.clip(value, -1.0, 1.0))
        if request > 0.33:
            return CLOSE_REQUEST
        if request < -0.33:
            return OPEN_REQUEST
        return HOLD_REQUEST

    def step(self, action: np.ndarray, *, raw_action=None) -> tuple[dict, float, bool, dict]:
        action = np.asarray(action, dtype=float).reshape(ACTION_DIM)
        body = action[:29]
        grips = [self._decode_grip(action[29]), self._decode_grip(action[30])]
        ctrl = self.data.ctrl.copy()
        ctrl[:29] = body
        # Manual grip testing holds the launch stance. Reproduce the archive's
        # stance impedance in the hold command only, never in policy actions.
        if (not self.nominal_hold and raw_action is None and self.last_sample is None
                and np.array_equal(body[self.stance_ids], self.hold_body[self.stance_ids])):
            ctrl[self.stance_ids] += (
                (self.stance_ratio - 1) * (self.hold_q - self.data.qpos[self.stance_q])
                + self.manual_damping * self.data.qvel[self.stance_v]
            )
        for side, request in zip(SIDES, grips):
            # Zero from a manual action means no change to the current profile.
            if request != HOLD_REQUEST and request != self.grip.request[side]:
                self.grip.set_request(side, request)
            self.requested_open[SIDES.index(side)] = self.grip.request[side] == OPEN_REQUEST
        ctrl = self.grip.apply(ctrl, CONTROL_DT)
        self.data.ctrl[:] = ctrl
        collisions = native_substeps(self.model, self.data, self.collision_slots, self.substeps)
        # mjlab scores the final substep acceleration before the forward refresh.
        qacc = self.data.qacc.copy()
        mujoco.mj_forward(self.model, self.data)
        self.steps += 1
        self.time_s = self.steps * CONTROL_DT
        demo = self.last_sample is not None and self.last_sample["stream"] == "demo"
        opening_during_step = self.requested_open.copy()
        if demo:
            last_frame = len(self.last_sample["rung_sequence"]) - 1
            self._advance_demo(min(self.steps, last_frame))
        self.requested_open[:] = [self.grip.request[side] == OPEN_REQUEST for side in SIDES]
        obs = self.observe()
        grasp = obs["grasp"]
        loaded = obs["loaded"]
        for index in range(4):
            self.contact_age[index] = self.contact_age[index] + CONTROL_DT if loaded[index] else 0.0
        lost = []
        for index, side in enumerate(SIDES):
            previous = self.initial_grasp if self.steps == 1 else self.last_grasp
            if previous[index] and not grasp[index] and not opening_during_step[index]:
                lost.append(side)
        self.last_grasp = grasp.copy()
        distances = np.linalg.norm(obs["points"] - self.targets, axis=1)
        capture = bool(grasp[0] and grasp[1] and loaded[0] and loaded[1])
        self.capture = 1.0 if capture else 0.0
        if lost:
            self.release_cause = 1
        ground = bool(np.any(self.data.contact.geom == self.floor_id))
        timeout = self.time_s + 1e-9 >= self.episode_length_s
        done = bool(ground or timeout)
        if ground:
            self.release_cause = 2
        support = self.last_sample["support_sequence"][min(self.steps, last_frame)] if demo else self.support_rungs
        if self.last_sample and not demo:
            support = self.last_sample.get("goal_support", support)
        required = (np.asarray(support) > 0)
        required_hands = required[:2] & ~self.requested_open
        if raw_action is None:
            # Manual playback supplies body commands instead of policy logits.
            if self.legacy_actions:
                residual = (body - self.reset_body) / .12
                raw_action = np.arctanh(residual.clip(-1 + 1e-12, 1 - 1e-12))
            else:
                raw_action = (body - self.offset) / self.scale
        inputs = (obs["points"], self.targets, self.weights, required_hands, grasp,
                  ground, np.asarray(raw_action)[:29], self.data.qpos, qacc, float(collisions))
        terms = self.rewards.compute(*(torch.as_tensor(v).unsqueeze(0) for v in inputs))
        reward_terms = {name: value.item() for name, value in terms.items()}
        reward = sum(reward_terms.values())
        info = {
            "reward_terms": reward_terms,
            "capture": self.capture,
            "release_cause": self.release_cause,
            "ground_contact": ground,
            "timeout": timeout,
            "requested_open": self.requested_open.copy(),
            "lost_grasp": lost,
            "slip_proxy": distances[:4].tolist(),
            "success": False,
        }
        tracked = bool(np.all(distances[self.weights > 0] <= TRACK_TOLERANCE_M))
        # A demo can end mid-close before the recorded load changes. Require
        # a measured grasp for closed hands, even then. Free hand requests
        # override reset-time support during manual playback.
        expected = required.copy()
        expected[:2] = ~self.requested_open
        if self.last_sample and not demo and "goal_support" not in self.last_sample:
            swing = self.last_sample["swing"]
            if swing in (2, 3) and self.last_sample["offset"][2] > TRACK_TOLERANCE_M:
                expected[swing] = False
        supported = np.array_equal(loaded, expected) and np.array_equal(grasp, expected[:2])
        valid = (tracked and supported
                 and not ground and not obs["unintended"])
        self.settled_steps = self.settled_steps + 1 if valid else 0
        info["success"] = bool(timeout and self.settled_steps >= SETTLE_STEPS)
        info["tracked"] = tracked
        info["supported"] = supported
        return obs, float(reward), done, info

    def hold_action(self) -> np.ndarray:
        action = np.zeros(ACTION_DIM)
        action[:29] = self.hold_body
        action[29:] = HOLD_REQUEST
        return action
