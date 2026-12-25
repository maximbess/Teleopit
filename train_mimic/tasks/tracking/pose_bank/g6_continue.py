"""Physical G6 pose continuations from the verified launch stance."""

from __future__ import annotations

import mujoco
import numpy as np

from scripts.g1_o6_ascent_physics import load_stream
from scripts.g6_replay_ascent import prepare_with_archive_launch
from teleopit.sim.g1_o6_support.ascent_launch import DEFAULT_FIXTURE
from teleopit.sim.g1_o6_support.hand_profiles import DEFAULT_COMMANDS, FINGER_SLICES
from train_mimic.tasks.tracking.pose_bank.g6_validate import (
    control_substeps,
    named_qpos,
    named_qvel,
    restore_and_hold,
)

LAUNCH_SUPPORTS = (7, 7, 2, 2)
RIGHT_FOOT_LIFT_FRAME = 295
LEFT_FOOT_LIFT_FRAME = 888
STAGGER_FEET_FRAME = 850
FOUR_SUPPORT_FRAME = 1200
RIGHT_HAND_FREE_FRAME = 1388
LEFT_HAND_FREE_FRAME = 1754
UPPER_STANCE_FRAME = 2114
LEFT_CROSS_PALM_Y = 0.05
RIGHT_CROSS_PALM_Y = -0.05
LIFTED_FOOT_DZ = 0.020


class LivePose:
    """Drive the floating G6 robot by slewing actuator commands."""

    def __init__(self, fitter) -> None:
        self.fitter = fitter
        self.model = fitter.model
        self.data = fitter.data
        self.names = [self.model.actuator(i).name for i in range(29)]

    def step(self, count: int = 1) -> None:
        for _ in range(count):
            mujoco.mj_step(self.model, self.data, nstep=control_substeps(self.model))
            mujoco.mj_forward(self.model, self.data)

    def reset_launch(self) -> None:
        self.fitter.reset_launch()
        self.data.ctrl[:] = self.fitter.launch_ctrl
        self.step(15)

    def snapshot_state(self):
        saved = mujoco.MjData(self.model)
        mujoco.mj_copyData(saved, self.model, self.data)
        return saved

    def restore_state(self, saved) -> None:
        mujoco.mj_copyData(self.data, self.model, saved)

    def slew_fingers(self, side: str, goal, steps: int = 45) -> None:
        start = self.data.ctrl[FINGER_SLICES[side]].copy()
        body = self.data.ctrl.copy()
        goal = np.asarray(goal, dtype=float)
        for index in range(steps):
            alpha = (index + 1) / steps
            self.data.ctrl[:] = body
            self.data.ctrl[FINGER_SLICES[side]] = (1.0 - alpha) * start + alpha * goal
            self.step()

    def slew_joint(self, name: str, qpos: float, steps: int = 35) -> None:
        index = self.names.index(name)
        start = float(self.data.ctrl[index])
        goal = float(qpos) + float(self.fitter.preload[index])
        body = self.data.ctrl.copy()
        for step in range(steps):
            alpha = (step + 1) / steps
            self.data.ctrl[:] = body
            self.data.ctrl[index] = (1.0 - alpha) * start + alpha * goal
            self.step()
        self.data.ctrl[index] = goal

    def track_palm(self, side: str, target, steps: int, finger=None) -> None:
        joints = self.fitter.arm_joints(side)
        target = np.asarray(target, dtype=float)
        site = f"{side}_o6_palm_frame"
        for _ in range(steps):
            live = self.snapshot_state()
            self.fitter.ik([(site, target)], joints, steps=14)
            solved = {
                name: float(self.data.qpos[self.fitter.qpos_of[name]]) for name in joints
            }
            self.restore_state(live)
            command = self.data.ctrl.copy()
            for name in joints:
                command[self.names.index(name)] = (
                    solved[name] + self.fitter.preload[self.names.index(name)]
                )
            if finger is not None:
                command[FINGER_SLICES[side]] = finger
            self.data.ctrl[:] = command
            self.step()

    def snapshot_pose(self, spec: dict, rungs, latched) -> dict:
        return {
            "name": spec["intent"],
            "source": spec["source"],
            "root_pos": [float(v) for v in self.data.qpos[:3]],
            "root_rot": [float(v) for v in self.data.qpos[3:7]],
            "joint_pos": named_qpos(self.model, self.data),
            "qvel": named_qvel(self.model, self.data),
            "ctrl": [float(v) for v in self.data.ctrl],
            "latched": [bool(latched[0]), bool(latched[1])],
            "candidate_rungs_1based": [int(v) for v in spec["rungs_1based"]],
            "actual_rungs_1based": [int(v) for v in rungs],
            "scene_sha256": "c4b50161e27f5d778c53cfa639e679152095bee61b8be9a3beb256ae7799e09a",
            "close_s": 0.0,
        }


def replay_native(live: LivePose, frame: int) -> None:
    stream = load_stream(DEFAULT_FIXTURE, DEFAULT_COMMANDS)
    env, _residual = prepare_with_archive_launch()
    for index in range(frame + 1):
        env.data.ctrl[:] = stream["ctrl"][index]
        mujoco.mj_step(env.model, env.data, nstep=control_substeps(env.model))
        mujoco.mj_forward(env.model, env.data)
    live.data.qpos[:] = env.data.qpos
    live.data.qvel[:] = 0.0
    live.data.ctrl[:] = env.data.ctrl
    mujoco.mj_forward(live.model, live.data)
    live.step(10)


def _palm_y(live: LivePose) -> tuple[float, float]:
    return (
        float(live.fitter.site("left_o6_palm_frame")[1]),
        float(live.fitter.site("right_o6_palm_frame")[1]),
    )


def intent_reasons(live: LivePose, spec: dict, rungs) -> list[str]:
    reasons = []
    intent = spec["intent"]
    left_y, right_y = _palm_y(live)
    left_cross = (
        "left_hand_right_side" in intent
        or "left_hand_latched_on_the_right_side" in intent
        or ("both_hands" in intent and spec.get("crossed") and "one_side_cross" not in intent)
        or intent.startswith("arms_crossed_both_hands")
    )
    right_cross = "right_hand_left_side" in intent or (
        "one_side_cross" in intent and "right_hand_left_side" in intent
    )
    if left_cross and rungs[0] > 0 and left_y > LEFT_CROSS_PALM_Y:
        reasons.append(f"left palm y {left_y:.3f} is not on the right side")
    if right_cross and rungs[1] > 0 and right_y < RIGHT_CROSS_PALM_Y:
        reasons.append(f"right palm y {right_y:.3f} is not on the left side")
    left_foot = live.fitter.site("left_foot")
    right_foot = live.fitter.site("right_foot")
    if rungs[2] < 0 <= rungs[3] and float(left_foot[2] - right_foot[2]) < LIFTED_FOOT_DZ:
        reasons.append("left foot is not lifted clear of the planted foot")
    if rungs[3] < 0 <= rungs[2] and float(right_foot[2] - left_foot[2]) < LIFTED_FOOT_DZ:
        reasons.append("right foot is not lifted clear of the planted foot")
    candidate = spec["rungs_1based"]
    if candidate[0] > 0 and candidate[1] > 0 and candidate[0] != candidate[1]:
        if rungs[0] - rungs[1] != candidate[0] - candidate[1]:
            reasons.append("hand supports are not staggered")
    if candidate[2] > 0 and candidate[3] > 0 and candidate[2] != candidate[3]:
        if rungs[2] - rungs[3] != candidate[2] - candidate[3]:
            reasons.append("foot supports are not staggered")
    waist_yaw = float(live.data.qpos[live.fitter.qpos_of["waist_yaw_joint"]])
    waist_pitch = float(live.data.qpos[live.fitter.qpos_of["waist_pitch_joint"]])
    if "chest_turned_left" in intent or "turned_toward_left" in intent:
        if waist_yaw < 0.08:
            reasons.append(f"waist yaw {waist_yaw:.3f} is not turned left")
    if "chest_turned_right" in intent or "turned_toward_right" in intent:
        if waist_yaw > -0.08:
            reasons.append(f"waist yaw {waist_yaw:.3f} is not turned right")
    if "upright" in intent and waist_pitch > 0.40:
        reasons.append(f"waist pitch {waist_pitch:.3f} is not upright")
    return reasons


def _accept(live: LivePose, spec: dict, rungs, latched, attempts: list, label: str) -> bool:
    snapshot = live.snapshot_pose(spec, rungs, latched)
    report = restore_and_hold(
        live.fitter.env,
        snapshot,
        live.fitter.profiles,
        rungs_1based=tuple(rungs),
        latched=tuple(latched),
    )
    extra = intent_reasons(live, spec, rungs)
    reasons = list(report["reasons"]) + extra
    ok = bool(report["ok"]) and not extra
    record = {
        "mapping": list(rungs),
        "attempt": label,
        "ok": ok,
        "reasons": reasons,
        "snapshot": snapshot,
        "hold": {**report, "ok": ok, "reasons": reasons},
        "restore_ok": bool(report["ok"]),
        "restore_reasons": report["reasons"],
        "left_palm_y": _palm_y(live)[0],
        "right_palm_y": _palm_y(live)[1],
    }
    attempts.append(record)
    return ok


def continue_seed(live: LivePose, spec: dict, attempts: list) -> bool:
    live.reset_launch()
    return _accept(live, spec, LAUNCH_SUPPORTS, (True, True), attempts, "launch")


def continue_native(live: LivePose, spec: dict, attempts: list, frame: int, rungs, latched, label: str) -> bool:
    replay_native(live, frame)
    return _accept(live, spec, rungs, latched, attempts, label)


def continue_free_hand(live: LivePose, spec: dict, attempts: list) -> bool:
    rungs = list(spec["rungs_1based"])
    free_sides = []
    if rungs[0] < 0:
        free_sides.append("left")
    if rungs[1] < 0:
        free_sides.append("right")
    if not free_sides:
        free_sides = ["right"]
    for side in free_sides:
        live.reset_launch()
        opened = np.asarray(live.fitter.profiles["hands"][side]["open"], dtype=float)
        live.slew_fingers(side, opened, steps=40)
        palm = live.fitter.site(f"{side}_o6_palm_frame").copy()
        live.track_palm(side, palm + np.array([-0.10, 0.0, 0.06]), 80, finger=opened)
        actual = [7, 7, 2, 2]
        latched = [True, True]
        if side == "left":
            actual[0] = -1
            latched[0] = False
        else:
            actual[1] = -1
            latched[1] = False
        if _accept(live, spec, tuple(actual), tuple(latched), attempts, f"free_{side}"):
            return True
    return False


def continue_lifted_foot(live: LivePose, spec: dict, attempts: list) -> bool:
    if spec["rungs_1based"][2] < 0 <= spec["rungs_1based"][3]:
        if continue_native(
            live, spec, attempts, LEFT_FOOT_LIFT_FRAME, (7, 7, -1, 3), (True, True), "native_frame_888"
        ):
            return True
        replay_native(live, STAGGER_FEET_FRAME)
        live.slew_joint("left_knee_joint", 0.18, steps=40)
        live.slew_joint("left_hip_pitch_joint", -0.18, steps=40)
        live.step(15)
        return _accept(live, spec, (7, 7, -1, 3), (True, True), attempts, "stagger_then_left_lift")
    return continue_native(
        live, spec, attempts, RIGHT_FOOT_LIFT_FRAME, (7, 7, 2, -1), (True, True), "native_frame_295"
    )


def continue_hands_free(live: LivePose, spec: dict, attempts: list) -> bool:
    live.reset_launch()
    live.slew_joint("waist_pitch_joint", 0.47, steps=20)
    live.slew_joint("left_hip_pitch_joint", -0.15, steps=25)
    live.slew_joint("right_hip_pitch_joint", -0.15, steps=25)
    live.slew_joint("left_ankle_pitch_joint", 0.05, steps=18)
    live.slew_joint("right_ankle_pitch_joint", 0.05, steps=18)
    live.slew_fingers("left", live.fitter.profiles["hands"]["left"]["open"], steps=35)
    live.slew_fingers("right", live.fitter.profiles["hands"]["right"]["open"], steps=35)
    live.step(15)
    live.slew_joint(
        "left_shoulder_roll_joint",
        float(live.data.qpos[live.fitter.qpos_of["left_shoulder_roll_joint"]]) + 0.12,
        steps=28,
    )
    live.slew_joint(
        "right_shoulder_roll_joint",
        float(live.data.qpos[live.fitter.qpos_of["right_shoulder_roll_joint"]]) - 0.12,
        steps=28,
    )
    live.step(30)
    if spec.get("lifted_foot"):
        live.slew_joint("right_hip_pitch_joint", -0.28, steps=30)
        live.slew_joint("right_knee_joint", 0.45, steps=28)
        live.step(12)
        rungs = (-1, -1, 2, -1) if spec["rungs_1based"][3] < 0 else (-1, -1, -1, 2)
        return _accept(live, spec, rungs, (False, False), attempts, "hands_free_lift")
    return _accept(live, spec, (-1, -1, 2, 2), (False, False), attempts, "hands_free")


def continue_crossed(live: LivePose, spec: dict, attempts: list) -> bool:
    live.reset_launch()
    opened = np.asarray(live.fitter.profiles["hands"]["left"]["open"], dtype=float)
    live.slew_fingers("left", opened, steps=35)
    live.slew_joint("left_shoulder_roll_joint", -0.12, steps=40)
    live.slew_joint("left_shoulder_yaw_joint", 0.40, steps=28)
    live.slew_joint("left_shoulder_pitch_joint", -2.28, steps=22)
    live.step(8)
    live.slew_joint("left_wrist_roll_joint", 0.58, steps=14)
    live.slew_joint("left_wrist_pitch_joint", 0.25, steps=14)
    live.slew_joint("left_wrist_yaw_joint", 0.70, steps=14)
    live.step(5)
    live.slew_joint("left_shoulder_pitch_joint", -2.34, steps=12)
    live.slew_joint("left_elbow_joint", 0.70, steps=12)
    live.step(6)
    live.slew_fingers("left", live.fitter.profiles["hands"]["left"]["approach"], steps=22)
    live.slew_fingers("left", live.fitter.profiles["hands"]["left"]["close"], steps=28)
    live.slew_fingers("left", live.fitter.profiles["hands"]["left"]["hold"], steps=18)
    live.step(12)
    if spec["rungs_1based"][1] < 0:
        opened_r = np.asarray(live.fitter.profiles["hands"]["right"]["open"], dtype=float)
        live.slew_fingers("right", opened_r, steps=40)
        palm = live.fitter.site("right_o6_palm_frame").copy()
        live.track_palm("right", palm + np.array([-0.10, 0.0, 0.06]), 80, finger=opened_r)
        return _accept(live, spec, (7, -1, 2, 2), (True, False), attempts, "crossed_left_free_right")
    if spec.get("lifted_foot"):
        live.slew_joint("right_hip_pitch_joint", -0.25, steps=30)
        live.slew_joint("right_knee_joint", 0.45, steps=28)
        live.step(10)
        rungs = (7, 7, 2, -1) if spec["rungs_1based"][3] < 0 else (7, 7, -1, 2)
        return _accept(live, spec, rungs, (True, True), attempts, "crossed_left_lift")
    return _accept(live, spec, LAUNCH_SUPPORTS, (True, True), attempts, "crossed_left")


def continue_crossed_right(live: LivePose, spec: dict, attempts: list) -> bool:
    live.reset_launch()
    opened = np.asarray(live.fitter.profiles["hands"]["right"]["open"], dtype=float)
    live.slew_fingers("right", opened, steps=35)
    live.slew_joint("right_shoulder_roll_joint", 0.20, steps=40)
    live.slew_joint("right_shoulder_yaw_joint", -0.40, steps=28)
    live.slew_joint("right_shoulder_pitch_joint", -2.28, steps=22)
    live.step(8)
    live.slew_joint("right_wrist_roll_joint", -0.58, steps=14)
    live.slew_joint("right_wrist_pitch_joint", 0.25, steps=14)
    live.slew_joint("right_wrist_yaw_joint", -0.20, steps=14)
    live.step(5)
    live.slew_joint("right_shoulder_pitch_joint", -2.34, steps=12)
    live.slew_joint("right_elbow_joint", 0.74, steps=12)
    live.step(6)
    live.slew_fingers("right", live.fitter.profiles["hands"]["right"]["approach"], steps=22)
    live.slew_fingers("right", live.fitter.profiles["hands"]["right"]["close"], steps=28)
    hold = np.asarray(live.fitter.profiles["hands"]["right"]["hold"], dtype=float).copy()
    hold[1] = 1.20
    live.slew_fingers("right", hold, steps=18)
    live.step(12)
    if spec["rungs_1based"][0] < 0:
        opened_l = np.asarray(live.fitter.profiles["hands"]["left"]["open"], dtype=float)
        live.slew_fingers("left", opened_l, steps=40)
        palm = live.fitter.site("left_o6_palm_frame").copy()
        live.track_palm("left", palm + np.array([-0.10, 0.0, 0.06]), 80, finger=opened_l)
        return _accept(live, spec, (-1, 7, 2, 2), (False, True), attempts, "crossed_right_free_left")
    return _accept(live, spec, LAUNCH_SUPPORTS, (True, True), attempts, "crossed_right")


def continue_both_hands(live: LivePose, spec: dict, attempts: list) -> bool:
    intent = spec["intent"]
    candidate = spec["rungs_1based"]
    hands_stagger = candidate[0] > 0 and candidate[1] > 0 and candidate[0] != candidate[1]
    feet_stagger = candidate[2] > 0 and candidate[3] > 0 and candidate[2] != candidate[3]
    if hands_stagger:
        continue_native(
            live, spec, attempts, 1659, (7, 8, 3, 3), (True, True), "native_stagger_hands"
        )
        if attempts[-1]["ok"]:
            return True
    if feet_stagger:
        return continue_native(
            live, spec, attempts, STAGGER_FEET_FRAME, (7, 7, 2, 3), (True, True), "native_stagger_feet"
        )
    if "arms_up" in intent or "rung10" in intent or "body_extended" in intent or "straight_arms" in intent:
        if continue_native(
            live, spec, attempts, UPPER_STANCE_FRAME, (8, 8, 3, 3), (True, True), "native_upper"
        ):
            return True
    if "rung9" in intent and candidate[2] > 0 and candidate[3] > 0:
        if continue_native(
            live, spec, attempts, FOUR_SUPPORT_FRAME, (7, 7, 3, 3), (True, True), "native_four_support"
        ):
            return True
    variants = []
    if "chest_turned_left" in intent or "turned_toward_left" in intent:
        variants.append(("both_hands_yaw_left", 0.18, None))
    elif "chest_turned_right" in intent or "turned_toward_right" in intent:
        variants.append(("both_hands_yaw_right", -0.12, None))
    elif "upright" in intent:
        variants.append(("both_hands_upright", None, 0.32))
    variants.append(("both_hands", None, None))
    for label, yaw, pitch in variants:
        live.reset_launch()
        if yaw is not None:
            live.slew_joint("waist_yaw_joint", yaw, steps=24)
        if pitch is not None:
            live.slew_joint("waist_pitch_joint", pitch, steps=24)
        live.step(10)
        if _accept(live, spec, LAUNCH_SUPPORTS, (True, True), attempts, label):
            return True
    return False


def continue_free_hand_lift(live: LivePose, spec: dict, attempts: list) -> bool:
    rungs = spec["rungs_1based"]
    if rungs[3] < 0:
        replay_native(live, RIGHT_FOOT_LIFT_FRAME)
        side = "right" if rungs[1] < 0 else "left"
        opened = np.asarray(live.fitter.profiles["hands"][side]["open"], dtype=float)
        live.slew_fingers(side, opened, steps=40)
        palm = live.fitter.site(f"{side}_o6_palm_frame").copy()
        live.track_palm(side, palm + np.array([-0.10, 0.0, 0.06]), 80, finger=opened)
        actual = [7, 7, 2, -1]
        latched = [True, True]
        if side == "left":
            actual[0] = -1
            latched[0] = False
        else:
            actual[1] = -1
            latched[1] = False
        return _accept(live, spec, tuple(actual), tuple(latched), attempts, f"right_lift_free_{side}")
    return continue_lifted_foot(live, spec, attempts)


def try_continuation(fitter, spec: dict, attempts: list) -> bool:
    live = LivePose(fitter)
    source = spec["source"]
    rungs = spec["rungs_1based"]
    intent = spec["intent"]
    if source == "ladder_init.py" or spec["intent"] == "seed":
        return continue_seed(live, spec, attempts)
    if spec.get("crossed"):
        if "right_hand_left_side" in intent:
            return continue_crossed_right(live, spec, attempts)
        return continue_crossed(live, spec, attempts)
    if spec.get("hands_free"):
        return continue_hands_free(live, spec, attempts)
    if spec.get("lifted_foot") and (rungs[0] < 0 or rungs[1] < 0):
        return continue_free_hand_lift(live, spec, attempts)
    if spec.get("lifted_foot") and rungs[0] > 0 and rungs[1] > 0:
        return continue_lifted_foot(live, spec, attempts)
    if (rungs[0] < 0) != (rungs[1] < 0):
        if "rung10" in intent or "high" in intent:
            frame = RIGHT_HAND_FREE_FRAME if rungs[1] < 0 else LEFT_HAND_FREE_FRAME
            mapping = (7, -1, 3, 3) if rungs[1] < 0 else (-1, 8, 3, 3)
            latched = (mapping[0] > 0, mapping[1] > 0)
            if continue_native(live, spec, attempts, frame, mapping, latched, f"native_frame_{frame}"):
                return True
        return continue_free_hand(live, spec, attempts)
    if rungs[0] > 0 and rungs[1] > 0 and rungs[2] > 0 and rungs[3] > 0:
        return continue_both_hands(live, spec, attempts)
    return False
