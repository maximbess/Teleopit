"""Physical G6 pose hold: O6 contacts, no welds, independent restore."""

from __future__ import annotations

from types import SimpleNamespace

import mujoco
import numpy as np

from scripts.g1_o6_ascent_physics import observe
from scripts.g6_replay_ascent import prepare_with_archive_launch
from teleopit.sim.g1_o6_support.hand_profiles import (
    FINGER_SLICES,
    SIDES,
    fit_hand_profiles,
)
from teleopit.sim.g1_o6_support.regrasp_measure import SUPPORTS

CONTROL_DT = 0.02
HOLD_S = 2.0
SLIP_M = 0.010
BODY_JOINTS = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)


def control_substeps(model) -> int:
    steps = round(CONTROL_DT / model.opt.timestep)
    if steps < 1 or not np.isclose(steps * model.opt.timestep, CONTROL_DT):
        raise ValueError("Physics timestep must divide the 20 ms control interval")
    return steps


def load_g6():
    env, residual = prepare_with_archive_launch()
    profiles = fit_hand_profiles()
    return env, residual, profiles


def rung_center(model, data, rung_1based: int) -> np.ndarray:
    return np.array(data.geom(f"left_ladder_rung_{int(rung_1based):02d}").xpos, dtype=float)


def named_qpos(model, data) -> dict[str, float]:
    values = {}
    for index in range(model.njnt):
        joint = model.joint(index)
        if int(joint.type[0]) == int(mujoco.mjtJoint.mjJNT_FREE):
            continue
        values[joint.name] = float(data.qpos[int(joint.qposadr[0])])
    return values


def named_qvel(model, data) -> list[float]:
    return [float(v) for v in data.qvel]


def write_named_qpos(
    model, data, joints: dict[str, float], root_pos, root_rot, qvel=None
) -> None:
    data.qpos[:3] = root_pos
    data.qpos[3:7] = root_rot
    for name, value in joints.items():
        joint = model.joint(name)
        data.qpos[int(joint.qposadr[0])] = float(value)
    if qvel is None:
        data.qvel[:] = 0.0
    else:
        data.qvel[:] = np.asarray(qvel, dtype=float)
    mujoco.mj_forward(model, data)


def body_joint_qpos(model, data) -> np.ndarray:
    values = np.zeros(29)
    for index in range(29):
        name = model.actuator(index).name
        joint = model.joint(name)
        values[index] = float(data.qpos[int(joint.qposadr[0])])
    return values


def body_ctrl_from_qpos(model, data, preload: np.ndarray | None = None) -> np.ndarray:
    ctrl = np.zeros(model.nu)
    joints = body_joint_qpos(model, data)
    if preload is None:
        ctrl[:29] = joints
    else:
        ctrl[:29] = joints + np.asarray(preload, dtype=float)[:29]
    return ctrl


def set_fingers(ctrl: np.ndarray, profiles: dict, closed: tuple[bool, bool]) -> None:
    for side, grip in zip(SIDES, closed):
        key = "close" if grip else "open"
        ctrl[FINGER_SLICES[side]] = np.asarray(profiles["hands"][side][key], dtype=float)


def support_points(data) -> np.ndarray:
    return np.stack(
        [
            data.site("left_o6_palm_frame").xpos,
            data.site("right_o6_palm_frame").xpos,
            data.site("left_foot").xpos,
            data.site("right_foot").xpos,
        ]
    )


def ground_contact(model, data) -> bool:
    for index in range(int(data.ncon)):
        contact = data.contact[index]
        names = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom1)) or "",
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom2)) or "",
        ]
        if any(name in ("floor", "ground", "terrain") or "floor" in name for name in names):
            return True
        bodies = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[contact.geom1]))
            or "",
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[contact.geom2]))
            or "",
        ]
        geoms = "".join(names)
        if "ladder" not in geoms and float(contact.dist) <= 0.0:
            if any(body == "pelvis" or body.endswith("_link") for body in bodies):
                if float(data.qpos[2]) < 0.45:
                    return True
    return float(data.qpos[2]) < 0.5


def hold_pose(
    env,
    profiles: dict,
    *,
    rungs_1based: tuple[int, int, int, int],
    latched: tuple[bool, bool],
    hold_s: float = HOLD_S,
    close_s: float = 1.0,
) -> dict:
    """Close intended hands, then hold. Contacts are reconstructed by simulation."""

    model, data = env.model, env.data
    ctrl = np.asarray(data.ctrl, dtype=float).copy()
    start_fingers = {
        side: np.asarray(data.ctrl[FINGER_SLICES[side]], dtype=float).copy()
        for side in SIDES
    }
    observe_rungs = np.array(
        [rung if rung > 0 else 1 for rung in rungs_1based], dtype=int
    )
    close_steps = int(round(close_s / CONTROL_DT))
    if close_steps <= 0:
        data.ctrl[:] = ctrl
    else:
        set_fingers(ctrl, profiles, (False, False))
        start_fingers = {
            side: np.asarray(ctrl[FINGER_SLICES[side]], dtype=float).copy()
            for side in SIDES
        }
    for step in range(max(close_steps, 0)):
        alpha = (step + 1) / close_steps
        data.ctrl[:29] = ctrl[:29]
        for side, grip in zip(SIDES, latched):
            opened = np.asarray(profiles["hands"][side]["open"], dtype=float)
            closed = np.asarray(profiles["hands"][side]["hold" if grip else "open"], dtype=float)
            goal = closed if grip else opened
            data.ctrl[FINGER_SLICES[side]] = (1.0 - alpha) * start_fingers[side] + alpha * goal
        mujoco.mj_step(model, data, nstep=control_substeps(model))
    if close_steps > 0:
        set_fingers(ctrl, profiles, latched)
        for side, grip in zip(SIDES, latched):
            if grip:
                ctrl[FINGER_SLICES[side]] = np.asarray(
                    profiles["hands"][side]["hold"], dtype=float
                )
        data.ctrl[:] = ctrl
    mujoco.mj_forward(model, data)
    start = support_points(data).copy()
    hold_steps = int(round(hold_s / CONTROL_DT))
    slips = []
    last_obs = None
    last_unintended = []
    finite = True
    for _ in range(hold_steps):
        data.ctrl[:] = ctrl
        mujoco.mj_step(model, data, nstep=control_substeps(model))
        if not np.isfinite(data.qpos).all():
            finite = False
            break
        last_obs, last_unintended, _rows = observe(env, observe_rungs)
        slips.append(support_points(data) - start)
    mujoco.mj_forward(model, data)
    last_obs, last_unintended, _rows = observe(env, observe_rungs)
    slips.append(support_points(data) - start)
    slip_m = np.linalg.norm(np.stack(slips), axis=2).max(axis=0)
    intended = []
    reasons = []
    grasp = last_obs["grasp"].astype(bool)
    loaded = last_obs["loaded"].astype(bool)
    for limb, rung, index in zip(SUPPORTS, rungs_1based, range(4)):
        if rung < 0:
            intended.append(False)
            if loaded[index]:
                reasons.append(f"free {limb} is loaded")
            continue
        intended.append(True)
        if index < 2:
            if not latched[index]:
                reasons.append(f"{limb} rung assigned without a latch")
            if not grasp[index]:
                reasons.append(f"{limb} missed grasp on rung {rung}")
            if not loaded[index]:
                reasons.append(f"{limb} is not loaded")
        elif not loaded[index]:
            reasons.append(f"{limb} is not loaded on rung {rung}")
        if slip_m[index] > SLIP_M:
            reasons.append(f"{limb} slip {slip_m[index]:.4f} m")
    if not finite:
        reasons.append("non-finite state")
    if ground_contact(model, data):
        reasons.append("ground contact")
    if last_unintended:
        reasons.append(f"{len(last_unintended)} unintended contacts")
    measured = []
    for index, rung in enumerate(rungs_1based):
        if rung > 0 and loaded[index] and (index >= 2 or grasp[index]):
            measured.append(int(rung))
        else:
            measured.append(-1)
    return {
        "ok": not reasons,
        "reasons": reasons,
        "grasp": grasp.tolist(),
        "loaded": loaded.tolist(),
        "fz": last_obs["fz"].tolist(),
        "slip_m": slip_m.tolist(),
        "unintended": len(last_unintended),
        "root_pos": [float(v) for v in data.qpos[:3]],
        "measured_supports_1based": measured,
        "intended_supports_1based": [int(v) for v in rungs_1based],
        "welds": int(np.count_nonzero(model.eq_type == mujoco.mjtEq.mjEQ_WELD)),
        "joint_couplings": int(np.count_nonzero(model.eq_type == mujoco.mjtEq.mjEQ_JOINT)),
        "hold_s": hold_s,
    }


def restore_and_hold(env, snapshot: dict, profiles: dict, **kwargs) -> dict:
    mujoco.mj_resetData(env.model, env.data)
    write_named_qpos(
        env.model,
        env.data,
        snapshot["joint_pos"],
        snapshot["root_pos"],
        snapshot["root_rot"],
        snapshot.get("qvel"),
    )
    env.data.ctrl[:] = snapshot["ctrl"]
    mujoco.mj_forward(env.model, env.data)
    kwargs.setdefault("close_s", float(snapshot.get("close_s", 1.0)))
    return hold_pose(env, profiles, **kwargs)
