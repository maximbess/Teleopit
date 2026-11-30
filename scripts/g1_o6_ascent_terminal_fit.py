"""Fit the two terminal body motions around four measured hand and foot anchors."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from teleopit.sim.g1_o6_support.ascent import WholeBody
from teleopit.sim.g1_o6_support.ascent_launch import load_launch_model


def pelvis_rotation(qpos):
    return Rotation.from_quat(qpos[[4, 5, 6, 3]])


def clearance_pairs(model):
    tread = model.geom("left_ladder_rung_07").id
    pairs = []
    for index in range(model.ngeom):
        name = model.geom(index).name or ""
        if name.startswith(
            ("right_elbow_omni_", "right_shoulder_yaw_omni_")
        ) and name.endswith("collision"):
            pairs.append((index, tread))
    for shoulder, neighbor in (
        ("left_shoulder_yaw_omni_077_collision", "head_omni_006_collision"),
        ("left_shoulder_yaw_omni_078_collision", "torso_omni_179_collision"),
    ):
        pairs.append((model.geom(shoulder).id, model.geom(neighbor).id))
    return pairs


def clearance_rows(body, pairs):
    model, data = body.model, body.data
    rows, errors = [], []
    for first, second in pairs:
        segment = np.zeros(6)
        gap = mujoco.mj_geomDistance(model, data, first, second, 0.06, segment)
        delta = segment[3:] - segment[:3]
        length = np.linalg.norm(delta)
        if gap >= 0.018 or length < 1e-8:
            continue
        normal = delta / length * np.sign(gap)
        a = np.zeros((3, model.nv))
        b = a.copy()
        mujoco.mj_jac(model, data, a, None, segment[:3], model.geom_bodyid[first])
        mujoco.mj_jac(model, data, b, None, segment[3:], model.geom_bodyid[second])
        rows.append(4.0 * (normal @ (b - a))[body.dof])
        errors.append(4.0 * (0.018 - gap))
    return np.asarray(rows).reshape(-1, len(body.dof)), errors


def fit_waypoint(body, targets, position, com, rotation, pairs, iterations, damping):
    model, data = body.model, body.data
    pelvis = model.body("pelvis").id
    limits = model.jnt_range[body.joints]
    size = len(body.dof)
    for _ in range(iterations):
        body.fk()
        anchors, error = body.task(targets)
        linear = np.zeros((3, model.nv))
        angular, mass = linear.copy(), linear.copy()
        mujoco.mj_jacBody(model, data, linear, angular, pelvis)
        mujoco.mj_jacSubtreeCom(model, data, mass, pelvis)
        clearance, shortfall = clearance_rows(body, pairs)
        matrix = np.vstack(
            (
                anchors,
                1.3 * linear[:, body.dof],
                mass[:, body.dof],
                0.15 * angular[:, body.dof],
                clearance,
                damping * np.eye(size),
            )
        )
        rhs = np.r_[
            error,
            1.3 * (position - data.qpos[:3]),
            com - data.subtree_com[pelvis],
            0.15 * (rotation * pelvis_rotation(data.qpos).inv()).as_rotvec(),
            shortfall,
            np.zeros(size),
        ]
        step = np.linalg.lstsq(matrix, rhs, rcond=0.0001)[0]
        velocity = np.zeros(model.nv)
        velocity[body.dof] = step * min(1.0, 0.04 / max(1e-10, np.max(abs(step))))
        mujoco.mj_integratePos(model, data.qpos, velocity, 1.0)
        data.qpos[body.addr] = np.clip(data.qpos[body.addr], *limits.T)


def fit_posture(archive, switch_ticks):
    """Plan in a separate kinematic model; only the motor controller drives the replay."""
    model = load_launch_model()
    data = mujoco.MjData(model)
    pelvis = model.body("pelvis").id
    data.qpos[:] = archive["qpos"][0]
    mujoco.mj_forward(model, data)
    pitch = (
        data.geom("left_ladder_rung_08").xpos - data.geom("left_ladder_rung_07").xpos
    )
    goal_position = data.qpos[:3].copy() + pitch
    goal_com = data.subtree_com[pelvis].copy() + pitch
    goal_rotation = pelvis_rotation(data.qpos)
    # The first 29 actuators drive the legs, waist and arms. The grasp controller owns the digits.
    body_angles = model.jnt_qposadr[model.actuator_trnid[:29, 0]]
    waypoints = []
    for stage, tick in enumerate(switch_ticks[1:3]):
        data.qpos[:] = archive["qpos"][tick]
        mujoco.mj_forward(model, data)
        body = WholeBody(model, data.qpos)
        targets = [
            (data.site_xpos[i].copy(), data.site_xmat[i].reshape(3, 3).copy())
            for i in body.sites
        ]
        position, com = data.qpos[:3], data.subtree_com[pelvis]
        if stage == 0:
            fit_waypoint(
                body,
                targets,
                position + 0.25 * (goal_position - position),
                com + 0.18 * (goal_com - com),
                goal_rotation,
                (),
                110,
                0.006,
            )
            direction = body.data.qpos[body_angles] - data.qpos[body_angles]
            continue
        current = pelvis_rotation(data.qpos)
        turn = (goal_rotation * current.inv()).as_rotvec()
        pairs = clearance_pairs(model)
        waypoints.append(data.qpos[body_angles].copy())
        for fraction in np.linspace(0.05, 1.0, 20):
            fit_waypoint(
                body,
                targets,
                position + fraction * (goal_position - position),
                com + fraction * (goal_com - com),
                Rotation.from_rotvec(fraction * turn) * current,
                pairs,
                18,
                0.014,
            )
            waypoints.append(body.data.qpos[body_angles].copy())
    return direction, np.asarray(waypoints)
