"""Reproduce the reversible left-foot pressure shift from an attained four-support hold."""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from scripts.g1_o6_second_foot_matrix import DT, NativeBranch

CAPTURE_TICK = 1240
REQUEST_N = 20.0


def smooth(x):
    fraction = np.clip(x, 0.0, 1.0)
    return fraction * fraction * (3.0 - 2.0 * fraction)


def pulse(time):
    return smooth((time - 24.80) / 0.16) - smooth((time - 25.20) / 0.18)


def unit_trim(stage, data):
    """Servo target increments for a +1 N left / -1 N right foot load change."""
    model = stage.model
    points = np.zeros((4, 3))
    jacobians = np.zeros((4, 3, model.nv))
    loads = np.zeros(4)
    for index, contact in enumerate(data.contact):
        tread, geom = map(int, contact.geom)
        if geom in stage.reader.rungs:
            tread, geom = geom, tread
        if tread not in stage.reader.rungs:
            continue
        limb = stage.reader.limbs[geom]
        if limb < 0:
            continue
        wrench = np.zeros(6)
        mujoco.mj_contactForce(model, data, index, wrench)
        if wrench[0] < 1.0:
            continue
        linear = np.zeros((3, model.nv))
        mujoco.mj_jac(model, data, linear, None, contact.pos, model.geom_bodyid[geom])
        points[limb] += wrench[0] * contact.pos
        jacobians[limb] += wrench[0] * linear
        loads[limb] += wrench[0]

    if np.any(loads == 0):
        raise ValueError("A loaded native patch is required on each support at capture.")
    points /= loads[:, None]
    jacobians /= loads[:, None, None]

    # Unit response conserves net force and moment. Specifying one hand's zero
    # vertical increment enforces the same on the other by vertical equilibrium.
    arms = points - data.subtree_com[stage.pelvis]
    force = np.tile(np.eye(3), 4)
    moment = np.concatenate([np.cross(arm, np.eye(3)).T for arm in arms], axis=1)
    constraints = np.vstack((force, moment, np.eye(12)[[8, 11, 2]]))
    target = np.r_[np.zeros(6), 1.0, -1.0, 0.0]
    reaction = np.linalg.lstsq(constraints, target, rcond=None)[0]
    np.testing.assert_allclose(constraints @ reaction, target, atol=1e-10)
    generalized = -np.einsum("ijl,ij->l", jacobians, reaction.reshape(4, 3))
    motor_dofs = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    trim = generalized[motor_dofs] / model.actuator_gainprm[:, 0]
    trim[29:] = 0.0  # Preserve the measured hand closure targets.
    return trim


def unit_com_motion(stage, data):
    """Body joint increments per metre of horizontal COM motion toward the left foot."""
    model = stage.model
    joints = model.actuator_trnid[:29, 0]
    dofs = np.r_[np.arange(6), model.jnt_dofadr[joints]]
    direction = data.site("left_foot").xpos[:2] - data.subtree_com[stage.pelvis, :2]
    direction /= np.linalg.norm(direction)
    tasks = []
    for name in ("left_foot", "right_foot", "left_o6_wrist_mount", "right_o6_wrist_mount"):
        linear = np.zeros((3, model.nv))
        angular = np.zeros_like(linear)
        mujoco.mj_jacSite(model, data, linear, angular, model.site(name).id)
        tasks.extend([linear[:, dofs], 0.15 * angular[:, dofs]])
    centroid = np.zeros((3, model.nv))
    mujoco.mj_jacSubtreeCom(model, data, centroid, stage.pelvis)
    tasks.extend([centroid[:, dofs], 0.003 * np.eye(len(dofs))])
    reference = np.r_[np.zeros(24), direction, 0.0, np.zeros(len(dofs))]
    solution = np.linalg.lstsq(np.vstack(tasks), reference, rcond=1e-6)[0]
    return np.r_[solution[6:], np.zeros(12)]


def generate(source, output, check=None, move_com=False):
    with np.load(source, allow_pickle=False) as archive:
        stream = dict(archive)
    stage = NativeBranch(stream, CAPTURE_TICK)
    model, data = stage.model, stage.checkpoint
    offset = unit_trim(stage, data)
    com_motion = unit_com_motion(stage, data) if move_com else None
    previous = data.ctrl.copy()
    # The final archive row records a state after the last issued command.
    for index in range(CAPTURE_TICK, len(stream["ctrl"]) - 1):
        fraction = pulse(round(index * DT, 3))
        desired = stream["ctrl"][index] + fraction * REQUEST_N * offset
        if move_com:
            time = index * DT
            brake = smooth((time - 25.12) / 0.12) - smooth((time - 25.34) / 0.14)
            desired += (0.002 * fraction - 0.002 * brake) * com_motion
        command = previous + np.clip(desired - previous, -DT, DT)
        stream["ctrl"][index] = command
        previous = command
        data.ctrl[:] = command
        mujoco.mj_step(model, data, nstep=20)
        mujoco.mj_forward(model, data)
        stream["qpos"][index + 1] = data.qpos
        stream["qvel"][index + 1] = data.qvel
    stream["ctrl"][-1] = previous
    if check is not None:
        with np.load(check, allow_pickle=False) as expected:
            for field, value in stream.items():
                np.testing.assert_array_equal(value, expected[field], err_msg=field)
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output, **stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--move-com", action="store_true")
    args = parser.parse_args()
    generate(args.source, args.out, args.check, args.move_com)
