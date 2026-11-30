"""Generate the native G6 turn-then-lift commands from the measured lower launch."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from scripts.g1_o6_second_foot_matrix import DT, NativeBranch, PARENT, fault
from scripts.g1_o6_second_foot_stance import FullStance

BRAKE_TIME = 18.240
BRAKE_TICK = round(BRAKE_TIME / DT)
SWING_DELAY = 0.52
TURN_FIRST = 0.80


def ramp(fraction):
    u = np.clip(fraction, 0, 1)
    return u * u * (3 - 2 * u)


def motion_target(elapsed, sites, frames, com):
    """Desired site positions, orientations and COM in world coordinates."""
    motion = elapsed - TURN_FIRST
    rise = ramp(motion / 3.2)
    lift = ramp(motion / 2.85)
    cross = ramp((motion - 1.65) / 2.8)
    descend = ramp((motion - 3.6) / 1.05)
    target_com = com + np.array([0.008 * rise, -0.035 * rise, 0.095 * rise])
    positions = sites.copy()
    positions[0] += [
        0.025 * ramp(motion / 1.4) + (-0.586 - sites[0, 0] - 0.025) * cross,
        0.025 * cross,
        (0.877 - sites[0, 2]) * lift - (0.877 - 0.821) * descend,
    ]
    turn = ramp(elapsed / 1.8)
    frames_now = frames.copy()
    frames_now[0] = (
        Rotation.from_euler(
            "ZY", [65 * turn, 9 * turn * (1 - descend)], degrees=True
        ).as_matrix()
        @ frames[0]
    )
    return positions, frames_now, target_com


class SwingReference:
    """Capture the three planted frames once and track the moving sole on scratch data."""

    def __init__(self, stage, data, controller):
        self.model, self.pelvis = stage.model, stage.pelvis
        self.sites = controller.sites
        self.origin = mj.MjData(self.model)
        self.origin.qpos[:] = data.qpos
        mj.mj_forward(self.model, self.origin)
        self.ref = mj.MjData(self.model)
        self.ref.qpos[:] = self.origin.qpos
        self.positions = self.origin.site_xpos[self.sites].copy()
        self.frames = self.origin.site_xmat[self.sites].reshape(4, 3, 3).copy()
        self.com = self.origin.subtree_com[self.pelvis].copy()
        # Sites are left foot, right foot, left hand and right hand.
        self.reactions = stage.reader.read(data)["force"].sum(1)[[2, 3, 0, 1]]
        joints = self.model.actuator_trnid[:, 0]
        self.address = self.model.jnt_qposadr[joints]
        self.dofs = self.model.jnt_dofadr[joints]
        self.body_dofs = np.r_[np.arange(6), self.dofs[:29]]
        self.bounds = controller.gr.bounds
        self.jac = np.empty((6, self.model.nv))

    def solve_pose(self, positions, frames, target_com):
        model, ref, jac, ids = self.model, self.ref, self.jac, self.body_dofs
        com_jac = np.empty_like(jac[:3])
        for _ in range(5):
            mj.mj_forward(model, ref)
            rows, errors = [], []
            for i, site in enumerate(self.sites):
                mj.mj_jacSite(model, ref, jac[:3], jac[3:], site)
                rotation = Rotation.from_matrix(
                    frames[i] @ ref.site_xmat[site].reshape(3, 3).T
                )
                weight = np.array([1.0, 1.0, 1.0, 0.20, 0.20, 0.17]) * (
                    1 if i == 0 else 5
                )
                rows.extend(jac[:, ids] * weight[:, None])
                errors.extend(
                    np.r_[positions[i] - ref.site_xpos[site], rotation.as_rotvec()]
                    * weight
                )
            mj.mj_jacSubtreeCom(model, ref, com_jac, self.pelvis)
            rows.extend(2 * com_jac[:, ids])
            errors.extend(2 * (target_com - ref.subtree_com[self.pelvis]))
            mj.mj_jacBody(model, ref, jac[:3], jac[3:], self.pelvis)
            pelvis_rotation = (
                self.origin.xmat[self.pelvis].reshape(3, 3)
                @ ref.xmat[self.pelvis].reshape(3, 3).T
            )
            rows.extend(0.45 * jac[3:, ids])
            errors.extend(0.45 * Rotation.from_matrix(pelvis_rotation).as_rotvec())
            tangent = np.zeros(model.nv)
            mj.mj_differentiatePos(model, tangent, 1.0, self.origin.qpos, ref.qpos)
            matrix = np.vstack([rows, 0.012 * np.eye(len(ids))])
            rhs = np.r_[errors, -0.012 * tangent[ids]]
            increment = np.linalg.lstsq(matrix, rhs, rcond=0.0015)[0]
            tangent[:] = 0.0
            tangent[ids] = np.clip(increment, -0.058, 0.058)
            mj.mj_integratePos(model, ref.qpos, tangent, 1.0)
            ref.qpos[self.address] = np.clip(ref.qpos[self.address], *self.bounds.T)
        mj.mj_forward(model, ref)

    def body_offset(self, target_com):
        """Shift the COM moment between the hands and the planted foot."""
        model, ref, origin, jac = self.model, self.ref, self.origin, self.jac
        tau = ref.qfrc_bias.copy() - origin.qfrc_bias
        load = np.zeros((4, 3))
        height = self.positions[2:, 2].mean() - self.positions[1, 2]
        horizontal = -(target_com - self.com)[:2] * 333 / max(0.55, height)
        load[2:, :2] = 0.5 * horizontal
        load[1, :2] = -horizontal
        for i, site in enumerate(self.sites):
            mj.mj_jacSite(model, ref, jac[:3], jac[3:], site)
            required = jac[:3].T @ (self.reactions[i] + load[i])
            mj.mj_jacSite(model, origin, jac[:3], jac[3:], site)
            tau -= required - jac[:3].T @ self.reactions[i]
        return (
            (ref.qpos[self.address] - origin.qpos[self.address])
            + 0.75 * tau[self.dofs] / model.actuator_gainprm[:, 0]
        )[:29]

    def hand_load_offset(self, data, changes):
        forces = np.array([0.0, -changes.sum(), *changes])
        torque = np.zeros(self.model.nv)
        for i, site in enumerate(self.sites):
            mj.mj_jacSite(self.model, data, self.jac[:3], self.jac[3:], site)
            torque -= self.jac[2] * forces[i]
        return torque[self.dofs[:29]] / self.model.actuator_gainprm[:29, 0]


def corridor_step(features, jacobian, desired_sole, bounds):
    """Fit six leg increments to tread overlap, sole height and thigh clearance."""
    sole, thigh = jacobian[:2], jacobian[2:]
    error = desired_sole - features[:2]

    def shortfall(delta):
        return np.minimum(features[2:] + thigh @ delta - 0.062, 0.0)

    def cost(delta):
        miss = sole @ delta - error
        near = shortfall(delta)
        return float(miss @ miss + 16 * (near @ near) + 0.002 * delta @ delta)

    def gradient(delta):
        return 2 * (
            sole.T @ (sole @ delta - error)
            + 16 * thigh.T @ shortfall(delta)
            + 0.002 * delta
        )

    return minimize(
        cost,
        np.zeros(6),
        jac=gradient,
        bounds=bounds,
        method="L-BFGS-B",
        options={"ftol": 1e-13, "gtol": 1e-7},
    ).x


class SwingCorridor:
    """Track actual tread-3 overlap and height while moving the thigh away from tread 4."""

    def __init__(self, stage, data):
        self.model = model = stage.model
        self.sole = stage.sole
        self.scratch = mj.MjData(model)
        joints = model.actuator_trnid[:6, 0]
        self.address = model.jnt_qposadr[joints]
        self.limits = model.jnt_range[joints]
        self.rung = model.geom("left_ladder_rung_04").id
        self.thigh = [
            i
            for i in range(model.ngeom)
            if (name := model.geom(i).name)
            and name.startswith("left_hip_yaw_")
            and name.endswith("collision")
        ]
        self.start = np.asarray(self.sole.read(data))[[0, 2]]
        self.goal = np.maximum([0.052, 0.025], self.start + [0.098, 0.165])
        self.held = np.zeros(6)

    def features(self, pose):
        d = self.scratch
        d.qpos[:] = pose
        mj.mj_kinematics(self.model, d)
        extents = self.sole.read(d)
        distances = [
            mj.mj_geomDistance(self.model, d, g, self.rung, 0.15, None)
            for g in self.thigh
        ]
        return np.r_[extents[0], extents[2], distances]

    def offset(self, data, progress):
        pose = data.qpos.copy()
        features = self.features(pose)
        columns = []
        for address in self.address:
            pose[address] += 0.0002
            columns.append((self.features(pose) - features) / 0.0002)
            pose[address] -= 0.0002
        desired = self.start + (self.goal - self.start) * progress
        # Always permit zero change at an already active joint limit.
        bounds = np.column_stack(
            (
                np.minimum(
                    np.maximum(-0.18, self.limits[:, 0] - pose[self.address]), 0
                ),
                np.maximum(np.minimum(0.18, self.limits[:, 1] - pose[self.address]), 0),
            )
        )
        step = corridor_step(features, np.asarray(columns).T, desired, bounds)
        self.held = np.clip(
            self.held + np.clip(0.60 * step, -0.016, 0.016), -0.33, 0.33
        )
        return self.held


class TurnThenLift:
    def __init__(self, stage, data, *, tuck=False, advance=False, corridor=False):
        self.stage = stage
        self.stance = FullStance(stage, data)
        self.hold_command = self.stance.held.copy()
        self.hold_reference = self.stance.first.copy()
        self.mean_fz = np.array([5.0, 8.0])
        self.integral = np.zeros(2)
        self.swing = None
        self.tuck = tuck or advance or corridor
        self.advance = advance or corridor
        self.use_corridor = corridor
        self.corridor = None

    def command(self, data, k):
        t = k * DT
        elapsed = t - SWING_DELAY
        if elapsed < -1e-9:
            return self.stance.command(data, k)
        if self.swing is None:
            self.swing = SwingReference(self.stage, data, self.stance)
        swing = self.swing
        positions, frames, target_com = motion_target(
            elapsed, swing.positions, swing.frames, swing.com
        )
        swing.solve_pose(positions, frames, target_com)
        self.stance.held = self.hold_command.copy()
        self.stance.held[:29] += swing.body_offset(target_com)
        self.stance.first = self.hold_reference.copy()
        self.stance.first[:3] += target_com - swing.com
        self.stance.first[6:9] += positions[0] - swing.positions[0]
        now = BRAKE_TIME + t
        if self.tuck and now >= 21.02:
            amount = ramp((now - 21.02) / 0.70)
            if self.advance:
                amount *= 1.0 - ramp((now - 21.54) / 0.80)
            self.stance.held[:6] += amount * np.array(
                [0.17, -0.02, -0.08, 0.29, -0.64 * (0.17 + 0.29), 0.01]
            )
            self.stance.first[6:9] += amount * np.array([-0.018, 0, 0.043])
        if elapsed >= 0.15:
            right_fz = 8.0 - 6.0 * ramp((now - 21.16) / 0.30) if self.advance else 8.0
            error = np.clip(np.array([10.0, right_fz]) - self.mean_fz, -21.0, 8.0)
            self.integral = np.clip(self.integral + 0.02 * error, -12.0, 7.0)
            changes = ramp((elapsed - 0.15) / 0.42) * np.clip(
                0.68 * error + 1.5 * self.integral, -24.0, 10.0
            )
            self.stance.held[:29] += swing.hand_load_offset(data, changes)
        if self.use_corridor and now >= 21.34:
            if self.corridor is None:
                self.corridor = SwingCorridor(self.stage, data)
            progress = ramp((now - 21.34) / 1.02)
            self.stance.held[:6] += self.corridor.offset(data, progress)
            self.stance.first[6:9] += progress * np.array([0.055, 0, 0.042])
        return self.stance.command(data, k)

    def observe(self, observation):
        self.mean_fz = 0.72 * self.mean_fz + 0.28 * observation["force"][:2, :, -1].sum(
            1
        )


def generate(*, tuck=False, advance=False, corridor=False, check=None):
    """Integrate the published launch and stop at the first native guard violation."""
    parent = dict(np.load(PARENT))
    stage = NativeBranch(parent, BRAKE_TICK)
    data = stage.checkpoint
    controller = TurnThenLift(
        stage, data, tuck=tuck, advance=advance, corridor=corridor
    )
    commands = list(parent["ctrl"][:BRAKE_TICK])
    if check is not None:
        np.testing.assert_array_equal(commands, check[:BRAKE_TICK])
    for k in range(400):
        command = controller.command(data, k)
        if check is not None:
            np.testing.assert_array_equal(
                command, check[BRAKE_TICK + k], err_msg=f"Command tick {BRAKE_TICK + k}"
            )
        commands.append(command.copy())
        data.ctrl[:] = command
        phase = (
            "left_foot_land"
            if k * DT - SWING_DELAY - TURN_FIRST >= 3.6
            else "left_foot_traverse"
        )
        for j in range(20):
            mj.mj_step(stage.model, data)
            observation = stage.reader.read(data)
            reason = fault(observation, phase, stage.gap.minimum(data))
            if reason:
                return np.asarray(commands), dict(
                    time_s=round(BRAKE_TIME + k * DT + j * 0.001, 3),
                    first_gate=reason,
                    unintended=observation["wrong"],
                )
        controller.observe(observation)
        mj.mj_forward(stage.model, data)
    return np.asarray(commands), None


def issued_targets(path):
    """Read either issued rows or a native archive with a final boundary state."""
    with np.load(path, allow_pickle=False) as archive:
        rows = archive["ctrl"]
        if "qpos" in archive:
            rows = rows[:-1]
            if "continuation_ctrl" in archive:
                rows = np.vstack((rows, archive["continuation_ctrl"]))
        return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--check",
        type=Path,
        help="Compare each issued target to the recorded ctrl array",
    )
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument(
        "--tuck", action="store_true", help="Apply the late knee/hip tuck at 21.020 s"
    )
    variant.add_argument(
        "--advance",
        action="store_true",
        help="Tuck, reduce the right-hand force target and advance the elevated sole",
    )
    variant.add_argument(
        "--corridor",
        action="store_true",
        help="Advance using measured sole extent and thigh clearance after 21.340 s",
    )
    args = parser.parse_args()
    check = issued_targets(args.check) if args.check else None
    ctrl, failure = generate(
        tuck=args.tuck, advance=args.advance, corridor=args.corridor, check=check
    )
    if check is not None:
        np.testing.assert_array_equal(ctrl, check)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / "issued.npz", time_s=np.arange(len(ctrl)) * DT, ctrl=ctrl
    )
    (args.out / "first_failure.json").write_text(json.dumps(failure, indent=2) + "\n")
    print(json.dumps({"issued_ticks": len(ctrl), "first_failure": failure}))


if __name__ == "__main__":
    main()
