"""Regenerate the raised three-support stance and open right-wrist ascent."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from scripts.g1_o6_ascent_physics import DEFAULT_FIXTURE
from scripts.g1_o6_second_foot_hover import FULL, equilibrium
from scripts.g1_o6_second_foot_matrix import DT, NativeBranch
from scripts.g1_o6_second_foot_stance import FullStance
from teleopit.sim.g1_o6.posture import geom_clearance
from teleopit.sim.g1_o6_support.ascent_grasp_feedback import GraspFeedback
from teleopit.sim.g1_o6_support.ascent_hands import HandTransfer
from teleopit.sim.g1_o6_support.guards import measured_opening
from teleopit.sim.g1_o6_support.ascent_feet import _tangent_map
from teleopit.sim.g1_o6_support.pose_contacts import FINGERS

CAPTURE = 25.400
START = round(CAPTURE / DT)
SITES = ("left_foot", "right_foot", "left_o6_wrist_mount", "right_o6_wrist_mount")


def smooth(fraction):
    u = np.clip(fraction, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def right_wrench(stage, data):
    """Native world force and moment about the right wrist, due to tread 7."""
    model = stage.model
    wrench = np.zeros(6)
    wrist = data.site("right_o6_wrist_mount").xpos
    for index, contact in enumerate(data.contact):
        tread, geom = contact.geom
        sign = 1.0
        if geom in stage.reader.rungs:
            tread, geom, sign = geom, tread, -1.0
        if stage.reader.rungs.get(tread) != 7 or stage.reader.limbs[geom] != 1:
            continue
        local = np.zeros(6)
        mujoco.mj_contactForce(model, data, index, local)
        turn = sign * contact.frame.reshape(3, 3).T
        force = turn @ local[:3]
        wrench[:3] += force
        wrench[3:] += np.cross(contact.pos - wrist, force) + turn @ local[3:]
    return wrench


class RaisedReach:
    """Track foot motion, grip reserve and six-axis unloading on the attained rise."""

    predict = FullStance.predict

    def __init__(self, stage, data, *, closed=False, lift=False):
        self.stage = stage
        self.m = model = stage.model
        self.closed = closed
        self.lift = lift
        self.horizon = 70
        self.pool = [mujoco.MjData(model) for _ in range(4)]
        self.scr = mujoco.MjData(model)
        self.state = np.empty(mujoco.mj_stateSize(model, FULL))
        self.all_steps = 0.002 * np.vstack((np.zeros(model.nu), np.eye(model.nu)))
        self.grasp = GraspFeedback(model, reserve_N=2.3)
        self.capture_ctrl = data.ctrl.copy()
        self.open_ctrl = HandTransfer.from_archive(
            model, data.qpos, data.ctrl, DEFAULT_FIXTURE, "right"
        ).open_ctrl
        self.sites = [model.site(name).id for name in SITES]
        self.orientation = data.site_xmat[self.sites].copy().reshape(4, 3, 3)
        self.sole_load = 146.0
        self.static_delta = (
            equilibrium(model, data, (0, 0, 3, 3)) / model.actuator_gainprm[:, 0]
            + data.actuator_length
            - self.capture_ctrl
        )
        self.static_delta[29:] = 0.0
        tread = model.geom("left_ladder_rung_04").id
        self.clearance_pairs = [
            (model.geom(f"left_hip_yaw_omni_{i:03d}_collision").id, tread)
            for i in (48, 50, 53, 54, 57, 58)
        ] + [
            (
                model.geom("left_o6_lh_thumb_distal_collision").id,
                model.geom("right_o6_rh_thumb_distal_collision").id,
            ),
            (
                model.geom("torso_omni_178_collision").id,
                model.geom("right_shoulder_yaw_omni_165_collision").id,
            ),
        ]
        self.initial = self.observation(data)
        self.source = self.initial[15:18].copy()
        self.pitch = (
            data.geom("left_ladder_rung_08").xpos
            - data.geom("left_ladder_rung_07").xpos
        )
        self.opening_start = data.actuator_length[35:].copy()
        self.open_time = None
        self.previous_target = None
        self.takeoff = None
        self.J = None
        self.arm_delta = np.zeros(model.nu)
        self.previous_nominal = self.nominal(0.0)

    def nominal(self, elapsed):
        return (
            self.capture_ctrl
            + 0.82 * smooth(elapsed / 0.85) * self.static_delta
            + self.arm_delta
        )

    def observation(self, data):
        model = self.m
        obs = self.stage.reader.read(data)
        mujoco.mj_subtreeVel(model, data)
        rotation = Rotation.from_matrix(
            data.site_xmat[self.sites].reshape(4, 3, 3)
            @ self.orientation.transpose(0, 2, 1)
        ).as_rotvec()
        gaps = [
            geom_clearance(model, data, a, b, max_distance=0.07)[0]
            for a, b in self.clearance_pairs
        ]
        sole_speeds = []
        for site in self.sites[:2]:
            velocity = np.zeros(6)
            mujoco.mj_objectVelocity(
                model, data, mujoco.mjtObj.mjOBJ_SITE, site, velocity, 0
            )
            sole_speeds.extend(velocity)
        return np.r_[
            data.subtree_com[self.stage.pelvis],
            data.subtree_linvel[self.stage.pelvis],
            data.site_xpos[self.sites].ravel(),
            rotation.ravel(),
            obs["digit_force"][:, 0].ravel(),
            right_wrench(self.stage, data),
            obs["force"][2, 1, 2],
            obs["slip"][2:, 1],
            gaps,
            sole_speeds,
        ]

    def arm_target(self, data, elapsed):
        """Add a right-arm IK increment while the 41-motor predictor remains active."""
        u = max(0.0, elapsed - self.open_time)
        target = self.takeoff.copy()
        delta = self.source + self.pitch - self.takeoff
        target[0] -= 0.032 * smooth(u / 0.50)
        target[1:] += delta[1:] * smooth(u / 1.35)
        target[0] += (delta[0] + 0.032) * smooth((u - 1.35 + 0.15) / 1.15)
        if getattr(self, "early_advance", False):
            target[0] = (
                self.takeoff[0]
                - 0.032 * smooth(u / 0.50)
                + (delta[0] + 0.032) * smooth((u - 0.39) / 1.30)
            )
        self.initial[15:18] = target
        self.initial[15] += 0.05 * smooth(u / 0.95)
        arm = self.grasp.arms[1]
        dofs = self.grasp.dofs[arm]
        linear = np.zeros((3, self.m.nv))
        angular = linear.copy()
        mujoco.mj_jacSite(self.m, data, linear, angular, self.sites[3])
        jacobian = np.vstack(
            (linear[:, dofs], 0.12 * angular[:, dofs], 0.017 * np.eye(len(arm)))
        )
        displacement = (
            target
            - self.previous_target
            + 0.03 * (target - data.site_xpos[self.sites[3]])
        )
        step = np.linalg.lstsq(
            jacobian, np.r_[displacement, np.zeros(10)], rcond=0.003
        )[0]
        self.arm_delta[arm] += np.clip(step, -0.018, 0.018)
        self.previous_target = target.copy()

    def command(self, data, k):
        elapsed = k * DT
        opening = not self.closed and elapsed >= 1.24
        if (
            opening
            and self.open_time is None
            and measured_opening(self.opening_start, data.actuator_length[35:])
        ):
            if abs(self.stage.reader.read(data)["force"][1, 0, 2]) < 1:
                self.open_time = elapsed
                self.takeoff = data.site_xpos[self.sites[3]].copy()
                self.previous_target = self.takeoff.copy()
        if self.lift and self.open_time is not None:
            self.arm_target(data, elapsed)

        base = self.nominal(elapsed)
        nominal = data.ctrl + base - self.previous_nominal
        self.previous_nominal = base
        if opening:
            nominal[35:] = data.ctrl[35:] + np.clip(
                self.open_ctrl - data.ctrl[35:], -DT, DT
            )
        ref = self.initial.copy()
        ref[0] += 0.005 * smooth(elapsed / 1.0)
        ref[3:6] = 0.0
        if self.open_time is not None:
            ref[15] -= 0.05 * smooth((elapsed - self.open_time) / 0.95)
        ref[18:30] = 0.0
        ref[30:35] = [8, 5, 5, 5, 5]
        ref[35:40] = [7, 4, 4, 4, 4]
        ref[40:46] *= 1 - smooth(elapsed / 0.65)
        ref[46] = self.initial[46] + smooth(elapsed / 1.1) * (
            self.sole_load - self.initial[46]
        )
        ref[47:49] = 0.0
        ref[49:57] = [0.011] * 6 + [0.012, 0.013]
        ref[57:] = 0.0
        refresh = k % 3 == 0 or self.J is None
        forecasts = self.predict(data, nominal, refresh)
        predicted = forecasts[0]
        if refresh:
            self.J = (forecasts[1:] - predicted).T / 0.002
        weights = np.r_[
            [170, 170, 95],
            [23, 38, 18],
            [150, 150, 150, 120, 120, 120, 160, 160, 160, 75, 75, 75],
            [4] * 6 + [7] * 3 + [3] * 3,
            np.where(predicted[30:40] < ref[30:40], 0.45, 0.002),
            [0.10, 0.10, 0.10, 0.9, 0.9, 0.9],
            0.042,
            [50, 65],
            np.where(predicted[49:57] < ref[49:57], 340, 0),
            [2, 2, 4, 30, 30, 30] * 2,
        ]
        if opening:
            weights[35:40] = 0.0
        active = 35 if opening else 41
        penalty = np.r_[np.full(15, 4), np.full(14, 7), np.full(12, 5)][:active]
        matrix = np.vstack((weights[:, None] * self.J[:, :active], np.diag(penalty)))
        rhs = np.r_[weights * (ref - predicted), -0.09 * (nominal - base)[:active]]
        step = np.linalg.lstsq(matrix, rhs, rcond=0.001)[0]
        nominal[:active] += min(1.0, 0.012 / max(1e-10, abs(step).max())) * step
        command = np.clip(
            np.clip(nominal, *self.grasp.bounds.T), data.ctrl - DT, data.ctrl + DT
        )
        return self.grasp.command(data, command, (7, 0 if opening else 7))


class SeatedReach(RaisedReach):
    """Retain the five original LH pad material points throughout braking and reach."""

    early_advance = True

    def __init__(self, stage, data, *, closed=False):
        super().__init__(stage, data, closed=closed, lift=True)
        self.left_trim = np.zeros(self.m.nu)
        self.left_motors = np.r_[self.grasp.arms[0], self.grasp.digits[0]]
        self.tangent = _tangent_map(self.m)[:, 6 + self.left_motors]
        self.axes = data.geom("left_ladder_rung_07").xmat.reshape(3, 3).copy()
        self.previous_depth = np.zeros(5)
        self.pads = []
        reader = stage.reader
        for digit in FINGERS:
            patches = []
            for index, contact in enumerate(data.contact):
                rung, geom = contact.geom
                if geom in reader.rungs:
                    rung, geom = geom, rung
                if reader.rungs.get(rung) != 7 or reader.limbs[geom] != 0:
                    continue
                if reader.groups[geom] == digit:
                    force = np.zeros(6)
                    mujoco.mj_contactForce(self.m, data, index, force)
                    patches.append((force[0], geom, contact.pos.copy()))
            if not patches:
                raise ValueError(f"No native LH {digit} patch at seated capture")
            _, geom, point = max(patches, key=lambda patch: patch[0])
            body = self.m.geom_bodyid[geom]
            local = data.xmat[body].reshape(3, 3).T @ (point - data.xpos[body])
            self.pads.append((body, local, point))

    def nominal(self, elapsed):
        return super().nominal(elapsed) + getattr(self, "left_trim", 0.0)

    def command(self, data, tick):
        depth = np.array([0.003, 0.009, 0.012, 0.006, 0.003]) * smooth(tick * DT / 1.35)
        matrices, displacements = [], []
        weights = np.array([1.0, 0.35, 2.5])
        for i, (body, local, original) in enumerate(self.pads):
            destination = original + self.axes[:, 0] * depth[i]
            point = data.xpos[body] + data.xmat[body].reshape(3, 3) @ local
            jacobian = np.zeros((3, self.m.nv))
            mujoco.mj_jac(self.m, data, jacobian, None, point, body)
            matrices.append(weights[:, None] * (self.axes.T @ jacobian @ self.tangent))
            step = self.axes[:, 0] * (depth[i] - self.previous_depth[i]) + 0.05 * (
                destination - point
            )
            displacements.extend(weights * (self.axes.T @ step))
        self.previous_depth = depth
        count = len(self.left_motors)
        matrix = np.vstack(matrices + [0.018 * np.eye(count)])
        update = np.linalg.lstsq(
            matrix, np.r_[displacements, np.zeros(count)], rcond=0.003
        )[0]
        self.left_trim[self.left_motors] += np.clip(update, -0.012, 0.012)
        self.left_trim = np.clip(self.left_trim, -0.23, 0.23)
        return super().command(data, tick)


def generate(parent, count, mode):
    """Replay the lower-launch prefix, then generate one control per physical tick."""
    stage = NativeBranch(parent, START)
    data = stage.checkpoint
    if mode in ("pad", "pad-closed"):
        controller = SeatedReach(stage, data, closed=mode == "pad-closed")
    else:
        controller = RaisedReach(
            stage, data, closed=mode == "closed", lift=mode == "fast"
        )
    issued = list(parent["ctrl"][:START])
    for k in range(count):
        command = controller.command(data, k)
        data.ctrl[:] = command
        issued.append(command.copy())
        mujoco.mj_step(stage.model, data, nstep=20)
        mujoco.mj_forward(stage.model, data)
    return np.asarray(issued)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "parent", type=Path, help="Raised four-contact route from the lower launch"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=("fast", "hold", "closed", "pad", "pad-closed"),
        default="fast",
    )
    parser.add_argument(
        "--ticks", type=int, default=167, help="20 ms intervals after capture"
    )
    parser.add_argument(
        "--check",
        type=Path,
        help="Compare the generated prefix to the archived commands",
    )
    args = parser.parse_args()
    if args.ticks <= 0:
        parser.error("--ticks must be positive")
    with np.load(args.parent, allow_pickle=False) as parent:
        commands = generate(dict(parent), args.ticks, args.mode)
    if args.check:
        with np.load(args.check, allow_pickle=False) as expected:
            np.testing.assert_array_equal(commands, expected["ctrl"][: len(commands)])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, ctrl=commands, time_s=np.arange(len(commands)) * DT)
