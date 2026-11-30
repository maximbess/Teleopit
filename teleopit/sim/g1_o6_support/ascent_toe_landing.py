"""Place an airborne toe on a compiled tread from the attained native stance."""

import mujoco
import numpy as np
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation

from teleopit.sim.g1_o6.holding import COMMAND_RATE_RAD_S
from teleopit.sim.g1_o6.posture import world_vertices
from teleopit.sim.g1_o6_support.ascent import DT, SITES
from teleopit.sim.g1_o6_support.ascent_grasp_feedback import GraspFeedback


class ToeLanding:
    """Track a horizontal reach and descent, preserving the measured support preload."""

    def __init__(
        self,
        model,
        data,
        support_fz,
        *,
        side="right",
        destination=3,
        forward_x=None,
        reach_s=0.65,
        descent_s=0.65,
    ):
        if min(reach_s, descent_s) <= 0:
            raise ValueError("Landing intervals must be positive")
        self.reach_s, self.descent_s = reach_s, descent_s
        self.model = model
        self.grip = GraspFeedback(model)
        self.sites = [model.site(name).id for name in SITES]
        joints = model.actuator_trnid[:, 0]
        self.addr = model.jnt_qposadr[joints]
        self.dofs = model.jnt_dofadr[joints]
        self.bounds = model.jnt_range[joints]
        self.gain = model.actuator_gainprm[:, 0]
        self.preload = data.ctrl.copy()
        self.q0 = data.qpos.copy()
        self.positions = data.site_xpos[self.sites].copy()
        self.rotations = data.site_xmat[self.sites].reshape(4, 3, 3).copy()
        self.fz0 = np.array(support_fz)
        sides = ("left", "right")
        index = sides.index(side)
        self.swing, self.stance = 2 + index, 3 - index
        self.swing_leg = self.leg_actuators(model, side)
        self.stance_leg = self.leg_actuators(model, sides[1 - index])
        self.reach, self.descent = self.landing_offsets(
            data, side, destination, forward_x
        )

    @staticmethod
    def leg_actuators(model, side):
        joints = (
            "hip_pitch",
            "hip_roll",
            "hip_yaw",
            "knee",
            "ankle_pitch",
            "ankle_roll",
        )
        return np.array(
            [model.actuator(f"{side}_{joint}_joint").id for joint in joints]
        )

    def landing_offsets(self, data, side, destination, forward_x):
        rung = self.model.geom(f"left_ladder_rung_{destination:02d}")
        center = data.geom_xpos[rung.id]
        frame = data.geom_xmat[rung.id].reshape(3, 3)
        start = (self.positions[self.swing] - center) @ frame
        override = (
            None
            if forward_x is None
            else (forward_x - self.positions[self.swing, 0]) / frame[0, 0]
        )
        if side == "right":
            # Measured offsets of the original G6 right toe controller.
            dx = -rung.size[0] - 0.061026 - start[0]
            if override is not None:
                dx = override
            dz = rung.size[2] - 0.00005 - start[2]
        else:
            hulls = self.foot_hulls(data, side, center, frame)
            local_x = np.concatenate([h[:, 0] for h in hulls])
            overlap = min(0.040, 2 * rung.size[0], np.ptp(local_x))
            dx = np.clip(
                0,
                -rung.size[0] + overlap - local_x.max(),
                rung.size[0] - overlap - local_x.min(),
            )
            if override is not None:
                dx = override
            dz = rung.size[2] - 0.001 - self.lowest_over_tread(hulls, dx, rung.size)
        return dx * frame[:, 0], dz * frame[:, 2]

    def foot_hulls(self, data, side, center, frame):
        """Collision vertices of the moving foot in the destination tread frame."""
        return [
            (world_vertices(self.model, data, g) - center) @ frame
            for g in range(self.model.ngeom)
            if self.model.geom(g).name.startswith(side + "_foot_")
            and (self.model.geom_contype[g] or self.model.geom_conaffinity[g])
        ]

    @staticmethod
    def lowest_over_tread(hulls, dx, size):
        """Lowest point of the compiled convex foot parts directly above the tread."""
        levels = []
        for hull in hulls:
            xy = hull[:, :2] + [dx, 0]
            if np.any(xy.min(axis=0) > size[:2]) or np.any(xy.max(axis=0) < -size[:2]):
                continue
            # Convex weights give edges crossing the tread boundary even when
            # the heel hangs below its top and no mesh vertex lies on the edge.
            solution = linprog(
                hull[:, 2],
                A_ub=np.vstack([xy.T, -xy.T]),
                b_ub=np.tile(size[:2], 2),
                A_eq=np.ones((1, len(hull))),
                b_eq=[1.0],
            )
            if solution.success:
                levels.append(solution.fun)
        if not levels:
            raise ValueError(
                "The proposed landing has no foot geometry above the tread"
            )
        return min(levels)

    def site_jacobian(self, data, limb):
        jac = np.zeros((6, self.model.nv))
        mujoco.mj_jacSite(self.model, data, jac[:3], jac[3:], self.sites[limb])
        return jac

    def endpoint_step(self, data, limb, ids, position):
        rotation = data.site_xmat[self.sites[limb]].reshape(3, 3)
        error = np.r_[
            position - data.site_xpos[self.sites[limb]],
            Rotation.from_matrix(self.rotations[limb] @ rotation.T).as_rotvec(),
        ]
        jac = self.site_jacobian(data, limb)[:, self.dofs[ids]]
        return np.linalg.lstsq(jac, error, rcond=0.02)[0]

    def stance_step(self, data):
        jac = self.site_jacobian(data, self.stance)
        error = np.zeros(self.model.nv)
        mujoco.mj_differentiatePos(self.model, error, 1.0, self.q0, data.qpos)
        root_error = error[:6] + 0.1 * data.qvel[:6]
        return np.linalg.lstsq(
            jac[:, self.dofs[self.stance_leg]], jac[:, :6] @ root_error, rcond=0.02
        )[0]

    @staticmethod
    def blend(time, duration):
        u = np.clip(time / duration, 0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    def goal(self, time):
        return (
            self.positions[self.swing]
            + self.reach * self.blend(time, self.reach_s)
            + self.descent * self.blend(time - self.reach_s, self.descent_s)
        )

    def command(self, data, time, support_fz):
        """Return bounded motor targets for one 20 ms interval; forces are signed world Z."""
        cmd = self.preload.copy()
        ids = self.swing_leg
        dq = self.endpoint_step(data, self.swing, ids, self.goal(time))
        cmd[ids] = (
            data.qpos[self.addr[ids]]
            + (self.preload[ids] - self.q0[self.addr[ids]])
            + 0.9 * np.clip(dq, -0.24, 0.24)
        )
        cmd[self.stance_leg] += 1.5 * np.clip(self.stance_step(data), -0.22, 0.22)
        for limb, ids in enumerate(self.grip.arms):
            dq = self.endpoint_step(data, limb, ids, self.positions[limb])
            cmd[ids] += np.clip(dq, -0.12, 0.12)
        fz_error = 0.5 * (np.asarray(support_fz) - self.fz0)
        fz_error[self.swing] = 0.0
        fz_error[self.stance] = -fz_error[:2].sum()
        for limb, fz in enumerate(fz_error):
            row = self.site_jacobian(data, limb)[2, self.dofs[:29]]
            cmd[:29] += row * fz / self.gain[:29]
        thumb, fingers = 0.105, 0.065
        digits = self.grip.digits[self.swing - 2]
        cmd[digits] = (
            data.qpos[self.addr[digits]] + np.r_[thumb, 0.0, np.full(4, fingers)]
        )
        cmd[digits[1]] = 0.5
        maximum = DT * COMMAND_RATE_RAD_S
        lower = np.maximum(self.bounds[:, 0], data.ctrl - maximum)
        upper = np.minimum(self.bounds[:, 1], data.ctrl + maximum)
        return self.grip.command(data, np.clip(cmd, lower, upper), (7, 7))
