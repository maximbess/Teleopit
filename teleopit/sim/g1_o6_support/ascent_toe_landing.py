"""Place the airborne right toe onto rung three from the attained native stance."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from teleopit.sim.g1_o6.holding import COMMAND_RATE_RAD_S
from teleopit.sim.g1_o6_support.ascent import DT, SITES
from teleopit.sim.g1_o6_support.ascent_grasp_feedback import GraspFeedback


class ToeLanding:
    """Track a horizontal reach and descent, preserving the measured support preload."""

    def __init__(
        self, model, data, support_fz, *, forward_x=-0.667, reach_s=0.65, descent_s=0.65
    ):
        if min(reach_s, descent_s) <= 0:
            raise ValueError("Landing intervals must be positive")
        self.forward_x, self.reach_s, self.descent_s = forward_x, reach_s, descent_s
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
        self.right_leg = np.arange(6, 12)
        self.left_leg = np.arange(6)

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
        jac = self.site_jacobian(data, 2)
        error = np.zeros(self.model.nv)
        mujoco.mj_differentiatePos(self.model, error, 1.0, self.q0, data.qpos)
        root_error = error[:6] + 0.1 * data.qvel[:6]
        return np.linalg.lstsq(
            jac[:, self.dofs[self.left_leg]], jac[:, :6] @ root_error, rcond=0.02
        )[0]

    @staticmethod
    def blend(time, duration):
        u = np.clip(time / duration, 0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    def goal(self, time):
        pos = self.positions[3].copy()
        pos[0] += (self.forward_x - pos[0]) * self.blend(time, self.reach_s)
        pos[2] += (0.814 - pos[2]) * self.blend(time - self.reach_s, self.descent_s)
        return pos

    def command(self, data, time, support_fz):
        """Return bounded motor targets for one 20 ms interval; forces are signed world Z."""
        cmd = self.preload.copy()
        ids = self.right_leg
        dq = self.endpoint_step(data, 3, ids, self.goal(time))
        cmd[ids] = (
            data.qpos[self.addr[ids]]
            + (self.preload[ids] - self.q0[self.addr[ids]])
            + 0.9 * np.clip(dq, -0.24, 0.24)
        )
        cmd[self.left_leg] += 1.5 * np.clip(self.stance_step(data), -0.22, 0.22)
        for limb, ids in enumerate(self.grip.arms):
            dq = self.endpoint_step(data, limb, ids, self.positions[limb])
            cmd[ids] += np.clip(dq, -0.12, 0.12)
        fz_error = 0.5 * (np.asarray(support_fz) - self.fz0)
        fz_error[3] = 0.0
        fz_error[2] = -fz_error[:2].sum()
        for limb, fz in enumerate(fz_error):
            row = self.site_jacobian(data, limb)[2, self.dofs[:29]]
            cmd[:29] += row * fz / self.gain[:29]
        thumb, fingers = 0.105, 0.065
        digits = self.grip.digits[1]
        cmd[digits] = (
            data.qpos[self.addr[digits]] + np.r_[thumb, 0.0, np.full(4, fingers)]
        )
        cmd[digits[1]] = 0.5
        maximum = DT * COMMAND_RATE_RAD_S
        lower = np.maximum(self.bounds[:, 0], data.ctrl - maximum)
        upper = np.minimum(self.bounds[:, 1], data.ctrl + maximum)
        return self.grip.command(data, np.clip(cmd, lower, upper), (7, 7))
