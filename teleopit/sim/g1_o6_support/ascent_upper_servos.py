"""Track a hand transfer with both soles on rung 3 using native position servos."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from teleopit.sim.g1_o6.holding import COMMAND_RATE_RAD_S

from .ascent import SITES
from .ascent_feet import StaticSupport
from .ascent_grasp_feedback import GraspFeedback


class UpperHandServos:
    """One controller per continuous two-foot hand sequence, at 20 ms per call.

    The caller owns the free data, signed support measurements and stage gates.
    Reference poses are used for kinematics and gravity only on scratch data.
    """

    def __init__(self, model, data, preload=None):
        self.model = model
        self.ref = mujoco.MjData(model)
        self.static = StaticSupport(model)
        grasp = GraspFeedback(model)
        self.sites = [model.site(name).id for name in SITES]
        self.chains = [*grasp.arms, np.arange(6), np.arange(6, 12)]
        self.digits = grasp.digits
        self.bounds = grasp.bounds
        self.dof = grasp.dofs
        self.addr = model.jnt_qposadr[model.actuator_trnid[:, 0]]
        self.gain = model.actuator_gainprm[:, 0]
        self.pelvis = model.body("pelvis").id
        self.capture = data.ctrl.copy()
        self.preload = (
            self.capture - data.qpos[self.addr] if preload is None else preload.copy()
        )
        witness = self.static.evaluate(data, [7, 7, 3, 3])
        self.torque = np.array(witness.get("actuator_torque_Nm", data.actuator_force))
        self.target_torque = self.torque.copy()
        self.tick = 0
        self.phase = None

    def _baseline(self, data, qref, digits, support, phase):
        if self.phase != phase or self.tick % 10 == 0:
            witness = self.static.evaluate(self.ref, support)
            if "actuator_torque_Nm" in witness:
                self.target_torque = np.asarray(witness["actuator_torque_Nm"])
            self.phase = phase
        self.torque += 0.02 * (self.target_torque - self.torque)
        result = qref[self.addr].copy()
        result[:29] += (
            0.35 * self.preload[:29] + 0.65 * self.torque[:29] / self.gain[:29]
        )
        result[29:] += self.preload[29:]
        for hand, ids in enumerate(self.digits):
            if support[hand]:
                closure = np.minimum(
                    data.qpos[self.addr[ids]] + 0.05, self.capture[ids] + 0.18
                )
                result[ids] = np.maximum(result[ids], closure)
            else:
                result[ids] = digits[ids - 29]
        return result

    def _track_limbs(self, data, command):
        for k, (site, ids) in enumerate(zip(self.sites, self.chains, strict=True)):
            jp = np.zeros((3, self.model.nv))
            jr = np.zeros_like(jp)
            mujoco.mj_jacSite(self.model, data, jp, jr, site)
            jac = np.vstack((jp, jr))[:, self.dof[ids]]
            delta = (
                self.ref.site_xpos[site] - data.site_xpos[site] - 0.04 * jp @ data.qvel
            )
            angle = (
                Rotation.from_matrix(
                    self.ref.site_xmat[site].reshape(3, 3)
                    @ data.site_xmat[site].reshape(3, 3).T
                ).as_rotvec()
                - 0.04 * jr @ data.qvel
            )
            correction = np.linalg.lstsq(jac, np.r_[delta, angle], rcond=0.013)[0]
            command[ids] += (1.5 if k < 2 else 0.7) * np.clip(correction, -0.12, 0.12)

    def _balance(self, data, foot_fz, command):
        model, ref, pelvis = self.model, self.ref, self.pelvis
        mujoco.mj_subtreeVel(model, data)
        mujoco.mj_subtreeVel(model, ref)
        error = ref.subtree_com[pelvis] - data.subtree_com[pelvis]
        velocity = ref.subtree_linvel[pelvis] - data.subtree_linvel[pelvis]
        force = model.body_mass.sum() * (25.0 * error + 8.5 * velocity)
        height = ref.subtree_com[pelvis, 2] - data.site_xpos[self.sites[2], 2]
        moment = np.array([-force[1], force[0], 0.0]) * height * 0.85
        omega = data.xmat[pelvis].reshape(3, 3) @ data.qvel[3:6]
        moment += (
            20.0
            * Rotation.from_matrix(
                ref.xmat[pelvis].reshape(3, 3) @ data.xmat[pelvis].reshape(3, 3).T
            ).as_rotvec()
            - 0.8 * omega
        )
        weights = np.full(2, 0.5) if foot_fz is None else np.clip(foot_fz, 5, 300)
        weights /= weights.sum()
        force[2] *= 0.1
        for site, weight in zip(self.sites[2:], weights, strict=True):
            jp = np.zeros((3, model.nv))
            jr = np.zeros_like(jp)
            mujoco.mj_jacSite(model, data, jp, jr, site)
            correction = -weight * (
                jr.T @ np.clip(moment, -8, 8) + jp.T @ (0.8 * np.clip(force, -30, 30))
            )
            command[:29] += correction[self.dof[:29]] / self.gain[:29]

    def command(self, data, qref, digit_ctrl, support, phase, foot_fz):
        """Return 41 bounded motor targets from a 58-coordinate reference pose and 12 O6 targets."""
        self.ref.qpos[:] = qref
        mujoco.mj_forward(self.model, self.ref)
        target = self._baseline(data, qref, digit_ctrl, support, phase)
        self._track_limbs(data, target)
        target[:29] += (
            0.5 * (qref[self.addr[:29]] - data.qpos[self.addr[:29]])
            - 0.035 * data.qvel[self.dof[:29]]
        )
        self._balance(data, foot_fz, target)
        target = np.clip(target, *self.bounds.T)
        self.tick += 1
        step = 0.02 * COMMAND_RATE_RAD_S
        return data.ctrl + np.clip(target - data.ctrl, -step, step)
