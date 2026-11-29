"""Finite servo target corrections for a floating G6 support transition."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from teleopit.sim.g1_o6.diagnostics import contacts
from teleopit.sim.g1_o6.holding import COMMAND_RATE_RAD_S
from teleopit.sim.o6_grasp.controller import smooth

from .regrasp_measure import SUPPORTS


class AscentServos:
    """Track COM and wrist pose by distributing reactions through the native servos."""

    def __init__(self, model, data, stream):
        self.model, self.stream = model, stream
        self.ref = mujoco.MjData(model)
        self.joints = model.actuator_trnid[:, 0]
        self.addr = model.jnt_qposadr[self.joints]
        self.dofs = model.jnt_dofadr[self.joints]
        self.gain = model.actuator_gainprm[:, 0]
        self.bounds = model.jnt_range[self.joints]
        self.sites = [
            model.site(n).id
            for n in (
                "left_o6_wrist_mount",
                "right_o6_wrist_mount",
                "left_foot",
                "right_foot",
            )
        ]
        self.arms = [
            np.array(
                [
                    i
                    for i in range(model.nu)
                    if model.actuator(i).name.startswith(side + "_")
                    and any(
                        n in model.actuator(i).name
                        for n in ("wrist", "elbow", "shoulder")
                    )
                ]
            )
            for side in ("left", "right")
        ]
        self.digits = [
            np.array(
                [
                    i
                    for i in range(model.nu)
                    if model.actuator(i).name.startswith(side + "_o6_")
                ]
            )
            for side in ("left", "right")
        ]
        self.body_ids = np.array(
            [i for i in range(model.nu) if "_o6_" not in model.actuator(i).name]
        )
        self.pelvis = model.body("pelvis").id
        self.last = data.ctrl.copy()
        self.launch_ctrl = self.last.copy()
        self.initial_forces, centers = self.initial_contacts(model, data)
        self.patch_offsets = centers - data.site_xpos[self.sites]
        self.moment0 = np.cross(
            centers - data.subtree_com[self.pelvis], self.initial_forces
        ).sum(axis=0)
        self.torque0 = self.contact_torque(data, centers, self.initial_forces)
        self.intervals = {}
        for phase in np.unique(stream["phase"]):
            ids = np.flatnonzero(stream["phase"] == phase)
            self.intervals[phase] = int(ids[0]), int(ids[-1] + 1)

    @staticmethod
    def initial_contacts(model, data):
        forces, centers, weight = np.zeros((4, 3)), np.zeros((4, 3)), np.zeros(4)
        for row in contacts(model, data)[0]:
            if row["regions"].count("environment") != 1:
                continue
            j = 1 - row["regions"].index("environment")
            if row["regions"][j] not in SUPPORTS:
                continue
            k = SUPPORTS.index(row["regions"][j])
            forces[k] += np.asarray(row["force_on_second_world"]) * (1 if j else -1)
            centers[k] += np.asarray(row["position"]) * row["normal_force"]
            weight[k] += row["normal_force"]
        if np.any(weight <= 0):
            raise ValueError("servo calibration needs four native contact patches")
        return forces, centers / weight[:, None]

    def contact_torque(self, data, centers, forces):
        jac = np.empty((3, self.model.nv))
        torque = data.qfrc_bias.copy()
        for site, point, force in zip(self.sites, centers, forces, strict=True):
            mujoco.mj_jac(
                self.model, data, jac, None, point, self.model.site_bodyid[site]
            )
            torque -= jac.T @ force
        return torque[self.dofs]

    def desired_forces(self, data, centers, moving, phase, u):
        """Allocate planned unloading, then correct COM translation and roll/pitch moment."""
        f = self.initial_forces.copy()
        hands = np.array([0.5, 0.5])
        feet = np.array([0.5, 0.5])
        if moving >= 0:
            stage = phase.split("_")[-1]
            unload = {
                "shift": u,
                "release": u,
                "load": 1 - u,
                "close": 1 - u,
                "hold": 0,
            }.get(stage, 1.0)
            if moving >= 2:
                stance = 5 - moving
                # Slight force overdrive overcomes the two legs' residual preload.
                transfer = self.initial_forces[moving, 2] * unload * 1.05
                f[moving, 2] -= transfer
                f[stance, 2] += transfer
                feet[moving - 2] *= 1 - unload
                feet[stance - 2] = 1 - feet[moving - 2]
            else:
                released = unload * f[moving].copy()
                f[moving] -= released
                f[2:] += 0.5 * released
                hands[moving] *= 1 - unload
                hands[1 - moving] = 1 - hands[moving]
        center = self.ref.subtree_com[self.pelvis]
        moment = np.cross(centers - center, f).sum(axis=0) - self.moment0
        zfoot = feet @ centers[2:, 2]
        lever = hands @ centers[:2, 2] - zfoot
        hand_xy = np.array([-moment[1], moment[0]]) / lever
        mujoco.mj_subtreeVel(self.model, data)
        mujoco.mj_subtreeVel(self.model, self.ref)
        error = center - data.subtree_com[self.pelvis]
        velocity = (
            self.ref.subtree_linvel[self.pelvis] - data.subtree_linvel[self.pelvis]
        )
        correction = 0.6 * np.clip(
            self.model.body_mass.sum() * (18 * error + 6 * velocity), -70, 70
        )
        hand_xy += (center[2] - zfoot) / lever * correction[:2]
        f[:2, :2] += hands[:, None] * hand_xy
        f[2:, :2] += feet[:, None] * (correction[:2] - hand_xy)
        f[2:, 2] += feet * correction[2]
        return f

    def command(self, data, i):
        stream, model, ref = self.stream, self.model, self.ref
        phase, moving = str(stream["phase"][i]), int(stream["moving"][i])
        start, end = self.intervals[phase]
        u = float(smooth((i - start) / (end - start)))
        ref.qpos[:], ref.qvel[:] = stream["qpos"][i], stream["qvel"][i]
        mujoco.mj_forward(model, ref)
        centers = data.site_xpos[self.sites] + self.patch_offsets
        forces = self.desired_forces(data, centers, moving, phase, u)
        self.last_forces = forces
        delta = self.contact_torque(data, centers, forces) - self.torque0
        cmd = stream["ctrl"][i].copy()
        cmd[self.body_ids] += delta[self.body_ids] / self.gain[self.body_ids]
        for k in range(2):
            site, arms = self.sites[k], self.arms[k]
            pos, rot = np.zeros((3, model.nv)), np.zeros((3, model.nv))
            mujoco.mj_jacSite(model, data, pos, rot, site)
            rotation = (
                ref.site_xmat[site].reshape(3, 3) @ data.site_xmat[site].reshape(3, 3).T
            )
            error = np.r_[
                ref.site_xpos[site] - data.site_xpos[site],
                Rotation.from_matrix(rotation).as_rotvec(),
            ]
            jac = np.vstack((pos, rot))[:, self.dofs[arms]]
            cmd[arms] += 3 * np.clip(
                np.linalg.lstsq(jac, error, rcond=0.012)[0], -0.15, 0.15
            )
            if moving != k or phase.endswith("_hold"):
                ids = self.digits[k]
                preload = np.minimum(
                    data.qpos[self.addr[ids]] + 0.16, self.launch_ctrl[ids] + 0.3
                )
                cmd[ids] += np.maximum(0.0, preload - cmd[ids]) * min(
                    1.0, stream["time"][i] / 0.4
                )
        cmd = np.clip(cmd, *self.bounds.T)
        step = COMMAND_RATE_RAD_S * 0.02
        self.last += np.clip(cmd - self.last, -step, step)
        return self.last.copy()
