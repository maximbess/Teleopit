"""Preview finite O6 and arm servo changes against the native rung contacts."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from teleopit.sim.g1_o6.holding import COMMAND_RATE_RAD_S
from teleopit.sim.g1_o6.initialize import arm_joints

from .pose_contacts import FINGERS, LOADED_N, contact_group


class GraspFeedback:
    """Augment a 20 ms whole-body command for hands currently gripping a rung."""

    def __init__(self, model, *, reserve_N=1.0):
        self.model = model
        self.preview = mujoco.MjData(model)
        self.reserve_N = reserve_N
        self.sites = [
            model.site(side + "_o6_wrist_mount").id for side in ("left", "right")
        ]
        joints = model.actuator_trnid[:, 0]
        self.arms = [
            np.flatnonzero(np.isin(joints, arm_joints(model, side)))
            for side in ("left", "right")
        ]
        names = np.array([model.actuator(i).name for i in range(model.nu)])
        self.digits = [
            np.flatnonzero(np.char.startswith(names, s + "_o6_"))
            for s in ("left", "right")
        ]
        self.dofs = model.jnt_dofadr[joints]
        self.bounds = model.jnt_range[joints]
        self.groups = self._finger_groups(model)
        self.wrench = np.zeros(6)
        self.rung_ids = {n: model.geom(f"left_ladder_rung_{n:02d}").id for n in (7, 8)}
        self.last_correction = np.zeros(model.nu)
        self.random = np.random.default_rng(1781)
        self.distal = {g for g in self.groups if "thumb_distal" in model.geom(g).name}

    @staticmethod
    def _finger_groups(model):
        groups = {}
        for g, body in enumerate(model.geom_bodyid):
            name = model.body(body).name
            group = contact_group(name)
            if "_o6_" in name and group in FINGERS:
                groups[g] = int(name.startswith("right_")), FINGERS.index(group)
        return groups

    def distal_load(self, data, side, rung):
        """Normal load on this thumb's distal pad from the assigned rung, in N."""
        total = 0.0
        for index, contact in enumerate(data.contact):
            pair = tuple(map(int, contact.geom))
            if self.rung_ids[rung] not in pair:
                continue
            if any(self.groups[g][0] == side for g in self.distal.intersection(pair)):
                mujoco.mj_contactForce(self.model, data, index, self.wrench)
                total += self.wrench[0]
        return total

    def _ordered_contact(self, data, c, rungs):
        a, b = int(c.geom1), int(c.geom2)
        hand, rung, sign = (b, a, 1) if b in self.groups else (a, b, -1)
        entry = self.groups.get(hand)
        if entry is None:
            return None
        side, group = entry
        if rung != self.rung_ids.get(rungs[side]):
            return None
        below = c.pos[2] < data.geom_xpos[rung, 2]
        if below != (group == 0):
            return None
        return side, group, sign

    def loads(self, data, rungs):
        forces = np.zeros((2, 5))
        normals = [([], []), ([], [])]
        for i, c in enumerate(data.contact):
            ordered = self._ordered_contact(data, c, rungs)
            if ordered is None:
                continue
            side, group, sign = ordered
            mujoco.mj_contactForce(self.model, data, i, self.wrench)
            if self.wrench[0] < LOADED_N:
                continue
            forces[side, group] += self.wrench[0]
            normals[side][int(group != 0)].append(sign * c.frame[:3])
        for side, (thumb, fingers) in enumerate(normals):
            if (
                thumb
                and fingers
                and np.min(np.array(thumb) @ np.array(fingers).T) >= -0.5
            ):
                forces[side, 0] = 0
        return forces

    def _preview_start(self, data, command):
        mujoco.mj_copyData(self.preview, self.model, data)
        self.preview.ctrl[:] = command

    def _period(self, rungs, stride):
        low = np.full((2, 5), np.inf)
        for _ in range(20 // stride):
            mujoco.mj_step(self.model, self.preview, nstep=stride)
            np.minimum(low, self.loads(self.preview, rungs), out=low)
        return low

    def minimum_loads(self, data, command, rungs, *, stride=1):
        """Minimum normal force per side and anatomical digit across the next 20 ms."""
        self._preview_start(data, command)
        return self._period(rungs, stride)

    def directions(self, data, side, weakest):
        arms, digits = self.arms[side], self.digits[side]
        hand = np.r_[arms, digits]
        for digit in [0, 1] if weakest == 0 else [weakest + 1]:
            v = np.zeros(len(hand))
            v[7 + digit] = 1
            yield hand, v
            yield hand, -v
        J, W = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, data, J, W, self.sites[side])
        jac = np.vstack((J, W))[:, self.dofs[arms]]
        for col in np.linalg.pinv(jac, rcond=0.012).T:
            v = np.r_[col / max(np.max(abs(col)), 1e-10), np.zeros(6)]
            yield hand, v
            yield hand, -v
        for col in np.eye(7):
            yield hand, np.r_[col, np.zeros(6)]
            yield hand, np.r_[-col, np.zeros(6)]

    def forecast(self, data, command, rungs, planted):
        immediate = self.minimum_loads(data, command, rungs)
        # The first period matches physical execution. Predict one more period at
        # constant target to catch contacts about to unload at the next tick.
        low = np.minimum(immediate, self._period(rungs, 2))
        scores = np.minimum(low[planted], self.reserve_N)
        return (
            min(0.25, immediate[planted].min()),
            min(self.reserve_N, low[planted].min()),
            scores.sum(),
            np.minimum(immediate[planted], self.reserve_N).sum(),
        ), low

    def command(self, data, nominal, rungs):
        """Only modify the servo targets of contact-assigned hands, respecting native slew."""
        planted = np.asarray(rungs) > 0
        if not planted.any():
            return nominal.copy()
        step = 0.02 * COMMAND_RATE_RAD_S
        best = nominal.copy()
        rank, low = self.forecast(data, best, rungs, planted)
        if rank[1] >= self.reserve_N:
            self.last_correction[:] = 0.0
            return best
        for side in np.flatnonzero(planted & (np.min(low, axis=1) < self.reserve_N)):
            groups = self.directions(data, side, np.argmin(low[side]))
            hand = np.r_[self.arms[side], self.digits[side]]
            keep = self.last_correction[hand]
            rng = self.random
            random = [(hand, v) for v in rng.uniform(-1, 1, (48, len(hand)))]
            options = [(hand, keep / step), *groups, *random]
            for ids, direction in options:
                c = best.copy()
                desired = nominal[ids] + step * direction
                c[ids] = np.clip(
                    np.clip(desired, *self.bounds[ids].T),
                    data.ctrl[ids] - step,
                    data.ctrl[ids] + step,
                )
                proposed, _ = self.forecast(data, c, rungs, planted)
                if proposed > rank:
                    best, rank = c, proposed
                    if rank[1] >= self.reserve_N:
                        break
        self.last_correction = best - nominal
        return best


class SupportHandSeat:
    """Seat a planted O6 thumb on the flat underside while both feet carry load."""

    def __init__(self, feedback, data, *, side):
        self.feedback = feedback
        self.site = feedback.sites[side]
        self.arms = feedback.arms[side]
        self.digits = feedback.digits[side]
        self.address = feedback.model.jnt_qposadr[
            feedback.model.actuator_trnid[self.digits, 0]
        ]
        self.launch = data.ctrl.copy()
        self.position = data.site_xpos[self.site].copy()
        self.orientation = data.site_xmat[self.site].reshape(3, 3).copy()
        self.integral = np.zeros(len(self.arms))

    def command(self, data, elapsed):
        """20 ms control tick with a 1.8 s digit-preload ramp at a fixed wrist pose."""
        model = self.feedback.model
        jp = np.zeros((3, model.nv))
        jr = np.zeros_like(jp)
        mujoco.mj_jacSite(model, data, jp, jr, self.site)
        jac = np.vstack((jp, jr))[:, self.feedback.dofs[self.arms]]
        rot = Rotation.from_matrix(
            self.orientation @ data.site_xmat[self.site].reshape(3, 3).T
        )
        error = np.r_[self.position - data.site_xpos[self.site], rot.as_rotvec()]
        correction = np.linalg.lstsq(jac, error, rcond=0.012)[0]
        self.integral = np.clip(self.integral + 0.02 * correction, -0.18, 0.18)
        command = self.launch.copy()
        command[self.arms] += 3 * correction + 2 * self.integral
        goal = data.qpos[self.address] + np.array(
            [0.105, 0, 0.045, 0.045, 0.045, 0.045]
        )
        goal[1] = 0.50
        u = np.clip(elapsed / 1.8, 0.0, 1.0)
        ramp = u * u * (3 - 2 * u)
        command[self.digits] += ramp * (goal - self.launch[self.digits])
        command = np.clip(command, *self.feedback.bounds.T)
        step = 0.02 * COMMAND_RATE_RAD_S
        return data.ctrl + np.clip(command - data.ctrl, -step, step)
