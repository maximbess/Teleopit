"""Contact measurements and assistance audit for a fresh floating G6 simulation."""

import mujoco
import numpy as np

from teleopit.sim.g1_o6.diagnostics import region
from teleopit.sim.g1_o6_support.pose_contacts import FINGERS, LOADED_N, contact_group
from teleopit.sim.g1_o6_support.regrasp_measure import SUPPORTS
from teleopit.sim.o6_grasp.diagnostics import point_velocity

START = np.array([7, 7, 2, 2])
END = START + 1
DT = 0.001


def hand_side(body_name):
    for k, side in enumerate(("left", "right")):
        if body_name.startswith((side + "_o6_", side + "_wrist_")):
            return k
    return -1


class AssistanceAudit:
    """Sample external inputs at both sides of each native integration step."""

    columns = (
        "qfrc_applied_absmax",
        "xfrc_applied_absmax",
        "root_actuator_force_absmax",
        "active_equality_count",
        "equality_row_count",
        "unexpected_equality_rows",
        "inactive_finger_equalities",
    )

    def __init__(self, model):
        self.model = model
        self.rows = []
        self.pairs = [
            (model.joint(a).name, model.joint(b).name)
            for a, b in zip(model.eq_obj1id, model.eq_obj2id, strict=True)
        ]
        self.physical_model = all(
            (
                model.nmocap == 0,
                model.ntendon == 0,
                not np.any(model.body_gravcomp),
                model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE,
                not model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_GRAVITY,
                np.array_equal(model.opt.gravity, [0, 0, -9.81]),
                model.neq == 10,
                np.all(model.eq_type == mujoco.mjtEq.mjEQ_JOINT),
                all("_o6_" in a and "_o6_" in b for a, b in self.pairs),
            )
        )
        self.equality_ids = np.arange(model.neq)
        self.maximum_absolute_joint_constraint_force = 0.0

    def step(self, data):
        before_q = np.max(abs(data.qfrc_applied))
        before_x = np.max(abs(data.xfrc_applied))
        mujoco.mj_step(self.model, data)
        mask = data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY
        ids = data.efc_id[mask]
        self.rows.append(
            (
                max(before_q, np.max(abs(data.qfrc_applied))),
                max(before_x, np.max(abs(data.xfrc_applied))),
                np.max(abs(data.qfrc_actuator[:6])),
                np.count_nonzero(data.eq_active),
                len(ids),
                np.count_nonzero(~np.isin(ids, self.equality_ids)),
                len(self.equality_ids) - len(np.intersect1d(self.equality_ids, ids)),
            )
        )
        self.maximum_absolute_joint_constraint_force = max(
            self.maximum_absolute_joint_constraint_force,
            np.max(abs(data.efc_force[mask]), initial=0.0),
        )

    def result(self):
        values = np.array(self.rows)
        expected = np.array([0, 0, 0, 10, 10, 0, 0])
        bad = np.flatnonzero(np.any(values != expected, axis=1))
        return {
            "passed": bool(self.physical_model and not len(bad)),
            "steps": len(values),
            "first_bad_step": int(bad[0]) if len(bad) else None,
            "gravity_m_s2": self.model.opt.gravity.tolist(),
            "per_step_columns": list(self.columns),
            "min": values.min(axis=0).tolist(),
            "max": values.max(axis=0).tolist(),
            "allowed_internal_couplings": self.pairs,
            "max_internal_joint_equality_absforce": float(
                self.maximum_absolute_joint_constraint_force
            ),
            "method": "One reset and command-only integration, including preparation. External force arrays sampled before and after every step. Active solver equality rows checked against the canonical ten internal O6 finger pairs at each step.",
        }


class ContactReader:
    """Resolve both candidate treads from the native geometry IDs at every step."""

    def __init__(self, model):
        self.model = model
        self.regions = [region(model, b) for b in model.geom_bodyid]
        limb_ids = {limb: i for i, limb in enumerate(SUPPORTS)}
        self.limbs = np.array(
            [limb_ids.get(region_name, -1) for region_name in self.regions]
        )
        self.groups = [contact_group(model.body(b).name) for b in model.geom_bodyid]
        self.hand_side = [hand_side(model.body(b).name) for b in model.geom_bodyid]
        self.rungs = {
            model.geom(f"left_ladder_rung_{r:02}").id: r for r in (2, 3, 7, 8)
        }
        self.hand_digits = [self.digit_actuators(side) for side in ("left", "right")]

    def digit_actuators(self, side):
        return [
            g
            for g in range(self.model.nu)
            if self.model.actuator(g).name.startswith(side + "_o6_")
        ]

    def read(self, d):
        p = NativePatches()
        for index, contact in enumerate(d.contact):
            self.add_contact(p, d, index, contact)
        return p.observation(d.actuator_length[self.hand_digits].copy())

    def add_contact(self, p, d, ci, c):
        a, b = (int(g) for g in c.geom)
        self.external_hand_surfaces(p, a, b)
        if self.regions[b] == "environment":
            a, b, sign = b, a, -1.0
        else:
            sign = 1.0
        k = int(self.limbs[b])
        r = self.rungs.get(a, -1)
        wrench = np.zeros(6)
        mujoco.mj_contactForce(self.model, d, ci, wrench)
        if k < 0 or r not in (START[k], END[k]):
            if wrench[0] >= 1.0:
                p.wrong.append((self.model.geom(a).name, self.model.geom(b).name))
            return
        s = int(r - START[k])
        rotation = c.frame.reshape(3, 3)
        p.touched[k, s] = True
        p.force[k, s] += sign * rotation.T @ wrench[:3]
        p.peaks[k, s] = max(p.peaks[k, s], wrench[0])
        if k < 2 and self.groups[b] in FINGERS:
            p.group_forces[k, s, FINGERS.index(self.groups[b])] += wrench[0]
        if wrench[0] < LOADED_N:
            return
        self.add_loaded(p, d, c, a, b, k, s, sign, wrench)

    def external_hand_surfaces(self, p, a, b):
        external = "environment" in (self.regions[a], self.regions[b])
        sides = self.hand_side if external else self.limbs
        if sides[a] == sides[b]:
            return
        for hand_geom, other in ((a, b), (b, a)):
            k = sides[hand_geom]
            if k in (0, 1):
                rung = self.rungs.get(other, -1)
                p.foreign_hand[k] |= np.array([START[k], END[k]]) != rung

    def add_loaded(self, p, d, c, a, b, k, s, sign, wrench):
        p.loaded[k, s] = True
        rotation = c.frame.reshape(3, 3)
        velocity = point_velocity(
            self.model, d, c.pos, self.model.geom_bodyid[b]
        ) - point_velocity(self.model, d, c.pos, self.model.geom_bodyid[a])
        p.slip[k, s] = max(p.slip[k, s], np.linalg.norm((rotation @ velocity)[1:]))
        normal = sign * rotation[0]
        if k >= 2:
            local = d.geom_xmat[a].reshape(3, 3).T @ (c.pos - d.geom_xpos[a])
            size = self.model.geom_size[a]
            p.top[k - 2, s] |= (
                normal[2] > 0.5
                and abs(local[2] - size[2]) <= 0.003
                and np.all(abs(local[:2]) <= size[:2] + 0.001)
            )
        elif self.groups[b] in FINGERS:
            j = FINGERS.index(self.groups[b])
            p.ordered[k, s, j] |= (c.pos[2] - d.geom_xpos[a, 2]) * (
                -1 if j == 0 else 1
            ) > 0
            p.normals[k][s][int(j > 0)].append(normal.copy())


class NativePatches:
    def __init__(self):
        self.force = np.zeros((4, 2, 3))
        self.loaded = np.zeros((4, 2), bool)
        self.touched = np.zeros((4, 2), bool)
        self.top = np.zeros((2, 2), bool)
        self.slip = np.zeros((4, 2))
        self.group_forces = np.zeros((2, 2, 5))
        self.ordered = np.zeros((2, 2, 5), bool)
        self.normals = [[([], []) for _ in range(2)] for _ in range(2)]
        self.wrong = []
        self.peaks = np.zeros((4, 2))
        self.foreign_hand = np.zeros((2, 2), bool)

    def observation(self, encoders):
        grasp = np.zeros((2, 2), bool)
        for k in (0, 1):
            for s in (0, 1):
                thumb, other = self.normals[k][s]
                grasp[k, s] = bool(
                    self.ordered[k, s].all()
                    and thumb
                    and other
                    and np.min(np.asarray(thumb) @ np.asarray(other).T) < -0.5
                )
        grasp &= ~self.foreign_hand
        stable = self.loaded & (self.slip < 0.02)
        stable[:2] &= grasp
        stable[2:] &= self.top & (self.force[2:, :, 2] > LOADED_N)
        return {
            "force": self.force,
            "loaded": self.loaded,
            "touched": self.touched,
            "stable": stable,
            "slip": self.slip,
            "grasp": grasp,
            "ordered": self.ordered,
            "digit_force": self.group_forces,
            "peaks": self.peaks,
            "wrong": self.wrong,
            "encoders": encoders,
        }
