"""World-frame foot and pelvis targets and a quasi-static G6 support screen."""

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.optimize import linprog

from teleopit.sim.g1_o6.diagnostics import region

from .pose_contacts import FINGERS, LOADED_N, contact_group

LIMBS = ("left_hand", "right_hand", "left_foot", "right_foot")
# Largest upward reaction while the hand was classified as grasping in either
# free_{left,right}_1/release/physics.npz of rung7_redistribution_verified.
TESTED_HAND_UPWARD_N = np.array([8.318818901514334, 6.928822474339082])
TESTED_HAND_LOWER_N = np.array([-0.42518948610008916, -1.942065690590451])


def _rung(number):
    return f"left_ladder_rung_{number:02d}"


def _foot_tip_x(model, data, side):
    tips = []
    for i in range(model.ngeom):
        if model.geom(i).name.startswith(side + "_foot_") and model.geom(
            i
        ).name.endswith("_collision"):
            mesh = model.geom_dataid[i]
            start = model.mesh_vertadr[mesh]
            vertices = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
            tips.append(data.geom_xpos[i, 0] + np.max(vertices @ data.geom_xmat[i, :3]))
    return max(tips)


class FeetPlan:
    """Preserve measured sole orientation and retain its initial tread-relative patch."""

    def __init__(self, model, data):
        source, dest = data.geom(_rung(2)), data.geom(_rung(3))
        self.pitch = dest.xpos - source.xpos
        self.pelvis = data.body("pelvis").xpos.copy()
        self.com = data.body("pelvis").subtree_com.copy()
        self.sites = {}
        self.paths = {}
        for side in ("left", "right"):
            site = data.site(side + "_foot")
            self.sites[side] = site.xpos.copy(), site.xmat.reshape(3, 3).copy()
            # Move the furthest toe behind the upper tread before crossing it.
            front = dest.xpos[0] - model.geom(_rung(3)).size[0]
            retreat = min(0.0, front - 0.015 - _foot_tip_x(model, data, side))
            above = self.pitch + [0.0, 0.0, 0.02]
            self.paths[side] = np.array(
                [
                    np.zeros(3),
                    [retreat, 0.0, 0.035],
                    [retreat, 0.0, above[2]],
                    above,
                    self.pitch,
                ]
            )

    def sole(self, side, progress):
        if not 0 <= progress <= 1:
            raise ValueError("foot progress must lie in [0, 1]")
        knots = (0.0, 0.25, 0.60, 0.75, 1.0)
        index = min(np.searchsorted(knots, progress, side="right") - 1, len(knots) - 2)
        u = (progress - knots[index]) / (knots[index + 1] - knots[index])
        blend = u**3 * (10.0 + u * (-15.0 + 6.0 * u))
        start, end = self.paths[side][index : index + 2]
        position, rotation = self.sites[side]
        return position + start + blend * (end - start), rotation.copy()

    def body(self, rise, swing_side=None, shift=0.0):
        """Pelvis and COM references with XYZ tracking bands; evaluate each IK pose for feasibility."""
        if not (0 <= rise <= 1 and 0 <= shift <= 1):
            raise ValueError("rise and shift must lie in [0, 1]")
        delta = rise * self.pitch
        if swing_side is not None:
            stance = {"left": "right", "right": "left"}[swing_side]
            direction = np.sign(self.sites[stance][0][1] - self.pelvis[1])
            delta += shift * np.array([0.0, 0.075 * direction, -0.015])
        return self.pelvis + delta, self.com + delta, np.array([0.020, 0.020, 0.020])


def _tangent_map(model):
    """Map free-root and motor-joint motion into the G1/O6 model's coupled DOFs."""
    projection = np.zeros((model.nv, 6 + model.nu))
    projection[:6, :6] = np.eye(6)
    motors = model.actuator_trnid[:, 0]
    projection[model.jnt_dofadr[motors], 6 + np.arange(model.nu)] = 1.0
    for eq, (passive, active) in enumerate(zip(model.eq_obj1id, model.eq_obj2id)):
        polynomial = model.eq_data[eq, :5]
        if model.eq_type[eq] != mujoco.mjtEq.mjEQ_JOINT or np.any(polynomial[2:]):
            raise ValueError("expected internal linear O6 joint equalities")
        projection[model.jnt_dofadr[passive]] = (
            polynomial[1] * projection[model.jnt_dofadr[active]]
        )
    return projection


@dataclass
class Patch:
    limb: str
    group: str
    position: np.ndarray
    frame: np.ndarray
    friction: float
    rays: np.ndarray
    jacobian: np.ndarray


def _foot_bounds(caps, bounds):
    if caps is None:
        return bounds
    if bounds is not None:
        raise ValueError("supply caps or lower/upper foot-load bounds")
    return [(None, cap) for cap in caps]


def _vertical_row(patches, limb):
    return np.concatenate([p.rays[:, 2] * (p.limb == limb) for p in patches])


def _foot_load_rows(patches, bounds):
    for limb, (floor, cap) in zip(LIMBS[2:], bounds, strict=True):
        vertical = np.r_[_vertical_row(patches, limb), 0.0]
        for value, sign in ((cap, 1.0), (floor, -1.0)):
            if value is not None:
                yield sign * vertical, sign * value


def _load_bounds(patches, targets, foot_caps):
    """Normal load for each required grasp digit and sole, plus any unload caps."""
    limbs = np.array([p.limb for p in patches])
    groups = np.array([p.group for p in patches])
    rows, bounds = [], []
    for limb in targets:
        for group in FINGERS if limb.endswith("_hand") else ("sole",):
            selected = (limbs == limb) & (groups == group)
            rows.append(np.r_[-np.repeat(selected, 4).astype(float), 0.0])
            bounds.append(-LOADED_N)
    if foot_caps is not None:
        for row, value in _foot_load_rows(patches, foot_caps):
            rows.append(row)
            bounds.append(value)
    return rows, bounds


def _com_halfwidth(fixed_rows, fixed_rhs, balance, bias, root_rotation, upward):
    """Bracket planar gravity line of action, with this pose's articulated gravity loads fixed.

    Four LPs maximize distance along the square's diagonals. Convexity then
    covers the square interior. Footprint and orientation remain at this pose.
    """
    widths = []
    for x, y in ((-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)):
        moment = root_rotation.T @ np.cross([x, y, 0.0], upward)
        equality = np.c_[balance, -np.r_[np.zeros(3), moment]]
        result = linprog(
            np.r_[np.zeros(balance.shape[1]), -1.0],
            A_eq=equality,
            b_eq=bias[:6],
            A_ub=np.c_[fixed_rows, np.zeros(len(fixed_rows))],
            b_ub=fixed_rhs,
            bounds=(0.0, None),
            method="highs",
        )
        if not result.success:
            return None
        widths.append(result.x[-1])
    return float(min(widths))


def _balance(dynamics, bias, limits, patches, targets, foot_caps, corridor):
    """Find torque reserve and the minimum exceedance of historical signed hand reactions."""
    n = dynamics.shape[1]
    lower, upper = limits.T
    # tau = bias - J^T f, lower * utilization <= tau <= upper * utilization.
    rows, rhs = _load_bounds(patches, targets, foot_caps)
    rows = np.vstack([np.c_[dynamics[6:], lower], np.c_[-dynamics[6:], -upper], rows])
    rhs = np.r_[bias[6:], -bias[6:], rhs]
    equality = np.c_[dynamics[:6], np.zeros(6)]
    score = np.r_[np.full(n, 1.0e-8), 1.0]
    solve = {
        "A_eq": equality,
        "b_eq": bias[:6],
        "bounds": (0.0, None),
        "method": "highs",
    }
    solution = linprog(score, A_ub=rows, b_ub=rhs, **solve)
    if not solution.success or solution.x[-1] > 1.0 + 1.0e-8:
        return solution, None, None

    # Impose the actual motor limits. Minimize the common slack in N added to
    # the signed left/right hand load envelopes, independently of torque ranking.
    vertical = [_vertical_row(patches, h) for h in LIMBS[:2]]
    hands = np.r_[vertical, -np.array(vertical)]
    signed_limits = np.r_[TESTED_HAND_UPWARD_N, -TESTED_HAND_LOWER_N]
    over = linprog(
        np.r_[np.zeros(n), 1.0],
        A_ub=np.vstack(
            [np.c_[rows[:, :-1], np.zeros(len(rows))], np.c_[hands, -np.ones(4)]]
        ),
        b_ub=np.r_[rhs - rows[:, -1], signed_limits],
        **solve,
    )
    if not over.success:
        return solution, None, None
    excess = float(over.x[-1])
    best = linprog(
        score,
        A_ub=np.vstack([rows, np.c_[hands, np.zeros(4)]]),
        b_ub=np.r_[rhs, signed_limits + excess + 1.0e-7],
        **solve,
    )
    width = None
    if corridor is not None:
        width = _com_halfwidth(
            np.vstack([rows[:, :-1], hands]),
            np.r_[rhs - rows[:, -1], signed_limits + excess + 1.0e-7],
            dynamics[:6],
            bias,
            *corridor,
        )
    return (best if best.success else solution), excess, width


class StaticSupport:
    """Solve gravity equilibrium at actual intended patches with a four-ray inscribed friction cone.

    A coupled-joint tangent map eliminates internal O6 constraint reactions.
    The first six generalized equilibrium rows enforce force and moment balance.
    The remaining rows determine the required servo torques. The optimization
    finds peak torque utilization, allowing overload to quantify failed poses.
    """

    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)
        self.projection = _tangent_map(model)
        self.regions = [region(model, b) for b in model.geom_bodyid]
        gear = model.actuator_gear[:, 0]
        self.limits = np.sort(model.actuator_forcerange * gear[:, None], axis=1)

    def _patches(self, rungs):
        targets = {
            limb: self.model.geom(_rung(r)).id for limb, r in zip(LIMBS, rungs) if r > 0
        }
        patches = []
        for contact in self.data.contact:
            if contact.dist > 0:
                continue
            a, b = contact.geom
            for robot, rung, sign in ((b, a, 1.0), (a, b, -1.0)):
                limb = self.regions[robot]
                if targets.get(limb) == rung:
                    frame = sign * contact.frame.reshape(3, 3)
                    tangent = frame[1:] * contact.friction[:2, None]
                    rays = frame[0] + np.array(
                        [tangent[0], -tangent[0], tangent[1], -tangent[1]]
                    )
                    jac = np.empty((3, self.model.nv))
                    mujoco.mj_jac(
                        self.model,
                        self.data,
                        jac,
                        None,
                        contact.pos,
                        self.model.geom_bodyid[robot],
                    )
                    body_name = self.model.body(self.model.geom_bodyid[robot]).name
                    group = (
                        contact_group(body_name) if limb.endswith("_hand") else "sole"
                    )
                    patches.append(
                        Patch(
                            limb,
                            group,
                            contact.pos.copy(),
                            frame,
                            contact.friction[0],
                            rays,
                            rays @ jac @ self.projection,
                        )
                    )
        return targets, patches

    @staticmethod
    def _patch_receipt(targets, patches):
        return {
            "feasible": False,
            "missing_supports": sorted(set(targets) - {p.limb for p in patches}),
            "patches": {
                limb: [p.position.tolist() for p in patches if p.limb == limb]
                for limb in targets
            },
            "patch_records": [
                (p.limb, p.group, *p.position, *p.frame[0], float(p.friction))
                for p in patches
            ],
        }

    def evaluate(
        self,
        data,
        rungs,
        foot_load_caps_N=None,
        *,
        com_corridor=False,
        foot_load_bounds_N=None,
    ):
        """Screen one pose. Optional [LF, RF] signed Fz bounds prescribe loading ramps."""
        if len(rungs) != len(LIMBS):
            raise ValueError("rungs must specify LH, RH, LF, RF")
        foot_load_bounds_N = _foot_bounds(foot_load_caps_N, foot_load_bounds_N)
        self.data.qpos[:] = data.qpos
        mujoco.mj_forward(self.model, self.data)
        targets, patches = self._patches(rungs)
        result = self._patch_receipt(targets, patches)
        if result["missing_supports"] or not patches:
            return result

        # Each nonnegative ray coefficient is a normal load in N.
        dynamics = np.concatenate([p.jacobian for p in patches]).T
        bias = self.projection.T @ (self.data.qfrc_bias - self.data.qfrc_passive)
        pelvis = self.data.body("pelvis")
        corridor = None
        if com_corridor:
            upward = -self.model.body_subtreemass[pelvis.id] * self.model.opt.gravity
            corridor = (pelvis.xmat.reshape(3, 3), upward)
        optimized, excess, width = _balance(
            dynamics, bias, self.limits, patches, targets, foot_load_bounds_N, corridor
        )
        result["solver"] = optimized.message
        if optimized.success:
            result.update(
                self._witness(optimized.x[:-1], patches, dynamics, bias, excess)
            )
        if com_corridor:
            result["com_lateral_foreaft_halfwidth_m"] = width
        return result

    def _witness(self, coefficients, patches, dynamics, bias, excess):
        coeffs = coefficients.reshape(-1, 4)
        limbs = np.array([p.limb for p in patches])
        forces = np.array([c @ p.rays for c, p in zip(coeffs, patches)])
        loads = np.array([forces[limbs == limb].sum(axis=0) for limb in LIMBS])
        torque = bias[6:] - dynamics[6:] @ coeffs.ravel()
        utilization = np.maximum(torque / self.limits[:, 0], torque / self.limits[:, 1])
        worst = np.argmax(utilization)
        friction = [
            p.friction * (f @ p.frame[0]) - np.linalg.norm(p.frame[1:] @ f)
            for p, f in zip(patches, forces)
        ]
        pelvis = self.data.body("pelvis")
        com = pelvis.subtree_com
        moment = np.cross(np.array([p.position for p in patches]) - com, forces).sum(
            axis=0
        )
        return {
            "feasible": bool(utilization[worst] <= 1.0 + 1.0e-8),
            "force_world_N": loads.tolist(),
            "actuator_torque_Nm": torque.tolist(),
            "moment_residual_Nm": float(np.linalg.norm(moment)),
            "force_residual_N": float(
                np.linalg.norm(
                    loads.sum(axis=0)
                    + self.model.body_subtreemass[pelvis.id] * self.model.opt.gravity
                )
            ),
            "friction_margin_N": float(min(friction)),
            "torque_margin_fraction": float(1.0 - utilization[worst]),
            "limiting_joint": self.model.joint(
                self.model.actuator_trnid[worst, 0]
            ).name,
            "tested_upward_hand_margin_N": (
                TESTED_HAND_UPWARD_N - loads[:2, 2]
            ).tolist(),
            "tested_lower_hand_margin_N": (loads[:2, 2] - TESTED_HAND_LOWER_N).tolist(),
            "minimum_required_hand_excess_N": excess,
        }
