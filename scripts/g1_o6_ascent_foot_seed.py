"""Reconstruct the right-foot-first IK seed and its three-contact equilibrium witnesses."""

import argparse
from itertools import product
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

from teleopit.sim.g1_o6.diagnostics import region
from teleopit.sim.g1_o6_support.ascent import WholeBody, launch
from teleopit.sim.g1_o6_support.ascent_feet import FeetPlan, StaticSupport
from teleopit.sim.g1_o6_support.ascent_launch import load_launch_model

DEST = Path("docs/g1_o6/one_rung_ascent/seeds/right_foot.npz")
# Terminal branch found by bounded multi-start IK. Coordinates are root XYZ
# displacement and local rotation vector relative to launch, then joint angles
# in WholeBody.joints order. All four site poses are imposed again by the solver.
MIXED = np.array(
    [
        -0.067702586,
        0.002997922,
        0.021409916,
        -0.279474453,
        0.228154490,
        -0.433703060,
        -0.401306325,
        0.534548694,
        0.229300467,
        0.004720020,
        0.158125473,
        -0.080517074,
        -1.506392265,
        0.447446073,
        -0.283126421,
        1.227096854,
        -0.091416078,
        -0.015201901,
        0.558496269,
        0.279747220,
        0.452456353,
        -2.695585144,
        0.626647261,
        0.164826382,
        1.144100839,
        -0.247333675,
        -0.356086790,
        -0.577688112,
        -2.884196216,
        -0.721835211,
        -0.140968701,
        1.303540124,
        0.029099603,
        -0.380714467,
        0.680983833,
    ]
)


def ladder_contact_rows(model, regions):
    env = [
        g
        for g in range(model.ngeom)
        if regions[g] == "environment" and model.geom(g).name
    ]
    bodies = {
        model.geom_bodyid[g] for g in range(model.ngeom) if regions[g] != "environment"
    }
    # Only this scratch model enrolls positive-distance ladder proximity contacts.
    for g in env:
        if "ladder_" in model.geom(g).name:
            model.geom_margin[g] = 0.008
    return {(g, body): i for i, (g, body) in enumerate(product(env, sorted(bodies)))}


class SeedIK:
    def __init__(self, model, initial):
        self.body = WholeBody(model, initial)
        self.model, self.initial = model, initial
        data = self.body.data
        mujoco.mj_forward(model, data)
        self.plan = FeetPlan(model, data)
        self.targets = [
            (data.site_xpos[i].copy(), data.site_xmat[i].reshape(3, 3).copy())
            for i in self.body.sites
        ]
        self.regions = [region(model, b) for b in model.geom_bodyid]
        self.pairs = ladder_contact_rows(model, self.regions)
        self.allowed = {
            "left_hand": "left_ladder_rung_07",
            "right_hand": "left_ladder_rung_07",
            "left_foot": "left_ladder_rung_02",
        }
        joint_bounds = model.jnt_range[self.body.joints]
        self.bounds = (
            np.r_[[-0.5, -0.5, -0.4, -1.8, -1.5, -1.6], joint_bounds[:, 0]],
            np.r_[[0.5, 0.5, 0.4, 1.8, 1.5, 1.6], joint_bounds[:, 1]],
        )
        self.cached = None

    def constraints(self, coordinates):
        if self.cached is not None and np.array_equal(coordinates, self.cached[0]):
            return self.cached[1:]
        body, model = self.body, self.model
        data = body.data
        data.qpos[:] = self.initial
        root_delta = np.zeros(model.nv)
        root_delta[:6] = coordinates[:6]
        mujoco.mj_integratePos(model, data.qpos, root_delta, 1.0)
        data.qpos[body.addr] = coordinates[6:]
        mujoco.mj_forward(model, data)
        jac, error = body.task(self.targets)
        distance, distance_jac = self.ladder_clearance(len(coordinates))
        errors = np.r_[-error, distance, (coordinates - self.prefer) * self.weights]
        jacobian = np.vstack([jac, distance_jac])
        # Right Jacobian of SO(3) maps changes of the exponential coordinates
        # into the pelvis angular velocity used by MuJoCo's geometric Jacobian.
        rot = coordinates[3:6]
        angle = np.linalg.norm(rot)
        skew = np.cross(np.eye(3), rot)
        if angle > 1.0e-7:
            right = (
                np.eye(3)
                - (1 - np.cos(angle)) / angle**2 * skew
                + (angle - np.sin(angle)) / angle**3 * skew @ skew
            )
            jacobian[:, 3:6] = jacobian[:, 3:6] @ right
        jacobian = np.vstack([jacobian, np.diag(self.weights)])
        self.cached = coordinates.copy(), errors, jacobian
        return errors, jacobian

    def ladder_clearance(self, ncoords):
        body, model = self.body, self.model
        data = body.data
        distance = np.zeros(len(self.pairs))
        distance_jac = np.zeros((len(distance), ncoords))
        point_jac = np.empty((3, model.nv))
        for contact in data.contact:
            if contact.dist >= 0.002:
                continue
            a, b = contact.geom
            if self.regions[a] == "environment":
                env, robot, sign = a, b, 1.0
            elif self.regions[b] == "environment":
                env, robot, sign = b, a, -1.0
            else:
                continue
            if self.allowed.get(self.regions[robot]) == model.geom(env).name:
                continue
            link = model.geom_bodyid[robot]
            i = self.pairs[(env, link)]
            gap = contact.dist - 0.002
            if gap < distance[i]:
                distance[i] = gap
                mujoco.mj_jac(model, data, point_jac, None, contact.pos, link)
                distance_jac[i] = sign * contact.frame[:3] @ point_jac[:, body.dof]
        return distance, distance_jac

    def solve(self, previous, preferred, weights):
        self.cached = None
        self.prefer, self.weights = preferred, np.broadcast_to(weights, len(previous))
        result = least_squares(
            lambda x: self.constraints(x)[0],
            previous,
            jac=lambda x: self.constraints(x)[1],
            bounds=self.bounds,
            max_nfev=100,
            ftol=1.0e-10,
            gtol=1.0e-9,
            xtol=1.0e-10,
        )
        self.constraints(result.x)
        return result.x

    def foot(self, progress):
        self.targets[-1] = self.plan.sole("right", progress)
        self.allowed["right_foot"] = (
            "left_ladder_rung_02"
            if progress <= 0.25
            else "left_ladder_rung_03"
            if progress >= 0.75
            else None
        )


def build(out):
    model = load_launch_model()
    native = mujoco.MjData(model)
    static = StaticSupport(model)
    initial = launch()[0]
    search = SeedIK(load_launch_model(), initial)
    launch_coordinates = np.r_[np.zeros(6), initial[search.body.addr]]
    previous = MIXED.copy()
    progress = np.linspace(0.0, 1.0, 81)
    rows = []
    for p in progress[::-1]:
        search.foot(p)
        preferred = (1.0 - p) * launch_coordinates + p * MIXED
        previous = search.solve(previous, preferred, 0.0003)
        previous = search.solve(previous, previous, 0.00002)
        native.qpos[:] = search.body.data.qpos
        mujoco.mj_forward(model, native)
        result = static.evaluate(native, [7, 7, 2, 0], com_corridor=True)
        if not result["feasible"]:
            raise RuntimeError(
                f"right-foot progress {p} has no three-contact equilibrium"
            )
        if np.max(np.abs(search.body.task(search.targets)[1])) > 1.0e-5:
            raise RuntimeError(f"right-foot progress {p} missed a site target")
        rows.append(
            (
                native.qpos.copy(),
                native.body("pelvis").subtree_com.copy(),
                result["torque_margin_fraction"],
                result["minimum_required_hand_excess_N"],
                result["com_lateral_foreaft_halfwidth_m"],
            )
        )
    poses, com, torque, hand_excess, width = zip(*reversed(rows))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        progress=progress,
        qpos=poses,
        com=com,
        torque_margin_fraction=torque,
        minimum_required_hand_excess_N=hand_excess,
        com_lateral_foreaft_halfwidth_m=width,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEST)
    build(parser.parse_args().out)
