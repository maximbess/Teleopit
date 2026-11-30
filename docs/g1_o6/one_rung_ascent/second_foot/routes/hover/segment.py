"""Build and check the incremental swing from the continuous 20.240 s hover."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import BPoly
from scipy.optimize import least_squares, linprog
from scipy.spatial.transform import Rotation

from scripts.g1_o6_ascent_check import Geometry
from scripts.g1_o6_second_foot_route_check import SweptClearance, certified_distance
from scripts.g1_o6_second_foot_routes import SwingIK
from teleopit.sim.g1_o6.posture import world_vertices
from teleopit.sim.g1_o6_support.ascent_launch import load_launch_model
from teleopit.sim.g1_o6_support.ladder_campaign import file_hash


def mesh_box_plane(model, data, a, b):
    """Find a separating direction, then certify it against every hull vertex."""
    box = (a, b) if model.geom_type[a] == mujoco.mjtGeom.mjGEOM_BOX else (b, a)
    box, mesh = box
    if model.geom_type[box] != mujoco.mjtGeom.mjGEOM_BOX:
        return 0.0
    size = model.geom_size[box]
    pts = (world_vertices(model, data, mesh) - data.geom_xpos[box]) @ data.geom_xmat[
        box
    ].reshape(3, 3)
    # In the box frame, minimize the uniform expansion that touches the mesh.
    # The dual supplies a direction; only a direct support-plane gap is trusted.
    fit = linprog(
        np.r_[np.zeros(len(pts)), 1],
        A_ub=np.c_[np.r_[pts.T, -pts.T], -np.ones(6)],
        b_ub=np.tile(size, 2),
        A_eq=[np.r_[np.ones(len(pts)), 0]],
        b_eq=[1],
    )
    if not fit.success:
        raise ValueError(f"Unable to obtain separation direction: {fit.message}")
    weights = fit.ineqlin.marginals
    direction = weights[3:] - weights[:3]
    norm = np.linalg.norm(direction)
    return (
        float((np.min(pts @ direction) - size @ abs(direction)) / norm) if norm else 0.0
    )


def verify(model, geom, pairs, curve, state, addr, site, seconds):
    a, b = pairs.a, pairs.b
    best = 0.2
    witness = None
    telemetry = []
    contacts = 0
    for j in range(round(seconds * 1000) + 1):
        t = j * 0.001
        q = state["qpos"].copy()
        q[addr] = curve(t)
        geom.update(q)
        d = geom.data
        rot = d.geom_xmat.reshape(-1, 3, 3)
        center = d.geom_xpos + np.einsum("gij,gj->gi", rot, model.geom_aabb[:, :3])
        radius = np.einsum("gij,gj->gi", abs(rot), model.geom_aabb[:, 3:])
        lower = np.max(abs(center[a] - center[b]) - radius[a] - radius[b], axis=1)
        plane = model.geom_type[b] == mujoco.mjtGeom.mjGEOM_PLANE
        lower[plane] = -np.inf
        cand = np.flatnonzero(lower < best)
        for i in cand[np.argsort(lower[cand])]:
            if lower[i] >= best:
                break
            gap, method = certified_distance(model, d, a[i], b[i])
            if gap < best and method != "native":
                gap = max(gap, mesh_box_plane(model, d, a[i], b[i]))
            if gap < best:
                best = gap
                witness = {
                    "time_rel_s": t,
                    "gap_m": gap,
                    "pair": [model.geom(a[i]).name, model.geom(b[i]).name],
                    "method": method,
                }
        rows, other = geom.contacts()
        if other or set(rows) - {(0, 7), (1, 7), (3, 3)}:
            contacts += 1
        if j % 20 == 0:
            telemetry.append(
                np.r_[
                    float(state["time"]) + t,
                    d.site_xpos[site],
                    q[addr],
                    q[addr] - state["qpos"][addr],
                ]
            )
    if best < 0.005 or contacts:
        raise ValueError(
            f"Incremental route fails geometry: {witness}, {contacts} unintended samples"
        )
    return np.array(telemetry), witness


def build(state_path, out):
    model = load_launch_model()
    with np.load(state_path) as source:
        state = dict(source)
    geom = Geometry(model)
    geom.update(state["qpos"])
    d = geom.data
    d.qvel[:] = state["qvel"]
    ik = SwingIK(model, d.qpos)
    site = ik.site
    start = Rotation.from_matrix(d.site_xmat[site].reshape(3, 3))
    pos = d.site_xpos[site].copy()
    jac = np.zeros((6, model.nv))
    mujoco.mj_jacSite(model, d, jac[:3], jac[3:], site)
    twist = jac @ d.qvel
    qdot = np.linalg.solve(jac[:, ik.dofs], twist)
    goal = pos + ik.frame @ np.array([0.010, 0, 0.035])
    orientation = Rotation.from_rotvec(ik.frame[:, 2] * np.deg2rad(2)) * start

    def residual(joints):
        ik.pose(joints)
        current = Rotation.from_matrix(ik.data.site_xmat[site].reshape(3, 3))
        return np.r_[
            ik.data.site_xpos[site] - goal,
            0.2 * (current * orientation.inv()).as_rotvec(),
        ]

    result = least_squares(residual, ik.joints0, bounds=ik.bounds, gtol=1e-13)
    if np.linalg.norm(result.fun) > 1e-7:
        raise ValueError("Missed incremental waypoint")
    seconds = 0.82
    curve = BPoly.from_derivatives(
        [0, seconds],
        [[ik.joints0, qdot, np.zeros(6)], [result.x, np.zeros(6), np.zeros(6)]],
    )
    samples, witness = verify(
        model, geom, SweptClearance(model, geom), curve, state, ik.addr, site, seconds
    )
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "segment.npz",
        time=samples[:, 0],
        sole_xyz=samples[:, 1:4],
        swing_q=samples[:, 4:10],
        swing_delta_rad=samples[:, 10:16],
    )
    native_time = np.arange(821) * 0.001
    poses = curve(native_time)
    report = {
        "start_s": float(state["time"]),
        "duration_s": seconds,
        "state_sha256": file_hash(state_path),
        "start_sole_xyz_m": pos.tolist(),
        "goal_sole_xyz_m": goal.tolist(),
        "initial_world_twist": twist.tolist(),
        "end_joint_delta_rad": (result.x - ik.joints0).tolist(),
        "joint_limit_margin_rad": float(
            np.min(np.minimum(poses - ik.bounds[0], ik.bounds[1] - poses))
        ),
        "peak_swing_speed_rad_s": float(np.max(abs(curve(native_time, 1)))),
        "worst_pair_clearance": witness,
        "native_geometry_samples": len(native_time),
        "unintended_geometry_samples": 0,
    }
    (out / "geometry.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("state", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    print(build(a.state, a.out))
