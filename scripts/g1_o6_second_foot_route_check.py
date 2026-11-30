"""Measure frozen-base scratch IK corridors at the 1 ms native geometry cadence."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from scripts.g1_o6_ascent_check import Geometry, on_tread
from scripts.g1_o6_second_foot_routes import ARCHIVE, ROUTES, START
from teleopit.sim.g1_o6.posture import geom_clearance, world_vertices
from teleopit.sim.g1_o6_support.ascent import DT, SITES
from teleopit.sim.g1_o6_support.ascent_launch import load_launch_model
from teleopit.sim.g1_o6_support.ascent_toe_landing import ToeLanding
from teleopit.sim.g1_o6_support.kinematics import collision_pair
from teleopit.sim.g1_o6_support.ladder_campaign import file_hash


def certified_distance(model, data, first, second):
    distance, method = geom_clearance(model, data, first, second, max_distance=0.31)
    if method == "native" or distance >= 0.03:
        return distance, method
    # An exact zero from the native mesh query can leave a weak separation
    # certificate. Each support plane below independently bounds separation,
    # including when the closest points lie on oblique edges.
    a, b = [world_vertices(model, data, k) for k in (first, second)]
    v = a.mean(axis=0) - b.mean(axis=0)
    for _ in range(16):
        hi = np.linalg.norm(v)
        if hi <= distance + 1e-9:
            break
        w = a[np.argmin(a @ v)] - b[np.argmax(b @ v)]
        distance = max(distance, float(w @ v / hi))
        delta = w - v
        if np.dot(delta, delta) < 1e-16:
            break
        v += np.clip(-v @ delta / (delta @ delta), 0.0, 1.0) * delta
    return distance, "separating_plane_lower_bound"


class SweptClearance:
    """AABB lower bounds discard only pairs unable to improve a measured minimum."""

    def __init__(self, model, geometry):
        self.model, self.data = model, geometry.data
        names = geometry.names

        def leg(side, k):
            return names[k].startswith(
                tuple(
                    side + "_" + part for part in ("foot_", "ankle_", "hip_", "knee_")
                )
            )

        left = [k for k in range(model.ngeom) if leg("left", k)]
        self.a, self.b = np.array(
            [
                (k, j)
                for k in left
                for j in range(model.ngeom)
                if collision_pair(model, k, j)
            ]
        ).T
        dest = model.geom("left_ladder_rung_03").id
        foot = np.isin(self.a, geometry.geoms[2])
        self.groups = {
            "whole_leg_traverse": np.ones(len(foot), dtype=bool),
            "foot_traverse": foot,
            "whole_leg_unintended": ~(foot & (self.b == dest)),
            "thigh_knee_to_ladder": np.array(
                [
                    ("left_knee_" in names[k] or "left_hip_yaw_" in names[k])
                    and "ladder_" in names[j]
                    for k, j in zip(self.a, self.b)
                ]
            ),
            "moving_leg_to_right_leg": np.array([leg("right", j) for j in self.b]),
            "moving_leg_to_rails": np.array(
                ["ladder_rail_" in names[j] for j in self.b]
            ),
        }
        self.minima = {}

    def update(self, time, traverse):
        model, data = self.model, self.data
        rotations = data.geom_xmat.reshape(-1, 3, 3)
        centers = data.geom_xpos + np.einsum(
            "gij,gj->gi", rotations, model.geom_aabb[:, :3]
        )
        radii = np.einsum("gij,gj->gi", abs(rotations), model.geom_aabb[:, 3:])
        a, b = self.a, self.b
        lower = np.max(abs(centers[a] - centers[b]) - radii[a] - radii[b], axis=1)
        # The distance above the horizontal native floor is bounded below by the
        # moving shape's world AABB bottom. Far floor pairs need no GJK query.
        floor = model.geom_type[b] == mujoco.mjtGeom.mjGEOM_PLANE
        assert np.allclose(rotations[b[floor], :, 2], [0, 0, 1])
        lower[floor] = centers[a[floor], 2] - radii[a[floor], 2] - centers[b[floor], 2]
        distances = {}
        for group, mask in self.groups.items():
            if group.endswith("traverse") and not traverse:
                continue
            best = self.minima.get(group, {}).get("gap_m", 0.3)
            candidates = np.flatnonzero(mask & (lower < best))
            for i in candidates[np.argsort(lower[candidates])]:
                if lower[i] >= best:
                    break
                if i not in distances:
                    distances[i] = certified_distance(model, data, a[i], b[i])
                gap, method = distances[i]
                if gap < best:
                    best = gap
                    self.minima[group] = {
                        "gap_m": gap,
                        "time_s": time,
                        "method": method,
                        "pair": [model.geom(a[i]).name, model.geom(b[i]).name],
                    }


def audit(path):
    model = load_launch_model()
    geom = Geometry(model)
    data = geom.data
    with np.load(path) as saved:
        time, qpos, ctrl, stage = (
            saved[k].copy() for k in ("time", "qpos", "ctrl", "stage")
        )
    with np.load(ARCHIVE) as source:
        motor_ids = ToeLanding.leg_actuators(model, "left")
        joints = model.actuator_trnid[motor_ids, 0]
        addr = model.jnt_qposadr[joints]
        assert np.array_equal(source["qpos"][START], qpos[0])
        previous_ctrl = source["ctrl"][START - 1]
        initial_qvel = source["qvel"][START, model.jnt_dofadr[joints]]
    assert np.all(
        qpos[:, np.setdiff1d(np.arange(model.nq), addr)]
        == qpos[0, np.setdiff1d(np.arange(model.nq), addr)]
    )
    speeds = np.diff(qpos[:, addr], axis=0) / DT
    limits = model.jnt_range[joints]
    margin = np.minimum(qpos[:, addr] - limits[:, 0], limits[:, 1] - qpos[:, addr])
    narrowest = np.unravel_index(np.argmin(margin), margin.shape)
    out = {
        "route_sha256": file_hash(path),
        "start_s": time[0],
        "end_s": time[-1],
        "descent_start_s": time[np.flatnonzero(stage == "land")[0]],
        "n_command_knots": len(time),
        "native_geometry_dt_s": 0.001,
        "samples": (len(time) - 1) * 20 + 1,
        "peak_ctrl_rate_all_rad_s": np.max(
            abs(np.diff(ctrl, axis=0, prepend=previous_ctrl[None]))
        )
        / DT,
        "peak_swing_joint_speed_rad_s": np.max(abs(speeds)),
        "peak_swing_joint_acceleration_rad_s2": np.max(abs(np.diff(speeds, axis=0)))
        / DT,
        "boundary_swing_velocity_jump_rad_s": (speeds[0] - initial_qvel).tolist(),
        "minimum_swing_joint_margin_rad": margin[narrowest],
        "limiting_joint": model.joint(joints[narrowest[1]]).name,
        "limiting_joint_time_s": time[narrowest[0]],
        "anchor_motion_max_m": 0.0,
        "anchor_rotation_max_rad": 0.0,
        "unintended_contact_samples": 0,
        "first_top_contact_s": None,
    }
    geom.update(qpos[0])
    site = model.site("left_foot").id
    anchors = [model.site(n).id for n in (SITES[0], SITES[1], SITES[3])]
    anchor_pos, anchor_rot = (
        data.site_xpos[anchors].copy(),
        data.site_xmat[anchors].copy(),
    )
    tread = model.geom("left_ladder_rung_03")
    frame = data.geom_xmat[tread.id].reshape(3, 3)
    ground = data.geom_xpos[tread.id]
    # All 12 convex parts are rigidly attached to the sole. Partition their
    # vertices at the anatomical sole midpoint for toe and heel Z telemetry.
    vertices = np.vstack([world_vertices(model, data, k) for k in geom.geoms[2]])
    vertices = (vertices - data.site_xpos[site]) @ data.site_xmat[site].reshape(3, 3)
    toe = vertices[:, 0] >= 0
    envelope = SweptClearance(model, geom)
    trace = []
    for t in range(out["samples"]):
        i, substep = divmod(t, 20)
        q = qpos[i] if not substep else qpos[i] + substep / 20 * (qpos[i + 1] - qpos[i])
        geom.update(q)
        clock = float(time[0] + t * 0.001)
        envelope.update(clock, stage[i] == "traverse")
        rows, wrong = geom.contacts()
        intended = {(0, 7), (1, 7), (3, 3), (2, 3)}
        wrong.extend(pair for pair in rows if pair not in intended)
        if wrong:
            out["unintended_contact_samples"] += 1
        patch = [
            ((point - ground) @ frame, depth)
            for _, point, depth in rows.get((2, 3), ())
        ]
        top = [p for p, depth in patch if depth <= 0 and on_tread(p, tread.size, 0.003)]
        if top and out["first_top_contact_s"] is None:
            out["first_top_contact_s"] = clock
        out["anchor_motion_max_m"] = max(
            out["anchor_motion_max_m"],
            np.linalg.norm(anchor_pos - data.site_xpos[anchors], axis=1).max(),
        )
        if not np.array_equal(anchor_rot, data.site_xmat[anchors]):
            delta = anchor_rot.reshape(-1, 3, 3) @ data.site_xmat[anchors].reshape(
                -1, 3, 3
            ).transpose(0, 2, 1)
            out["anchor_rotation_max_rad"] = max(
                out["anchor_rotation_max_rad"],
                Rotation.from_matrix(delta).magnitude().max(),
            )
        if substep:
            continue
        sole_rot = data.site_xmat[site].reshape(3, 3)
        points = (vertices @ sole_rot.T + data.site_xpos[site] - ground) @ frame
        lower, upper = points.min(axis=0), points.max(axis=0)
        trace.append(
            [
                clock,
                upper[0] + tread.size[0],
                min(upper[0], tread.size[0]) - max(lower[0], -tread.size[0]),
                lower[1],
                upper[1],
                points[toe, 2].min() - tread.size[2],
                points[~toe, 2].min() - tread.size[2],
                (data.site_xpos[site] - ground) @ frame[:, 2] - tread.size[2],
                *Rotation.from_matrix(frame.T @ sole_rot).as_euler("xyz", degrees=True),
            ]
        )
    out["clearance_minima"] = envelope.minima
    out["terminal_top_patch_points"] = len(top)
    out["terminal_top_patch_span_m"] = (
        float(np.ptp(top, axis=0)[:2].max()) if top else 0.0
    )
    out["terminal_deepest_contact_m"] = min((v for _, v in patch), default=None)
    out["passed_geometry"] = bool(
        out["unintended_contact_samples"] == 0
        and envelope.minima["whole_leg_traverse"]["gap_m"] >= 0.005
        and envelope.minima["whole_leg_unintended"]["gap_m"] >= 0.005
        and out["minimum_swing_joint_margin_rad"] > 0
        and out["terminal_top_patch_span_m"] >= 0.010
        and out["terminal_deepest_contact_m"] >= -0.003
    )
    names = (
        "time_s",
        "signed_front_edge_m",
        "signed_overlap_m",
        "lateral_min_m",
        "lateral_max_m",
        "toe_height_above_top_m",
        "heel_height_above_top_m",
        "sole_site_above_top_m",
        "sole_roll_deg",
        "sole_pitch_deg",
        "sole_yaw_deg",
    )
    return out, dict(zip(names, np.array(trace).T))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    for name in ROUTES:
        result, trace = audit(args.directory / (name + ".npz"))
        print(name, result["passed_geometry"], flush=True)
        (args.directory / (name + "_geometry.json")).write_text(
            json.dumps(result, indent=2) + "\n"
        )
        np.savez_compressed(args.directory / (name + "_geometry.npz"), **trace)


if __name__ == "__main__":
    main()
