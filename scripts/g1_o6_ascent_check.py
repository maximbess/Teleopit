"""Independent, 1 ms kinematic validation of exported G6/O6 one-rung motions."""

import argparse
import gzip
import hashlib
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import mujoco
import numpy as np

from teleopit.sim.g1_o6.diagnostics import region
from teleopit.sim.g1_o6.holding import COMMAND_RATE_RAD_S
from teleopit.sim.g1_o6.posture import geom_clearance, world_vertices
from teleopit.sim.g1_o6_support.kinematics import collision_pair
from teleopit.sim.g1_o6_support.ladder_campaign import file_hash
from teleopit.sim.g1_o6_support.pose_contacts import FINGERS, contact_group
from teleopit.sim.g1_o6_support.regrasp_measure import SUPPORTS, pelvis_angle

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = "docs/g1_o6/one_rung_ascent"
START = np.array([7, 7, 2, 2])
FINISH = START + 1
DT = 0.001
DEFAULTS = {
    "terminal_position_m": 0.02,
    "terminal_orientation_deg": 5.0,
    "terminal_hold_s": 2.0,
    "clearance_m": 0.005,
    "joint_excess_rad": 0.02,
    "geometry_gap_m": 0.001,
    "anchor_drift_m": 0.005,
    "anchor_rotation_deg": 5.0,
    "penetration_m": 0.003,
    "mimic_error_rad": 0.015,
    "command_rate_rad_s": COMMAND_RATE_RAD_S,
    "joint_speed_rad_s": 3.0,
    "joint_acceleration_rad_s2": 20.0,
    "root_speed_m_s": 0.5,
    "root_angular_speed_rad_s": 2.0,
    "velocity_consistency_rad_s": 0.05,
    "velocity_consistency_m_s": 0.01,
    "grasp_confirmation_s": 0.5,
}


def load_scene(manifest, bundle_directory):
    scene = ROOT / manifest["scene"]
    baseline = json.loads(
        (ROOT / "docs/g1_o6/rung7_redistribution/verification.json").read_bytes()
    )
    expected = baseline["model"]["source_model_sha256"]
    if manifest["scene_sha256"] != expected:
        raise ValueError("Compiled scene SHA-256 mismatch")
    if scene.is_file():
        if file_hash(scene) != expected:
            raise ValueError("Compiled scene SHA-256 mismatch")
        return mujoco.MjModel.from_binary_path(str(scene))
    for directory in (bundle_directory, bundle_directory.parent, ROOT / PUBLISHED):
        bundle = directory / "scene.mjb.gz"
        if bundle.is_file():
            with gzip.open(bundle, "rb") as source:
                raw = source.read()
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError("Bundled scene SHA-256 mismatch")
            return mujoco.MjModel.from_binary_path(
                "bundled.mjb", assets={"bundled.mjb": raw}
            )
    raise FileNotFoundError(f"Missing {scene} and scene.mjb.gz bundle")


def read_run(run, *, bundle_directory=None):
    manifest = json.loads((run / "manifest.json").read_text())
    model = load_scene(manifest, bundle_directory or run)
    if manifest["joint_names"] != [model.joint(j).name for j in range(model.njnt)]:
        raise ValueError("Joint order differs from compiled scene")
    if model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("The ascent requires a free pelvis")
    with np.load(run / "trajectory.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive}
    validate_layout(model, arrays)
    validate_motion_values(arrays)
    for key, value in manifest["thresholds"].items():
        if key in DEFAULTS and value != DEFAULTS[key]:
            raise ValueError(f"Manifest differs from frozen checker threshold {key}")
    return model, arrays, DEFAULTS.copy()


def validate_layout(model, arrays):
    n = len(arrays["time"])
    shapes = {
        "time": (),
        "qpos": (model.nq,),
        "qvel": (model.nv,),
        "ctrl": (model.nu,),
        "grip": (2,),
        "support": (4,),
        "phase": (),
        "moving": (),
        "source_rung": (4,),
        "destination_rung": (4,),
    }
    for key, shape in shapes.items():
        value = arrays[key]
        if value.shape != (n, *shape):
            raise ValueError(f"Invalid {key} shape {value.shape}")
        if key == "phase":
            if value.dtype.kind != "U" or np.any(value == ""):
                raise ValueError("Expected nonempty Unicode phase names")
        elif not np.isfinite(value).all():
            raise ValueError(f"Nonfinite {key}")


def validate_motion_values(arrays):
    n = len(arrays["time"])
    if n < 2 or np.any(np.diff(arrays["time"]) <= 0):
        raise ValueError("Expected two or more strictly time-ordered knots")
    for key in ("support", "moving", "source_rung", "destination_rung"):
        if arrays[key].dtype.kind not in "iu":
            raise ValueError(f"{key} must contain integer IDs")
    if np.any((arrays["moving"] < -1) | (arrays["moving"] > 3)):
        raise ValueError("Invalid moving limb")
    if np.any(abs(arrays["grip"]) > 1.000001):
        raise ValueError("Grip request outside [-1, 1]")
    if not np.allclose(np.linalg.norm(arrays["qpos"][:, 3:7], axis=1), 1.0, atol=1e-6):
        raise ValueError("Floating-root quaternion must be unit length")


class Motion:
    """Shortest-arc root rotation and linear translation/hinges between knots."""

    def __init__(self, model, arrays):
        self.model, self.a = model, arrays
        self.clock = arrays["time"]
        self.h = np.diff(self.clock)
        self.velocity = np.empty((len(self.h), model.nv))
        for i, dt in enumerate(self.h):
            mujoco.mj_differentiatePos(
                model, self.velocity[i], dt, arrays["qpos"][i], arrays["qpos"][i + 1]
            )
        self.ctrl_rate = np.diff(arrays["ctrl"], axis=0) / self.h[:, None]
        self.acc = np.diff(self.velocity, axis=0) / (
            (self.h[:-1] + self.h[1:])[:, None] / 2
        )
        self.export_acc = np.diff(arrays["qvel"], axis=0) / self.h[:, None]
        central = (
            self.velocity[:-1] * self.h[:-1, None]
            + self.velocity[1:] * self.h[1:, None]
        ) / (self.h[:-1, None] + self.h[1:, None])
        self.knot_velocity = np.vstack((self.velocity[0], central, self.velocity[-1]))

    def sample(self, time):
        # Right-continuous labels, including the final knot.
        i = min(
            len(self.h), np.searchsorted(self.clock, time + 1e-10, side="right") - 1
        )
        q = self.a["qpos"][i].copy()
        if i < len(self.h):
            mujoco.mj_integratePos(
                self.model, q, self.velocity[i], max(0.0, time - self.clock[i])
            )
        return i, q

    def times(self, dt):
        start, end = self.clock[[0, -1]]
        grid = start + np.arange(int(np.ceil((end - start) / dt))) * dt
        return np.unique(np.round(np.r_[grid[grid < end], self.clock], 10))


def ordered_digit(group, height):
    return group in FINGERS and height * (-1 if group == "thumb" else 1) > 0


def on_tread(point, half_size, tolerance):
    return abs(point[2] - half_size[2]) <= tolerance and np.all(
        abs(point[:2]) <= half_size[:2] + tolerance
    )


def valid_patch(limb, groups, points):
    if limb < 2:
        return len(groups) == len(FINGERS)
    return len(points) >= 2 and np.max(np.ptp(points, axis=0)) >= 0.01


class Geometry:
    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)
        self.names = [model.geom(g).name for g in range(model.ngeom)]
        self.regions = [region(model, b) for b in model.geom_bodyid]
        self.groups = [contact_group(model.body(b).name) for b in model.geom_bodyid]
        self.rung = {model.geom(f"left_ladder_rung_{r:02}").id: r for r in range(1, 9)}
        self.rung_geom = {r: g for g, r in self.rung.items()}
        collision = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        self.geoms = [
            np.flatnonzero(collision & (np.asarray(self.regions) == limb))
            for limb in SUPPORTS
        ]
        self.gap_pairs = {}
        self.ankles = [model.body(s + "_ankle_roll_link").id for s in ("left", "right")]
        self.wrists = [model.site(s + "_o6_wrist_mount").id for s in ("left", "right")]
        self.joints = np.flatnonzero(model.jnt_limited)
        eq = np.flatnonzero(model.eq_type == mujoco.mjtEq.mjEQ_JOINT)
        self.passive = model.jnt_qposadr[model.eq_obj1id[eq]]
        self.active = model.jnt_qposadr[model.eq_obj2id[eq]]
        self.poly = model.eq_data[eq, :5]

    def update(self, q):
        self.data.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_collision(self.model, self.data)

    def contacts(self):
        rows, others = defaultdict(list), []
        for c in self.data.contact:
            a, b = c.geom
            if self.regions[b] == "environment":
                a, b = b, a
            if self.regions[a] == "environment" and self.regions[b] in SUPPORTS:
                k = SUPPORTS.index(self.regions[b])
                rows[k, self.rung.get(a, -1)].append((b, c.pos.copy(), float(c.dist)))
            else:
                others.append([self.names[a], self.names[b]])
        return rows, others

    def patch(self, limb, rung, contacts, tolerance):
        """Points on the rung from native contacts, then near-contact witnesses."""
        g = self.rung_geom[rung]
        center = self.data.geom_xpos[g]
        rot = self.data.geom_xmat[g].reshape(3, 3)
        size = self.model.geom_size[g]
        seen, points = set(), []

        def accept(geom, point):
            local = rot.T @ (point - center)
            if limb < 2:
                group = self.groups[geom]
                if ordered_digit(group, local[2]):
                    seen.add(group)
            elif on_tread(local, size, tolerance):
                points.append(local[:2])

        for geom, point, _ in contacts:
            accept(geom, point)

        if valid_patch(limb, seen, points):
            return True
        for robot, point in self.nearby_points(limb, g, tolerance, seen):
            accept(robot, point)
        return valid_patch(limb, seen, points)

    def nearby_points(self, limb, g, tolerance, seen):
        witness = np.empty(6)
        for robot in self.geoms[limb]:
            if limb < 2 and self.groups[robot] in seen:
                continue
            point = self.near_witness(robot, g, tolerance, witness)
            if point is not None:
                yield robot, point

    def near_witness(self, robot, g, tolerance, witness):
        d = mujoco.mj_geomDistance(
            self.model, self.data, robot, g, tolerance * 2, witness
        )
        if d != 0 and d <= tolerance:
            return witness[3:]
        if d == 0:
            center = self.data.geom_xpos[g]
            rot = self.data.geom_xmat[g].reshape(3, 3)
            size = self.model.geom_size[g]
            # Exact native zero is ambiguous for convex meshes. An actual
            # vertex within tolerance of the box certifies proximity.
            vertices = (world_vertices(self.model, self.data, robot) - center) @ rot
            projected = np.clip(vertices, -size, size)
            distances = np.linalg.norm(vertices - projected, axis=1)
            index = int(np.argmin(distances))
            if distances[index] <= tolerance:
                return center + rot @ projected[index]
        return None

    def anchors(self):
        return np.vstack(
            [self.data.site_xpos[self.wrists], self.data.xpos[self.ankles]]
        )

    def anchor_rotations(self):
        return np.vstack(
            [self.data.site_xmat[self.wrists], self.data.xmat[self.ankles]]
        ).reshape(4, 3, 3)

    def collision_pairs(self, k):
        part = set(self.geoms[k])
        if k < 2:
            side = SUPPORTS[k].split("_")[0]
            part.update(
                g for g, n in enumerate(self.names) if n.startswith(side + "_wrist_")
            )
        return np.asarray(
            [
                (g, o)
                for g in part
                for o in range(self.model.ngeom)
                if o not in part and collision_pair(self.model, g, o)
            ]
        ).T

    def gap(self, k, cap=0.03):
        if k not in self.gap_pairs:
            self.gap_pairs[k] = self.collision_pairs(k)
        a, b = self.gap_pairs[k]
        rotations = self.data.geom_xmat.reshape(-1, 3, 3)
        centers = self.data.geom_xpos + np.einsum(
            "gij,gj->gi", rotations, self.model.geom_aabb[:, :3]
        )
        extents = np.einsum("gij,gj->gi", abs(rotations), self.model.geom_aabb[:, 3:])
        lower = np.max(abs(centers[a] - centers[b]) - extents[a] - extents[b], axis=1)
        lower[self.model.geom_type[b] == mujoco.mjtGeom.mjGEOM_PLANE] = -np.inf
        best = cap
        for i in np.flatnonzero(lower < cap):
            if lower[i] < best:
                try:
                    distance, _ = geom_clearance(self.model, self.data, a[i], b[i])
                except ValueError:
                    distance = 0.0
                best = min(best, distance)
        return best


class Assessment:
    """Evaluate one independent replay, retaining the earliest witness per gate."""

    def __init__(self, model, arrays, thresholds, prefix):
        self.model, self.arrays, self.thresholds, self.prefix = (
            model,
            arrays,
            thresholds,
            prefix,
        )
        self.motion = Motion(model, arrays)
        self.geometry = Geometry(model)
        self.hinges = [model.joint(x).name for x in model.dof_jntid[6:]]
        self.actuators = [model.actuator(x).name for x in range(model.nu)]
        self.pelvis = model.body("pelvis").id
        self.last_knot = None
        self.report = {
            "passed": True,
            "mode": "prefix" if prefix else "full",
            "dt_s": DT,
            "samples": 0,
            "thresholds": thresholds,
            "violations": {},
            "extrema": {},
            "first_failure": None,
            "interpolation": "Linear translation and hinges, shortest-arc quaternion rotation. "
            "Rates are interval differences and accelerations use interval midpoints.",
        }
        self.old_support = np.zeros(4, dtype=int)
        self.anchor = np.empty((4, 3))
        self.anchor_rotations = np.empty((4, 3, 3))
        self.arrivals = {}
        self.retired = set()
        self.visited = defaultdict(set)
        self.poses, self.clock = [], []
        self.contact_summary = {}
        self.phase_timeline = []

    def violation(self, code, limb, detail):
        if code not in self.report["violations"]:
            end = self.motion.clock[min(self.i + 1, len(self.motion.clock) - 1)]
            item = {
                "check": code,
                "limb": limb,
                "time_s": float(self.t),
                "knot": int(self.i),
                "phase": str(self.phase),
                "interval_s": [float(self.motion.clock[self.i]), float(end)],
                "detail": detail,
                "active_contacts": self.contact_summary,
            }
            self.report["violations"][code] = item
            if self.report["first_failure"] is None:
                self.report["first_failure"] = item
        self.report["passed"] = False

    def margin(self, code, limb, value, detail=""):
        # Each metric has its own physical unit. A negative margin fails its gate.
        ext = self.report["extrema"].get(code)
        if ext is None or value < ext["minimum_margin"]:
            self.report["extrema"][code] = {
                "minimum_margin": float(value),
                "time_s": float(self.t),
                "limb": limb,
            }
        if value < -1e-8:
            self.violation(code, limb, {"margin": float(value), "subject": detail})

    def rate(self, code, speeds, bound, names):
        index = int(np.argmax(abs(speeds)))
        name = names[index]
        self.margin(code, name, bound - abs(speeds[index]), name)

    def rates(self, i):
        selected = np.flatnonzero(self.model.actuator_ctrllimited)
        command = self.arrays["ctrl"][i, selected]
        bounds = self.model.actuator_ctrlrange[selected]
        distances = np.minimum(command - bounds[:, 0], bounds[:, 1] - command)
        index = np.argmin(distances)
        self.margin(
            "control_limit_rad", self.actuators[selected[index]], distances[index]
        )
        if i < len(self.motion.h):
            v = self.motion.velocity[i]
            self.margin(
                "root_speed_m_s",
                "root",
                self.thresholds["root_speed_m_s"] - np.linalg.norm(v[:3]),
            )
            self.margin(
                "root_angular_speed_rad_s",
                "root",
                self.thresholds["root_angular_speed_rad_s"] - np.linalg.norm(v[3:6]),
            )
            self.rate(
                "joint_speed_rad_s",
                v[6:],
                self.thresholds["joint_speed_rad_s"],
                self.hinges,
            )
            self.rate(
                "command_rate_rad_s",
                self.motion.ctrl_rate[i],
                self.thresholds["command_rate_rad_s"],
                self.actuators,
            )
            self.rate(
                "exported_acceleration_rad_s2",
                self.motion.export_acc[i, 6:],
                self.thresholds["joint_acceleration_rad_s2"],
                self.hinges,
            )
        if 0 < i < len(self.motion.h):
            self.rate(
                "joint_acceleration_rad_s2",
                self.motion.acc[i - 1, 6:],
                self.thresholds["joint_acceleration_rad_s2"],
                self.hinges,
            )
        exported = self.arrays["qvel"][i]
        discrepancy = exported - self.motion.knot_velocity[i]
        self.rate(
            "velocity_consistency_rad_s",
            discrepancy[3:],
            self.thresholds["velocity_consistency_rad_s"],
            ["root", "root", "root", *self.hinges],
        )
        self.margin(
            "velocity_consistency_m_s",
            "root",
            self.thresholds["velocity_consistency_m_s"]
            - np.linalg.norm(discrepancy[:3]),
        )
        self.rate(
            "exported_joint_speed_rad_s",
            exported[6:],
            self.thresholds["joint_speed_rad_s"],
            self.hinges,
        )
        self.margin(
            "exported_root_speed_m_s",
            "root",
            self.thresholds["root_speed_m_s"] - np.linalg.norm(exported[:3]),
        )
        self.margin(
            "exported_root_angular_speed_rad_s",
            "root",
            self.thresholds["root_angular_speed_rad_s"] - np.linalg.norm(exported[3:6]),
        )

    def joint_limits(self, q):
        j = self.geometry.joints
        limits = self.model.jnt_range[j]
        angles = q[self.model.jnt_qposadr[j]]
        margins = np.minimum(angles - limits[:, 0], limits[:, 1] - angles)
        idx = int(np.argmin(margins))
        self.margin(
            "joint_limit_rad",
            self.model.joint(j[idx]).name,
            self.thresholds["joint_excess_rad"] + margins[idx],
        )
        active = q[self.geometry.active] - self.model.qpos0[self.geometry.active]
        passive = q[self.geometry.passive] - self.model.qpos0[self.geometry.passive]
        residual = passive - np.sum(
            self.geometry.poly * active[:, None] ** np.arange(5), axis=1
        )
        self.margin(
            "passive_coupling_rad",
            "fingers",
            self.thresholds["mimic_error_rad"] - np.max(abs(residual)),
        )

    def support_checks(self, support, moving, source, dest, rows):
        anchors = self.geometry.anchors()
        rotations = self.geometry.anchor_rotations()
        t = self.t
        for k, r in enumerate(support):
            limb = SUPPORTS[k]
            self.support_assignment(k, r, source[k], dest[k], moving, support)
            if self.old_support[k] != r:
                self.support_transition(
                    k, r, source[k], dest[k], anchors[k], rotations[k]
                )
            if r and r in self.geometry.rung_geom:
                self.held_patch(k, r, rows.get((k, r), []), anchors[k], rotations[k])
            if k in self.arrivals and k < 2 and moving not in (-1, k):
                self.margin(
                    "grasp_confirmation_s",
                    limb,
                    t - self.arrivals[k] - self.thresholds["grasp_confirmation_s"],
                )
                del self.arrivals[k]

    def support_assignment(self, k, r, source, destination, moving, support):
        limb = SUPPORTS[k]
        if (
            r not in (0, START[k], FINISH[k])
            or source not in (START[k], FINISH[k])
            or destination not in (START[k], FINISH[k])
        ):
            self.violation(
                "rung_identity", limb, [int(r), int(source), int(destination)]
            )
        if not r and moving != k:
            self.violation("missing_stance_assignment", limb, support.tolist())

    def support_transition(self, k, r, source, destination, position, rotation):
        limb = SUPPORTS[k]
        if self.old_support[k] and r:
            self.violation(
                "changed_rung_without_release",
                limb,
                [int(self.old_support[k]), int(r)],
            )
        if self.old_support[k]:
            if not r and source != self.old_support[k]:
                self.violation(
                    "source_rung_identity",
                    limb,
                    [int(self.old_support[k]), int(source)],
                )
            self.retired.add(k)
            self.visited[k].clear()
        if r:
            self.confirm_acquisition(k, r, destination)
            self.anchor[k] = position
            self.anchor_rotations[k] = rotation

    def confirm_acquisition(self, k, r, destination):
        limb = SUPPORTS[k]
        if k in self.retired:
            self.arrivals[k] = float(self.t)
            if "clear" not in self.visited[k]:
                self.violation(
                    "missing_clearance_evidence",
                    limb,
                    "No clear traverse sample before acquisition",
                )
            if destination != r:
                self.violation(
                    "destination_rung_identity",
                    limb,
                    [int(r), int(destination)],
                )

    def held_patch(self, k, r, contacts, position, rotation):
        limb = SUPPORTS[k]
        cosine = (np.sum(rotation * self.anchor_rotations[k]) - 1.0) / 2
        angle = np.rad2deg(np.arccos(np.clip(cosine, -1.0, 1.0)))
        self.margin(
            "anchor_rotation_deg",
            limb,
            self.thresholds["anchor_rotation_deg"] - angle,
        )
        if not self.geometry.patch(k, r, contacts, self.thresholds["geometry_gap_m"]):
            self.violation("support_geometry", limb, {"assigned_rung": int(r)})
        self.margin(
            "anchor_drift_m",
            limb,
            self.thresholds["anchor_drift_m"]
            - np.linalg.norm(position - self.anchor[k]),
        )

    def surface_checks(self, support, source, dest, rows):
        for (k, r), contacts in rows.items():
            expected = (
                {int(support[k])} if support[k] else {int(source[k]), int(dest[k])}
            )
            if r not in expected:
                self.violation(
                    "wrong_surface",
                    SUPPORTS[k],
                    {"contact_rung": r, "expected": sorted(expected)},
                )
            for g, _, depth in contacts:
                if k < 2 and self.geometry.groups[g] == "housing":
                    self.violation(
                        "housing_contact", SUPPORTS[k], self.geometry.names[g]
                    )
                self.margin(
                    "penetration_m",
                    SUPPORTS[k],
                    self.thresholds["penetration_m"] + depth,
                    self.geometry.names[g],
                )

    def frame(self, t):
        self.t = t
        self.i, q = self.motion.sample(t)
        i = self.i
        self.phase = phase = str(self.arrays["phase"][i])
        support = self.arrays["support"][i]
        moving = int(self.arrays["moving"][i])
        geometry = self.geometry
        geometry.update(q)
        rows, other = geometry.contacts()
        self.record_frame(t, phase, support, rows, other)
        if self.last_knot != i:
            self.rates(i)
            self.last_knot = i
        self.joint_limits(q)
        if other:
            self.violation("unintended_collision", "robot", other[0])
        if len(self.clock) == 1 and not np.array_equal(support, START):
            k = int(np.flatnonzero(support != START)[0])
            self.violation("launch_support", SUPPORTS[k], support.tolist())
        source, dest = self.arrays["source_rung"][i], self.arrays["destination_rung"][i]
        self.support_checks(support, moving, source, dest, rows)
        self.surface_checks(support, source, dest, rows)
        if moving >= 0 and "traverse" in phase:
            gap = geometry.gap(moving)
            self.margin(
                "traverse_clearance_m",
                SUPPORTS[moving],
                gap - self.thresholds["clearance_m"],
            )
            if gap >= self.thresholds["clearance_m"]:
                self.visited[moving].add("clear")
        self.old_support = support
        self.report["samples"] += 1

    def record_frame(self, t, phase, support, rows, other):
        geometry, pelvis, data = self.geometry, self.pelvis, self.geometry.data
        self.contact_summary = {
            f"{SUPPORTS[k]}@{r}": sorted({geometry.names[g] for g, _, _ in obs})
            for (k, r), obs in rows.items()
        }
        if other:
            self.contact_summary["other_pairs"] = other
        self.clock.append(t)
        self.poses.append(
            np.r_[data.xpos[pelvis], data.subtree_com[pelvis], data.xquat[pelvis]]
        )

        if not self.phase_timeline or self.phase_timeline[-1]["phase"] != phase:
            self.phase_timeline.append(
                {
                    "phase": phase,
                    "start_s": float(t),
                    "end_s": float(t),
                    "planned_support": support.tolist(),
                    "native_contact_frames": {},
                    "samples": 0,
                }
            )
        entry = self.phase_timeline[-1]
        entry["end_s"] = float(t)
        entry["samples"] += 1
        for pair in self.contact_summary:
            counts = entry["native_contact_frames"]
            counts[pair] = counts.get(pair, 0) + 1

    def finish(self):
        data = self.geometry.data
        support = self.old_support
        self.report["phase_timeline"] = self.phase_timeline
        self.report["duration_s"] = float(self.clock[-1] - self.clock[0])
        clock = np.asarray(self.clock)
        poses = np.asarray(self.poses)
        # Compare settled means over the initial phase (up to 0.5 s) and final 2 s.
        first_end = min(self.phase_timeline[0]["end_s"], self.clock[0] + 0.5)
        initial = poses[clock <= first_end + 1e-9]
        final = poses[
            clock >= self.clock[-1] - self.thresholds["terminal_hold_s"] - 1e-9
        ]
        pitch = (
            data.geom("left_ladder_rung_08").xpos
            - data.geom("left_ladder_rung_07").xpos
        )
        end_pose = {}
        for name, cols in (("pelvis", slice(0, 3)), ("com", slice(3, 6))):
            start_xyz = np.mean(initial[:, cols], axis=0)
            final_xyz = np.mean(final[:, cols], axis=0)
            error = final_xyz - start_xyz - pitch
            end_pose[name] = {
                "initial_mean_xyz_m": start_xyz.tolist(),
                "final_mean_xyz_m": final_xyz.tolist(),
                "error_xyz_m": error.tolist(),
                "euclidean_error_m": float(np.linalg.norm(error)),
            }
        orientations = pelvis_angle(final[:, 6:], initial[0, 6:])
        self.report["endpoint"] = dict(
            **end_pose,
            rung_displacement_xyz_m=pitch.tolist(),
            orientation_max_deg=float(np.rad2deg(max(orientations))),
            terminal_qvel=self.arrays["qvel"][-1].tolist(),
            terminal_interval_velocity=self.motion.velocity[-1].tolist(),
        )
        if not self.prefix:
            if not np.array_equal(support, FINISH):
                self.violation("terminal_support", "robot", support.tolist())
            # Require uninterrupted final destination assignment and geometry throughout.
            changed = np.flatnonzero(np.any(self.arrays["support"] != FINISH, axis=1))
            start_idx = (int(changed[-1]) + 1) if len(changed) else 0
            hold = (
                float(self.clock[-1] - self.motion.clock[start_idx])
                if start_idx < len(self.motion.clock)
                else 0.0
            )
            self.report["endpoint"]["destination_hold_s"] = hold
            self.margin(
                "terminal_hold", "robot", hold - self.thresholds["terminal_hold_s"]
            )
            for k in range(4):
                if "clear" not in self.visited[k]:
                    self.violation(
                        "missing_clearance_evidence",
                        SUPPORTS[k],
                        "No clear traverse sample",
                    )
            for name in ("pelvis", "com"):
                self.margin(
                    "terminal_" + name + "_m",
                    name,
                    self.thresholds["terminal_position_m"]
                    - end_pose[name]["euclidean_error_m"],
                )
            self.margin(
                "terminal_orientation_deg",
                "pelvis",
                self.thresholds["terminal_orientation_deg"]
                - self.report["endpoint"]["orientation_max_deg"],
            )

        return self.report


def check_run(run, prefix=False, *, stop_after=None, bundle_directory=None):
    run = Path(run)
    model, arrays, thresholds = read_run(run, bundle_directory=bundle_directory)
    check = Assessment(model, arrays, thresholds, prefix)
    check.report["sha256"] = {
        name: file_hash(run / name) for name in ("trajectory.npz", "manifest.json")
    }
    for t in check.motion.times(DT):
        check.frame(t)
        if stop_after in check.report["violations"] or (
            stop_after == "*" and not check.report["passed"]
        ):
            break
    return check.finish()


def sensitivity_checks(run):
    """Reload three mutated archive copies and locate their first invalid interval."""
    run = Path(run)
    model, arrays, _ = read_run(run)
    planted = (arrays["support"][1:, 2:] != 0) & (arrays["support"][:-1, 2:] != 0)
    eligible = (
        np.flatnonzero(
            (arrays["phase"][1:] != arrays["phase"][:-1]) & planted.any(axis=1)
        )
        + 1
    )
    boundary = int(eligible[0]) if len(eligible) else 1
    foot = 2 + int(np.argmax(planted[boundary - 1]))
    tests = {}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / "manifest.json").write_bytes((run / "manifest.json").read_bytes())
        for name in ("stale_rung", "foot_off_tread", "root_jump"):
            modified = {key: value.copy() for key, value in arrays.items()}
            limb = SUPPORTS[foot]
            if name == "stale_rung":
                modified["support"][boundary, foot] = (
                    5 - arrays["support"][boundary, foot]
                )
                code, expected = "support_geometry", boundary
            elif name == "foot_off_tread":
                side = limb.split("_")[0]
                modified["qpos"][
                    boundary:, model.joint(side + "_hip_roll_joint").qposadr[0]
                ] += 0.65 if foot == 2 else -0.65
                code, expected = "support_geometry", boundary - 1
            else:
                modified["qpos"][boundary:, 1] += 0.12
                code, expected, limb = "root_speed_m_s", boundary - 1, "root"
            np.savez(path / "trajectory.npz", **modified)
            rep = check_run(path, prefix=True, stop_after=code, bundle_directory=run)
            hit = rep["violations"].get(code)
            interval = arrays["time"][
                [expected, min(expected + 1, len(arrays["time"]) - 1)]
            ].tolist()
            detected = bool(
                hit and hit["limb"] == limb and np.allclose(hit["interval_s"], interval)
            )
            tests[name] = {
                "detected": detected,
                "observed": hit,
                "expected_limb": limb,
                "expected_interval_s": interval,
                "first_failure": rep["first_failure"],
            }
    return tests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--prefix", action="store_true")
    parser.add_argument("--sensitivities", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        report = check_run(args.run, args.prefix)
        if args.sensitivities:
            report["sensitivities"] = sensitivity_checks(args.run)
    except (KeyError, ValueError, OSError) as exc:
        report = {
            "passed": False,
            "first_failure": {"check": "artifact_contract", "detail": str(exc)},
        }
    output = args.output or args.run / (
        "prefix_check.json" if args.prefix else "kinematic_check.json"
    )
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "output": str(output),
                "passed": report["passed"],
                "first_failure": report["first_failure"],
            }
        )
    )
    return (
        0
        if report["passed"]
        and all(s["detected"] for s in report.get("sensitivities", {}).values())
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
