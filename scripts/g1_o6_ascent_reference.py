"""Integrate the four transfers on one 20 ms clock from a collision-free mixed stance."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from scripts.g1_o6_one_rung_ascent import FOOT_PROGRESS, Ascent
from teleopit.sim.g1_o6_support.ascent import (
    ARCHIVE,
    DT,
    INITIAL,
    SCENE,
    SITES,
    THRESHOLDS,
    schedule,
    smooth,
    velocities,
)
from teleopit.sim.g1_o6_support.ascent_continuation import Continuation
from teleopit.sim.g1_o6_support.ascent_launch import (
    DEFAULT_FIXTURE,
    fixture,
    load_launch_model,
)
from teleopit.sim.g1_o6_support.ladder_campaign import file_hash
from teleopit.sim.g1_o6_support.regrasp_measure import SUPPORTS

SEED = Path("docs/g1_o6/one_rung_ascent/seeds/right_foot.npz")
ORDER = (3, 2, 1, 0)


def blend(model, a, b, f):
    v = np.empty(model.nv)
    mujoco.mj_differentiatePos(model, v, 1.0, a, b)
    q = a.copy()
    mujoco.mj_integratePos(model, q, v, f)
    return q


class Reference:
    def __init__(self, shift, spread_patch=True):
        self.p = Ascent(0.0)
        self.shift = shift
        self.spread_patch = spread_patch
        self.q = self.p.q0.copy()
        model = load_launch_model()
        self.ik = Continuation(model, self.q)
        self.terminal = self.q.copy()
        self.terminal[:3] += self.p.feet.pitch
        with np.load(SEED) as a:
            self.right = CubicSpline(a["progress"], a["qpos"], axis=0)
        self.left = None
        self.errors = []
        self.hand_origin = {}

    def sole(self, side, progress):
        pos, rot = self.p.feet.sole(side, progress)
        if self.spread_patch:
            # Pitch the sole onto the back of the upper tread as it descends.
            # Values from a native convex-hull scan of the two measured soles.
            weight = smooth(np.clip((progress - 0.60) / 0.15, 0.0, 1.0))
            angle, height = {"left": (-0.010, -0.00055), "right": (-0.016, -0.00076)}[
                side
            ]
            rot = Rotation.from_euler("y", weight * angle).as_matrix() @ rot
            pos[2] += weight * height
        return pos, rot

    def arm_sites(self, rungs):
        poses = [h.at_rung(r) for h, r in zip(self.p.hands, rungs, strict=True)]
        return [(a.position, a.rotation) for a in poses]

    def second_foot(self):
        p = self.p
        mixed = self.right(1.0)
        arms = self.arm_sites((7, 7))
        goals = arms + [self.sole(s, 1.0) for s in ("left", "right")]
        p.ik.data.qpos[:] = self.terminal
        p.ik.solve(goals, self.terminal, iterations=150)
        end = p.ik.data.qpos.copy()
        q = mixed.copy()
        poses = []
        progress = np.linspace(0.0, 1.0, 81)
        for u in progress:
            goals[2] = self.sole("left", u)
            desired = blend(p.model, q, blend(p.model, mixed, end, smooth(u)), 0.5)
            q, _, _ = self.ik.solve(
                goals, q, desired, [(7,), (7,), (2, 3), (3,)], 95, 0.0002
            )
            poses.append(q.copy())
        self.left = CubicSpline(progress, poses, axis=0)

    def com_target(self, phase, u, nominal):
        stance_sign = 1 if phase.limb == 3 else -1
        amp = {"shift": smooth(u), "load": 1.0 - smooth(u)}.get(phase.stage, 1.0)
        desired_y = None
        if self.shift * amp > 1e-8:
            d = self.p.ik.data
            d.qpos[:] = nominal
            self.p.ik.fk()
            desired_y = (
                d.subtree_com[self.p.model.body("pelvis").id, 1]
                + stance_sign * self.shift * amp
            )
        return desired_y

    def foot(self, phase, u):
        k = phase.limb
        side = k - 2
        a, b = FOOT_PROGRESS[phase.stage]
        progress = a + (b - a) * smooth(u)
        if k == 2 and self.left is None:
            self.second_foot()
        nominal = (self.right if k == 3 else self.left)(progress)
        nominal[3:7] /= np.linalg.norm(nominal[3:7])
        if k == 3 and progress == 0:
            nominal = self.p.q0.copy()
        goals = self.arm_sites((7, 7)) + [
            self.sole(s, progress if i == side else float(k == 2))
            for i, s in enumerate(("left", "right"))
        ]
        desired_y = self.com_target(phase, u, nominal)
        allowed = [(7,), (7,), (2, 3) if k == 2 else (2,), (2, 3) if k == 3 else (3,)]
        self.q, e, c = self.ik.solve(
            goals, self.q, nominal, allowed, 60, 0.001, desired_y
        )
        return e, c

    def hand(self, phase, u):
        i = phase.limb
        p = self.p
        h = p.hands[i].sample(phase.stage, u)
        targets = self.arm_sites(tuple(8 if r == 8 else 7 for r in phase.rungs[:2]))
        targets[i] = h.position, h.rotation
        goals = targets + [self.sole(s, 1.0) for s in ("left", "right")]
        source = self.q.copy()
        source[p.hands[i].qpos_ids] = h.digit_qpos
        origin = self.hand_origin.setdefault(i, self.q.copy())
        amount = {
            "release": 0.0,
            "retreat": 0.15 * smooth(u),
            "traverse": 0.15 + 0.70 * smooth(u),
            "approach": 0.85 + 0.15 * smooth(u),
            "close": 1.0,
            "hold": 1.0,
        }[phase.stage]
        pref = blend(p.model, origin, self.terminal, amount)
        pref[p.hands[i].qpos_ids] = h.digit_qpos
        self.q, e, c = self.ik.solve(
            goals, source, pref, [(7, 8), (7, 8), (3,), (3,)], 65, 0.0004
        )
        return e, c

    def endpoint_targets(self, phase, u):
        hands = [
            h.sample(phase.stage, u) if i == phase.limb else h.at_rung(phase.rungs[i])
            for i, h in enumerate(self.p.hands)
        ]
        feet = np.array(phase.rungs[2:], float) - 2
        if phase.limb >= 2:
            a, b = FOOT_PROGRESS[phase.stage]
            feet[phase.limb - 2] = a + (b - a) * smooth(u)
        return [(h.position, h.rotation) for h in hands] + [
            self.sole(side, f) for side, f in zip(("left", "right"), feet, strict=True)
        ]

    def correct_between_knots(self, phase, q, ctrl):
        """Project the retimed samples back onto the four desired endpoint poses."""
        if phase.limb < 0:
            return
        ik = self.p.ik
        for j, u in enumerate(np.linspace(0.0, 1.0, len(q))):
            if j == 0:
                continue
            goals = self.endpoint_targets(phase, u)
            ik.data.qpos[:] = q[j]
            for _ in range(5):
                ik.fk()
                jac, err = ik.task(goals)
                if abs(err).max() < 2e-8:
                    break
                delta = np.zeros(ik.model.nv)
                delta[ik.dof] = jac.T @ np.linalg.solve(
                    jac @ jac.T + 1e-8 * np.eye(len(err)), err
                )
                mujoco.mj_integratePos(ik.model, ik.data.qpos, delta, 1.0)
            ctrl[j] += ik.data.qpos[self.p.act_addr] - q[j, self.p.act_addr]
            q[j] = ik.data.qpos
        limited = self.p.model.actuator_ctrllimited.astype(bool)
        ctrl[:, limited] = np.clip(
            ctrl[:, limited], *self.p.model.actuator_ctrlrange[limited].T
        )
        self.q = q[-1].copy()

    def sample(self, phase, u):
        if phase.limb < 0:
            err = (0.0, 0.0)
        else:
            err = self.foot(phase, u) if phase.limb >= 2 else self.hand(phase, u)
        self.errors.append(err)
        ctrl = self.p.ctrl0 + self.q[self.p.act_addr] - self.p.q0[self.p.act_addr]
        for i, h in enumerate(self.p.hands):
            pose = (
                h.sample(phase.stage, u)
                if i == phase.limb
                else h.at_rung(phase.rungs[i])
            )
            ctrl[h.actuator_ids] = pose.digit_ctrl
        return self.q.copy(), ctrl


def retime(model, q, ctrl, duration):
    # Clamped splines stop the motion at the measured-event gates.
    u = np.linspace(0.0, 1.0, len(q))
    curves = [CubicSpline(u, x, axis=0, bc_type="clamped") for x in (q, ctrl)]
    dense = np.linspace(0.0, 1.0, 501)
    speed = abs(curves[1](dense, 1)).max()
    joint_speed = (
        abs(curves[0](dense, 1)[:, 7:]).max() / THRESHOLDS["joint_speed_rad_s"]
    )
    acceleration = np.sqrt(
        abs(curves[0](dense, 2)[:, 7:]).max() / THRESHOLDS["joint_acceleration_rad_s2"]
    )
    root_speed = np.linalg.norm(curves[0](dense, 1)[:, :3], axis=1).max() / 0.5
    n = int(
        np.ceil(
            max(duration, 1.03 * max(speed, joint_speed, acceleration, root_speed)) / DT
        )
    )
    q, ctrl = (curve(np.arange(n + 1) / n) for curve in curves)
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1)[:, None]
    return q, ctrl


def read_prefix(prefix, order, shift, spread_patch, arrays):
    check = json.loads((prefix / "prefix_check.json").read_bytes())
    expected = {
        name: file_hash(prefix / name) for name in ("trajectory.npz", "manifest.json")
    }
    if not check["passed"] or check["sha256"] != expected:
        raise ValueError("The checked prefix has failed or changed")
    previous = json.loads((prefix / "manifest.json").read_bytes())
    if (
        tuple(order[: len(previous["order"])]) != tuple(previous["order"])
        or shift != previous["com_shift_m"]
        or spread_patch != previous.get("spread_patch", False)
    ):
        raise ValueError("Prefix order or COM target mismatch")
    events = previous["events"]
    with np.load(prefix / "trajectory.npz") as a:
        qprev = a["qpos"][-1].copy()
        cprev = a["ctrl"][-1].copy()
        for key, values in arrays.items():
            values.extend(a[key][:-1])
    return events, qprev, cprev


def settle_launch_motion(model, poses, velocity):
    """Match the measured launch tangent, then settle into the first four-contact hold."""
    # Offsets in units of a control interval. Adjacent differences give the
    # initial measured speed, a reversal to the hold pose and zero terminal speed.
    for i, offset in enumerate((1.0, 1.25, 1.0, 0.5, 0.125), start=1):
        poses[i] = poses[0]
        mujoco.mj_integratePos(model, poses[i], velocity, offset * DT)


def enforce_limits(planner, arrays):
    ik = planner.ik
    angles = arrays["qpos"][:, ik.addr]
    bounds = planner.model.jnt_range[ik.joints]
    outside = np.any((angles < bounds[:, 0]) | (angles > bounds[:, 1]), axis=1)
    for i in np.flatnonzero(outside):
        old = arrays["qpos"][i].copy()
        new = ik.enforce_joint_ranges(old)
        arrays["qpos"][i] = new
        arrays["ctrl"][i] += new[planner.act_addr] - old[planner.act_addr]


def run(folder, order, shift, prefix=None, spread_patch=True):
    builder = Reference(shift, spread_patch)
    qprev = builder.q.copy()
    cprev = builder.p.ctrl0.copy()
    arrays = {k: [] for k in ("qpos", "ctrl", "support", "grip", "phase", "moving")}
    events = []
    start = 0
    if prefix:
        events, qprev, cprev = read_prefix(prefix, order, shift, spread_patch, arrays)
        start = len(events)
        builder.q = qprev.copy()
    for phase in schedule(order)[start:]:
        n = max(4, round(phase.duration / 0.075))
        points = [(qprev, cprev)]
        errors_at = len(builder.errors)
        for u in np.arange(1, n + 1) / n:
            points.append(builder.sample(phase, u))
        q, c = retime(
            builder.p.model, *map(np.asarray, zip(*points, strict=True)), phase.duration
        )
        builder.correct_between_knots(phase, q, c)
        N = len(q) - 1
        t = len(arrays["qpos"]) * DT
        events.append(
            {
                "name": phase.name,
                "start_s": t,
                "end_s": t + N * DT,
                "moving": phase.limb,
                "support": list(phase.rungs),
                "max_solver_residual": np.max(
                    builder.errors[errors_at:], axis=0
                ).tolist(),
            }
        )
        for key, val in (
            ("qpos", q[:-1]),
            ("ctrl", c[:-1]),
            ("support", [phase.rungs] * N),
            ("grip", [phase.grip] * N),
            ("phase", [phase.name] * N),
            ("moving", [phase.limb] * N),
        ):
            arrays[key].extend(val)
        qprev, cprev = q[-1], c[-1]
        print(
            phase.name,
            round(t + N * DT, 2),
            events[-1]["max_solver_residual"],
            flush=True,
        )
    for key, values in arrays.items():
        values.append({"qpos": qprev, "ctrl": cprev}.get(key, values[-1]))
    arrays = {k: np.asarray(v) for k, v in arrays.items()}
    n = len(arrays["qpos"])
    p = builder.p
    settle_launch_motion(p.model, arrays["qpos"], p.v0)
    enforce_limits(p, arrays)
    arrays.update(
        time=np.arange(n) * DT,
        qvel=velocities(p.model, arrays["qpos"], DT),
        source_rung=np.tile(INITIAL, (n, 1)),
        destination_rung=np.tile(np.array(INITIAL) + 1, (n, 1)),
    )
    arrays["qvel"][0] = p.v0
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "trajectory.npz", **arrays)
    manifest = {
        "scene": SCENE.as_posix(),
        "scene_sha256": str(fixture()["scene_sha256"]),
        "launch_sha256": file_hash(DEFAULT_FIXTURE),
        "joint_names": [p.model.joint(i).name for i in range(p.model.njnt)],
        "actuator_names": [p.model.actuator(i).name for i in range(p.model.nu)],
        "site_names": SITES,
        "supports": SUPPORTS,
        "order": order,
        "com_shift_m": shift,
        "spread_patch": spread_patch,
        "thresholds": THRESHOLDS,
        "pitch_xyz_m": p.feet.pitch.tolist(),
        "events": events,
        "units": "world metres, seconds, radians, root quaternion wxyz",
        "control_dt_s": DT,
        "source_time_s": 7.0,
        "source_directory": (ARCHIVE / "free_left_1/release").as_posix(),
        "seed_sha256": file_hash(SEED),
    }
    (folder / "manifest.json").write_bytes(
        (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--transfers", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--com-shift", type=float, default=0.045)
    parser.add_argument("--prefix", type=Path)
    parser.add_argument(
        "--spread-patch", action=argparse.BooleanOptionalAction, default=True
    )
    args = parser.parse_args()
    run(
        args.folder,
        ORDER[: args.transfers],
        args.com_shift,
        args.prefix,
        args.spread_patch,
    )
