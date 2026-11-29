"""Generate a floating, full-joint G6 ascent candidate and export the control clock."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from teleopit.sim.g1_o6_support.ascent import (
    ARCHIVE,
    DT,
    INITIAL,
    SCENE,
    SITES,
    THRESHOLDS,
    WholeBody,
    launch,
    schedule,
    smooth,
    velocities,
)
from teleopit.sim.g1_o6_support.ascent_feet import FeetPlan
from teleopit.sim.g1_o6_support.ascent_hands import HandTransfer
from teleopit.sim.g1_o6_support.ascent_launch import (
    DEFAULT_FIXTURE,
    fixture,
    load_launch_model,
)
from teleopit.sim.g1_o6_support.ladder_campaign import file_hash
from teleopit.sim.g1_o6_support.regrasp_measure import SUPPORTS

SIDES = ("left", "right")
FOOT_PROGRESS = {
    "shift": (0.0, 0.0),
    "lift": (0.0, 0.25),
    "traverse": (0.25, 0.75),
    "land": (0.75, 1.0),
    "load": (1.0, 1.0),
}


class Ascent:
    def __init__(self, shift, setback=0.0, yaw=0.0):
        self.model = load_launch_model()
        self.q0, self.v0, self.ctrl0 = launch()
        self.ik = WholeBody(self.model, self.q0)
        self.feet = FeetPlan(self.model, self.ik.data)
        self.shift = shift
        self.setback, self.yaw = setback, yaw
        self.hands = [
            HandTransfer.from_archive(
                self.model, self.q0, self.ctrl0, DEFAULT_FIXTURE, s
            )
            for s in SIDES
        ]
        self.act_addr = self.model.jnt_qposadr[self.model.actuator_trnid[:, 0]]

    def targets(self, phase, u):
        k = phase.limb
        feet = np.array(phase.rungs[2:], float) - 2
        shift, side = 0.0, None
        if k >= 2:
            a, b = FOOT_PROGRESS[phase.stage]
            feet[k - 2] = a + (b - a) * u
            side = SIDES[k - 2]
            shift = self.shift * {"shift": smooth(u), "load": 1.0 - smooth(u)}.get(
                phase.stage, 1.0
            )
        legs = [self.feet.sole(s, p) for s, p in zip(SIDES, feet, strict=True)]
        for i, (pos, rot) in enumerate(legs):
            placement = smooth(np.clip((feet[i] - 0.25) / 0.50, 0.0, 1.0))
            pos[0] -= placement * self.setback
            angle = (1 if i == 0 else -1) * self.yaw * placement
            legs[i] = pos, Rotation.from_euler("z", angle).as_matrix() @ rot
        # The lower sole bounds pelvis height until the second foot has advanced.
        fraction = np.clip(
            min(
                (p[2] - self.feet.sites[s][0][2]) / self.feet.pitch[2]
                for s, (p, _) in zip(SIDES, legs, strict=True)
            ),
            0.0,
            1.0,
        )
        pref = self.q0.copy()
        pref[:3], _, _ = self.feet.body(fraction, side, shift)
        hands = [
            h.sample(phase.stage, u) if k == i else h.at_rung(phase.rungs[i])
            for i, h in enumerate(self.hands)
        ]
        for limb, p in enumerate(feet):
            joint = self.model.joint(SIDES[limb] + "_knee_joint").qposadr[0]
            pref[joint] += 1.5 * max(0.0, p - fraction) + 0.25 * shift
        return hands, legs, pref

    def sample(self, phase, u):
        hands, legs, pref = self.targets(phase, u)
        d = self.ik.data
        for h, t in zip(self.hands, hands, strict=True):
            d.qpos[h.qpos_ids] = t.digit_qpos
        errors = self.ik.solve([(h.position, h.rotation) for h in hands] + legs, pref)
        ctrl = self.ctrl0 + d.qpos[self.act_addr] - self.q0[self.act_addr]
        for h, t in zip(self.hands, hands, strict=True):
            ctrl[h.actuator_ids] = t.digit_ctrl
        return d.qpos.copy(), ctrl, [h.grip_request for h in hands], errors


def sample_order(planner, order, knot_s):
    phases = schedule(order)
    t, knots, values = (
        0.0,
        [0.0],
        [(planner.q0, planner.ctrl0, [0.0, 0.0], np.zeros((4, 6)))],
    )
    events = []
    for phase in phases:
        start = t
        n = round(phase.duration / knot_s)
        for i in range(1, n + 1):
            values.append(planner.sample(phase, i / n))
            knots.append(round(start + i * phase.duration / n, 8))
        t = knots[-1]
        events.append(
            {
                "name": phase.name,
                "start_s": start,
                "end_s": t,
                "moving": phase.limb,
                "support": phase.rungs,
            }
        )
    return phases, knots, values, events


def generate(order, output, knot_s=0.1, shift=1.0, setback=0.0, yaw=0.0):
    planner = Ascent(shift, setback, yaw)
    phases, knots, values, events = sample_order(planner, order, knot_s)
    t = knots[-1]
    clock = np.arange(round(t / DT) + 1) * DT
    q, ctrl, _, errors = map(np.array, zip(*values, strict=True))
    q, ctrl = (
        CubicSpline(knots, arr, axis=0, bc_type="clamped")(clock) for arr in (q, ctrl)
    )
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1)[:, None]
    ids = np.minimum(
        np.searchsorted([e["end_s"] for e in events], clock + 1e-9), len(events) - 1
    )
    phase_names = np.array([e["name"] for e in events])[ids]
    moving = np.array([p.limb for p in phases])[ids]
    support = np.array([p.rungs for p in phases])[ids]
    grip = np.array([p.grip for p in phases])[ids]
    arrays = {
        "time": clock,
        "qpos": q,
        "qvel": velocities(planner.model, q, DT),
        "ctrl": ctrl,
        "phase": phase_names,
        "moving": moving,
        "support": support,
        "grip": grip,
        "source_rung": np.tile(INITIAL, (len(q), 1)),
        "destination_rung": np.tile(np.array(INITIAL) + 1, (len(q), 1)),
    }
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "trajectory.npz", **arrays)
    manifest = {
        "scene": SCENE.as_posix(),
        "scene_sha256": str(fixture()["scene_sha256"]),
        "launch_sha256": file_hash(DEFAULT_FIXTURE),
        "joint_names": [planner.model.joint(j).name for j in range(planner.model.njnt)],
        "actuator_names": [
            planner.model.actuator(j).name for j in range(planner.model.nu)
        ],
        "site_names": SITES,
        "supports": SUPPORTS,
        "thresholds": THRESHOLDS,
        "units": "world m, s, rad, quaternion wxyz",
        "order": order,
        "source_run": (ARCHIVE / "free_left_1/release").as_posix(),
        "source_time_s": 7.0,
        "knot_s": knot_s,
        "control_dt_s": DT,
        "pelvis_shift_fraction": shift,
        "sole_setback_m": setback,
        "sole_yaw_rad": yaw,
        "pitch_xyz_m": planner.feet.pitch.tolist(),
        "events": events,
        "max_ik_position_error_m": np.linalg.norm(errors[:, :, :3], axis=2)
        .max(axis=0)
        .tolist(),
    }
    (output / "manifest.json").write_bytes(
        (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    )
    print(order, manifest["max_ik_position_error_m"], flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--order", nargs="+", required=True, choices=SUPPORTS)
    parser.add_argument("--knot", type=float, default=0.1)
    parser.add_argument("--shift", type=float, default=1.0)
    parser.add_argument("--setback", type=float, default=0.0)
    parser.add_argument("--yaw", type=float, default=0.0)
    args = parser.parse_args()
    order = tuple(SUPPORTS.index(n) for n in args.order)
    if len(set(order)) != len(order):
        parser.error("each limb can move once")
    generate(order, args.output, args.knot, args.shift, args.setback, args.yaw)


if __name__ == "__main__":
    main()
