"""Regulate all four G6 supports after the measured left-foot touchdown on tread 3."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from scripts.g1_o6_second_foot_matrix import DT, NativeBranch, fault
from scripts.g1_o6_second_foot_stance import FullStance
from scripts.g1_o6_second_foot_swing import issued_targets, ramp
from teleopit.sim.g1_o6.posture import geom_clearance

CAPTURE = 22.320
RUNG_ASSIGNMENT = (7, 7, 3, 3)


class FourSupportHold(FullStance):
    """Match the attained leg preload, then track both grasp forces and left-sole load."""

    def __init__(
        self, stage, data, *, clearance_weight=0.0, margin=0.014, com_offset=0.0
    ):
        super().__init__(stage, data, support_rungs=RUNG_ASSIGNMENT)
        self.reader = stage.reader
        self.horizon = 65
        self.left_foot_force = 32.0
        self.clearance_weight = clearance_weight
        self.margin = margin
        self.com_offset = com_offset
        self.clearance_active = False
        self.tread = self.m.geom("left_ladder_rung_04").id
        self.thigh = [
            self.m.geom(f"left_hip_yaw_omni_{number:03d}_collision").id
            for number in (48, 50, 53, 54, 57, 58)
        ]
        standing = self.held
        self.held = data.ctrl.copy()
        self.held[:29] += 0.30 * (standing - self.held)[:29]
        self.foot_orientation = data.site_xmat[self.sites[1]].reshape(3, 3).copy()
        self.captured_com_x = self.first[0]

    def observation(self, data):
        values = super().observation(data)
        contact = self.reader.read(data)
        values = np.r_[values, contact["force"][2, 1, 2], contact["slip"][2, 1]]
        if self.clearance_active:
            gaps = [
                geom_clearance(self.m, data, g, self.tread, max_distance=0.08)[0]
                for g in self.thigh
            ]
            values = np.r_[values, np.minimum(gaps, self.margin)]
        return values

    def reference(self, k):
        target = np.r_[super().reference(k), self.left_foot_force, 0.0]
        if self.clearance_active:
            target = np.r_[target, np.full(len(self.thigh), self.margin)]
        return target

    def weights(self, predicted, reference):
        extra = 2 + (len(self.thigh) if self.clearance_active else 0)
        weights = np.r_[
            super().weights(predicted[:-extra], reference[:-extra]), 0.055, 24.0
        ]
        if self.clearance_active:
            weights = np.r_[weights, np.full(len(self.thigh), self.clearance_weight)]
        return weights

    def command(self, data, k):
        now = (round(CAPTURE / DT) + k) * DT
        if self.clearance_weight and now >= 22.94 and not self.clearance_active:
            self.clearance_active = True
            self.J = None
        if self.clearance_active:
            self.first[0] = self.captured_com_x + self.com_offset * ramp(
                (now - 22.94) / 0.75
            )
        # Both feet are loaded at capture. Enter the full 41-actuator feedback immediately.
        return super().command(data, k + 25)


def generate(parent, count, controller_options):
    start = round(CAPTURE / DT)
    stage = NativeBranch(parent, start)
    data = stage.checkpoint
    hold = FourSupportHold(stage, data, **controller_options)
    commands = list(parent["ctrl"][:start])
    uninterrupted = 0
    accepted = False
    for k in range(count):
        data.ctrl[:] = hold.command(data, k)
        commands.append(data.ctrl.copy())
        phase = "left_foot_load" if accepted else "left_foot_land"
        for sub in range(20):
            mujoco.mj_step(stage.model, data)
            obs = stage.reader.read(data)
            reason = fault(obs, phase, stage.gap.minimum(data))
            loaded = obs["stable"][2, 1] and not obs["touched"][2, 0]
            if accepted and not loaded and reason is None:
                reason = "left_foot_post_acceptance"
            if reason:
                return np.asarray(commands), {
                    "time_s": round((start + k) * DT + sub * 0.001, 3),
                    "first_gate": reason,
                    "unintended": obs["wrong"],
                }
            uninterrupted = uninterrupted + 1 if loaded else 0
            accepted |= uninterrupted >= 500
        mujoco.mj_forward(stage.model, data)
    return np.asarray(commands), None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "parent", type=Path, help="Complete native touchdown command archive"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--check", type=Path, help="Compare all issued targets to a native hold archive"
    )
    parser.add_argument("--ticks", type=int, default=165)
    parser.add_argument("--clearance-weight", type=float, default=0.0)
    parser.add_argument("--margin", type=float, default=0.014)
    parser.add_argument("--com-offset", type=float, default=0.0)
    args = parser.parse_args()
    if args.ticks <= 0 or args.margin <= 0 or args.clearance_weight < 0:
        parser.error("Use positive ticks and margin and a nonnegative clearance weight")
    options = dict(
        clearance_weight=args.clearance_weight,
        margin=args.margin,
        com_offset=args.com_offset,
    )
    with np.load(args.parent, allow_pickle=False) as parent:
        commands, first_failure = generate(parent, args.ticks, options)
    if args.check:
        np.testing.assert_array_equal(commands, issued_targets(args.check))
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / "issued.npz", time_s=np.arange(len(commands)) * DT, ctrl=commands
    )
    (args.out / "outcome.json").write_text(
        json.dumps({"first_failure": first_failure}, indent=2) + "\n"
    )
    print(len(commands), first_failure)


if __name__ == "__main__":
    main()
