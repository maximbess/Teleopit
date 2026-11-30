"""Acquire rung 8 from the seated floating lower-launch approach."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from scripts.g1_o6_three_support_reach import (
    CAPTURE,
    DT,
    START,
    NativeBranch,
    SeatedReach,
    smooth,
)
from teleopit.sim.g1_o6_support.ascent_grasp_feedback import GraspFeedback


class UpperClosure(SeatedReach):
    """Keep the live LH and sole feedback while closing at a measured wrist reference."""

    def __init__(self, stage, data, reference):
        super().__init__(stage, data)
        self.reference = reference
        self.upper_start = None
        self.previous_upper_goal = None
        self.destination_grip = GraspFeedback(self.m, reserve_N=1.5)

    def arm_target(self, data, elapsed):
        super().arm_target(data, elapsed)
        now = round(CAPTURE + elapsed, 3)
        if now < 29.600:
            return

        site = self.sites[3]
        current = data.site_xpos[site]
        current_rot = data.site_xmat[site].reshape(3, 3)
        if self.upper_start is None:
            self.upper_start = (current.copy(), current_rot.copy())
        initial, initial_rot = self.upper_start
        target_clock = np.clip(now - 29.6 + 30.12, 30.12, 31.72)
        index = round(target_clock / DT) - 1506
        fraction = smooth((now - 29.6) / 0.70)
        position = initial + (self.reference["position"][index] - initial) * fraction
        delta_rot = Rotation.from_matrix(
            self.reference["rotation"][index] @ initial_rot.T
        )
        orientation = (
            Rotation.from_rotvec(fraction * delta_rot.as_rotvec()).as_matrix()
            @ initial_rot
        )
        self.initial[15:18] += position - self.previous_target
        self.orientation[3] = orientation
        arm = self.grasp.arms[1]
        dofs = self.grasp.dofs[arm]
        linear = np.zeros((3, self.m.nv))
        angular = linear.copy()
        mujoco.mj_jacSite(self.m, data, linear, angular, site)
        matrix = np.vstack(
            (linear[:, dofs], 0.12 * angular[:, dofs], 0.026 * np.eye(len(arm)))
        )
        if self.previous_upper_goal is None:
            self.previous_upper_goal = (position.copy(), orientation.copy())
        last, last_rot = self.previous_upper_goal
        displacement = position - last + 0.095 * (position - current)
        rotation = (
            Rotation.from_matrix(orientation @ last_rot.T).as_rotvec()
            + 0.08 * Rotation.from_matrix(orientation @ current_rot.T).as_rotvec()
        )
        change = np.linalg.lstsq(
            matrix, np.r_[displacement, 0.12 * rotation, np.zeros(7)], rcond=0.003
        )[0]
        self.arm_delta[arm] += np.clip(change, -0.020, 0.020)
        self.previous_upper_goal = (position.copy(), orientation.copy())
        self.open_ctrl = self.reference["fingers"][index]

    def command(self, data, k):
        nominal = super().command(data, k)
        if (
            self.upper_start is not None
            and self.stage.reader.read(data)["ordered"][1, 1].all()
        ):
            nominal = self.destination_grip.command(data, nominal, (0, 8))
        return nominal


def generate(parent, count, reference, tail_start=None):
    stage = NativeBranch(parent, START)
    data = stage.checkpoint
    closure = UpperClosure(stage, data, reference)
    issued = list(parent["ctrl"][:START])
    hold = GraspFeedback(stage.model, reserve_N=1.5)
    for k in range(count):
        if tail_start is None or k + START < tail_start:
            command = closure.command(data, k)
        else:
            command = hold.command(data, data.ctrl.copy(), (7, 8))
        data.ctrl[:] = command
        issued.append(command.copy())
        mujoco.mj_step(stage.model, data, nstep=20)
        mujoco.mj_forward(stage.model, data)
    return np.asarray(issued)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--ticks", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--grasp-only-from", type=float)
    args = parser.parse_args()
    tail = None if args.grasp_only_from is None else round(args.grasp_only_from / DT)
    with np.load(args.parent) as source, np.load(args.reference) as goals:
        ctrl = generate(dict(source), args.ticks, dict(goals), tail)
    if args.check:
        with np.load(args.check) as expected:
            np.testing.assert_array_equal(ctrl, expected["ctrl"][: len(ctrl)])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, ctrl=ctrl, time=np.arange(len(ctrl)) * DT)
