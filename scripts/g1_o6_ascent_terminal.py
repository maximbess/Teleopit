"""Regenerate the terminal posture and two-hand hold from a measured acquisition."""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from scripts.g1_o6_ascent_terminal_fit import fit_posture
from scripts.g1_o6_second_foot_matrix import DT, NativeBranch
from scripts.g1_o6_three_support_reach import smooth
from teleopit.sim.g1_o6_support.ascent_grasp_feedback import GraspFeedback


def posture_increments(reference, ticks):
    """Emit the body-joint offset for each motor tick while both hands grip 8."""
    start, tilt, advance, hold = reference["switch_ticks"]
    direction = reference["upright_direction"]
    path = reference["advance_waypoints"]
    tilt_gain, advance_gain = reference["gains"]
    tilt_duration, advance_duration = reference["durations"]
    previous_fraction = 0.0
    previous_pose = path[0]
    segments = len(path) - 1
    for tick in range(start, ticks):
        if tilt <= tick < advance:
            fraction = tilt_gain * smooth((tick - tilt) * DT / tilt_duration)
            yield (fraction - previous_fraction) * direction
            previous_fraction = fraction
        elif advance <= tick < hold:
            fraction = advance_gain * smooth((tick - advance) * DT / advance_duration)
            segment = segments * fraction
            lower = min(segments - 1, int(segment))
            pose = path[lower] + (segment - lower) * (path[lower + 1] - path[lower])
            yield pose - previous_pose
            previous_pose = pose
        else:
            yield None


def verify_commands(archive, reference):
    """Reintegrate the lower prefix, then issue and check each feedback command."""
    direction, path = fit_posture(archive, reference["switch_ticks"])
    np.testing.assert_array_equal(direction, reference["upright_direction"])
    np.testing.assert_array_equal(path, reference["advance_waypoints"])
    start = int(reference["switch_ticks"][0])
    stop = len(archive["time"]) - 1
    stage = NativeBranch(archive, start)
    data = stage.checkpoint
    switches = set(reference["switch_ticks"])
    for tick, change in enumerate(posture_increments(reference, stop), start):
        if tick in switches:
            # Each physical stage starts its own seeded search for grip corrections.
            grasp = GraspFeedback(stage.model, reserve_N=1.6)
        command = data.ctrl.copy()
        if change is not None:
            command[: len(change)] += change
            command = np.clip(command, *grasp.bounds.T)
            command = np.clip(command, data.ctrl - DT, data.ctrl + DT)
        command = grasp.command(data, command, (8, 8))
        np.testing.assert_array_equal(
            command, archive["ctrl"][tick], err_msg=f"Motor tick {tick}"
        )
        data.ctrl[:] = command
        mujoco.mj_step(stage.model, data, nstep=20)
        mujoco.mj_forward(stage.model, data)
    np.testing.assert_array_equal(data.qpos, archive["qpos"][-1])
    np.testing.assert_array_equal(data.qvel, archive["qvel"][-1])
    return stop - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    with (
        np.load(args.archive, allow_pickle=False) as archive,
        np.load(args.reference, allow_pickle=False) as reference,
    ):
        count = verify_commands(dict(archive), dict(reference))
    print(f"Matched {count} native motor commands and the final floating state.")


if __name__ == "__main__":
    main()
