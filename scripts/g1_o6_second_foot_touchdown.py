"""Generate the landing commands from the measured tread-3 approach to four-support capture."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from scripts.g1_o6_second_foot_hold import CAPTURE
from scripts.g1_o6_second_foot_matrix import DT, NativeBranch, fault
from scripts.g1_o6_second_foot_swing import issued_targets, ramp
from teleopit.sim.g1_o6.posture import world_vertices
from teleopit.sim.g1_o6_support.ascent_grasp_feedback import GraspFeedback
from teleopit.sim.g1_o6_support.ascent_toe_landing import ToeLanding

START = 22.0
PREVIEW_STATE = (
    Path(__file__).resolve().parents[1]
    / "docs/g1_o6/one_rung_ascent/second_foot/touchdown/grasp_preview_state.json"
)


def above_tread(stage, data, tread):
    """Check clearance of the part of the foot directly above the tread."""
    overlap, lateral = stage.sole.read(data)[:2]
    if overlap <= 0 or lateral <= 0.032 or stage.gap.minimum(data) < 0.005:
        return False
    rotation = data.geom_xmat[tread].reshape(3, 3)
    vertices = [
        (world_vertices(stage.model, data, geom) - data.geom_xpos[tread]) @ rotation
        for geom in stage.gap.hand
    ]
    half_size = stage.model.geom_size[tread]
    try:
        lowest = ToeLanding.lowest_over_tread(vertices, 0.0, half_size)
    except ValueError:
        return False
    return lowest - half_size[2] >= 0.005


def approach_target(sequence, tick, data, grasp):
    """Turn and lower the left leg while carrying forward the approach velocity."""
    time = tick * DT
    target = sequence[min(tick, len(sequence) - 1)].copy()
    age = (tick - len(sequence) + 1) * DT
    if age > 0:
        velocity = (sequence[-1] - sequence[-5]) / (4 * DT)
        target += velocity * 0.16 * (1 - np.exp(-age / 0.16))
    target[:6] += ramp(((tick - round(START / DT)) * DT) / 0.28) * np.array(
        [0.015, 0.035, 0.32, 0.06, 0.0, 0.0]
    )
    target[:6] += ramp((time - 22.13) / 0.22) * np.array(
        [0.08, 0.015, 0.045, -0.16, 0.3 * 0.16, 0.02]
    )
    target[4:6] += ramp((time - 22.07) / 0.24) * np.array([0.22, 0.14])
    if tick >= len(sequence):
        target = grasp.command(data, np.clip(target, *grasp.bounds.T), (7, 7))
    return np.clip(np.clip(target, *grasp.bounds.T), data.ctrl - DT, data.ctrl + DT)


def generate(parent, preview_state):
    start = round(START / DT)
    stage = NativeBranch(parent, start)
    data = stage.checkpoint
    grasp = GraspFeedback(stage.model, reserve_N=1.5)
    grasp.random.bit_generator.state = preview_state["random"]
    grasp.last_correction[:] = preview_state["last_correction"]
    sequence = parent["ctrl"][:-1]
    commands = list(sequence[:start])
    landing = None
    seat_at = None
    tread = stage.model.geom("left_ladder_rung_03").id
    for tick in range(start, round(CAPTURE / DT)):
        now = tick * DT
        command = approach_target(sequence, tick, data, grasp)
        loads = stage.reader.read(data)["force"].sum(axis=1)[:, 2]
        if landing is None and above_tread(stage, data, tread):
            seat_at = now
            landing = ToeLanding(
                stage.model,
                data,
                loads,
                side="left",
                destination=3,
                forward_x=data.site("left_foot").xpos[0] + 0.012,
                reach_s=0.03,
                descent_s=0.10,
            )
        if landing is not None:
            seated = landing.command(data, now - seat_at, loads)[:6]
            command[:6] += ramp((now - seat_at) / 0.13) * (seated - command[:6])
            command[:6] = np.clip(command[:6], data.ctrl[:6] - DT, data.ctrl[:6] + DT)
        phase = "left_foot_land" if landing is not None else "left_foot_traverse"
        data.ctrl[:] = command
        commands.append(command.copy())
        for sub in range(20):
            mujoco.mj_step(stage.model, data)
            status = stage.reader.read(data)
            reason = fault(status, phase, stage.gap.minimum(data))
            if reason:
                raise RuntimeError(f"{reason} at {now + sub * 0.001:.3f} s")
        mujoco.mj_forward(stage.model, data)
    if not stage.reader.read(data)["stable"][2, 1]:
        raise RuntimeError("Left foot lacks stable tread-3 contact at hold capture")
    return np.asarray(commands), seat_at


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("approach", type=Path, help="Native corridor archive")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--check",
        type=Path,
        help="Compare to the corresponding prefix of the landing archive",
    )
    parser.add_argument(
        "--preview-state",
        type=Path,
        default=PREVIEW_STATE,
        help="Initial grasp-controller search state",
    )
    args = parser.parse_args()
    with np.load(args.approach, allow_pickle=False) as parent:
        commands, seat_at = generate(
            parent, json.loads(args.preview_state.read_bytes())
        )
    if args.check:
        np.testing.assert_array_equal(
            commands, issued_targets(args.check)[: len(commands)]
        )
    args.out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        args.out / "issued.npz", time_s=np.arange(len(commands)) * DT, ctrl=commands
    )
    print(
        f"Generated {len(commands)} commands through {CAPTURE:.3f} s. Descent began at {seat_at:.3f} s."
    )


if __name__ == "__main__":
    main()
