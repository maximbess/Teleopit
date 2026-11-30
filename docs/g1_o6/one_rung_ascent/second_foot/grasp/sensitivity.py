"""Measure the left ring response to signed closure perturbations on the nominal path."""

import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from scripts.g1_o6_ascent_physics import DEFAULT_FIXTURE, prepare  # noqa: E402
from teleopit.sim.g1_o6_support.ascent_grasp_feedback import GraspFeedback  # noqa: E402

SOURCE = ROOT / "docs/g1_o6/one_rung_ascent/left_foot_liftoff"
RING = "left_o6_lh_ring_mcp_pitch_servo"
BOUNDARY = 941
START = (
    965  # 19.300 s, immediately before the sustained opening of the published target
)
RAMP = 8  # ticks


def delta(i, amplitude):
    u = np.clip((i - START + 1) / RAMP, 0.0, 1.0)
    return amplitude * u * u * (3 - 2 * u)


def seed(env, archive):
    for command in archive["ctrl"][:BOUNDARY]:
        env.data.ctrl[:] = command
        mujoco.mj_step(env.model, env.data, nstep=20)
        mujoco.mj_forward(env.model, env.data)
    np.testing.assert_array_equal(env.data.qpos, archive["qpos"][BOUNDARY])
    np.testing.assert_array_equal(env.data.qvel, archive["qvel"][BOUNDARY])


def commands(archive):
    return np.vstack([archive["ctrl"][:-1], archive["continuation_ctrl"]])


def execute(model, data, archive, amplitude, callback):
    ring = model.actuator(RING).id
    joint = model.actuator_trnid[ring, 0]
    for i, nominal in enumerate(commands(archive)[BOUNDARY:], BOUNDARY):
        requested = nominal[ring] + delta(i, amplitude)
        target = np.clip(requested, *model.jnt_range[joint])
        previous = data.ctrl[ring]
        data.ctrl[:] = nominal
        data.ctrl[ring] = np.clip(target, previous - 0.02, previous + 0.02)
        for j in range(20):
            mujoco.mj_step(model, data)
            callback(i * 20 + j, data, nominal, requested)
        mujoco.mj_forward(model, data)


def main():
    archive = dict(np.load(SOURCE / "whole_body/commands.npz"))
    env, _ = prepare(None, DEFAULT_FIXTURE)
    seed(env, archive)
    model = env.model
    feedback = GraspFeedback(model)
    for amplitude in (-0.02, -0.005, 0.0, 0.005, 0.02):
        scratch = mujoco.MjData(model)
        mujoco.mj_copyData(scratch, model, env.data)
        values = []

        def sample(tick, d, nominal, requested):
            if tick >= 19480:
                values.append(feedback.loads(d, [7, 7])[0])

        execute(model, scratch, archive, amplitude, sample)
        forces = np.array(values)
        lost = np.where(np.min(forces, axis=1) == 0)[0]
        print(
            amplitude,
            "ring at 19.566 s",
            forces[86, 3],
            "left loss",
            lost[0] + 19480 if len(lost) else None,
            "ring at 19.540",
            forces[60, 3],
            "minimum",
            forces.min(axis=0),
            flush=True,
        )


if __name__ == "__main__":
    main()
