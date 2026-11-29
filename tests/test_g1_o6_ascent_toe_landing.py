"""Regression for the attained toe placement and the native actuator command limits."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from scripts.g1_o6_ascent_physics import observe, prepare
from teleopit.sim.g1_o6_support.ascent_launch import DEFAULT_FIXTURE
from teleopit.sim.g1_o6_support.ascent_toe_landing import ToeLanding


@pytest.mark.parametrize(
    "name,start,parameters",
    [
        ("commands.npz", 6.70, {}),
        (
            "deep_commands.npz",
            7.48,
            {"forward_x": -0.59, "reach_s": 0.28, "descent_s": 0.50},
        ),
    ],
)
def test_toe_landing_reproduces_first_five_control_intervals(name, start, parameters):
    """Retain the physical command splice from the archived airborne state."""
    path = Path("docs/g1_o6/one_rung_ascent/right_foot_transfer") / name
    with np.load(path) as recording:
        reference = recording["ctrl"]
    env, _ = prepare(None, DEFAULT_FIXTURE)
    model, data = env.model, env.data
    splice = round(start / 0.02)
    for command in reference[:splice]:
        data.ctrl[:] = command
        mujoco.mj_step(model, data, nstep=20)
        mujoco.mj_forward(model, data)
    rungs = [7, 7, 2, 3]
    fz = observe(env, rungs)[0]["fz"]
    landing = ToeLanding(model, data, fz, **parameters)
    for index in range(5):
        cmd = landing.command(data, index * 0.02, fz)
        np.testing.assert_allclose(cmd, reference[splice + index], rtol=0, atol=1e-8)
        data.ctrl[:] = cmd
        mujoco.mj_step(model, data, nstep=20)
        fz = observe(env, rungs)[0]["fz"]
        mujoco.mj_forward(model, data)
