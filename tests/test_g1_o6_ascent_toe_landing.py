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


@pytest.mark.parametrize("ankle_delta", [0.0, -0.15])
def test_left_landing_fits_the_compiled_tread_beneath_the_swept_sole(ankle_delta):
    from teleopit.sim.g1_o6.posture import world_vertices
    from teleopit.sim.g1_o6_support.ascent_launch import load_launch_model

    model = load_launch_model()
    data = mujoco.MjData(model)
    path = Path("docs/g1_o6/one_rung_ascent/left_foot_liftoff/whole_body/commands.npz")
    with np.load(path) as recording:
        data.qpos[:] = recording["qpos"][941]
        data.ctrl[:] = recording["ctrl"][940]
    data.qpos[model.joint("left_ankle_pitch_joint").qposadr] += ankle_delta
    mujoco.mj_forward(model, data)
    landing = ToeLanding(model, data, np.zeros(4), side="left", destination=3)
    feet = [
        g
        for g in range(model.ngeom)
        if model.geom(g).name.startswith("left_foot_") and model.geom_contype[g]
    ]
    vertices = np.vstack([world_vertices(model, data, g) for g in feet])
    rung = model.geom("left_ladder_rung_03")
    origin = data.site("left_foot").xpos
    np.testing.assert_allclose(landing.goal(0), origin)
    reach = landing.goal(landing.reach_s)
    assert reach[0] > origin[0] and reach[2] == pytest.approx(origin[2])
    end = landing.goal(landing.reach_s + landing.descent_s)
    local = (vertices + end - origin - data.geom_xpos[rung.id]) @ data.geom_xmat[
        rung.id
    ].reshape(3, 3)
    overlap = min(local[:, 0].max(), rung.size[0]) - max(
        local[:, 0].min(), -rung.size[0]
    )
    assert overlap >= 0.04 - 1e-9
    data.qpos[:3] += end - origin
    mujoco.mj_forward(model, data)
    contacts = [
        c for c in data.contact if rung.id in c.geom and any(g in feet for g in c.geom)
    ]
    assert contacts
    assert min(c.dist for c in contacts) == pytest.approx(-0.001, abs=0.0002)
    assert all(model.actuator(i).name.startswith("left_") for i in landing.swing_leg)
    assert all(model.actuator(i).name.startswith("right_") for i in landing.stance_leg)
