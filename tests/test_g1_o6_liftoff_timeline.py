"""Uncapped sole-clearance regression against the published floating replay."""

from pathlib import Path

import mujoco
import numpy as np


def test_timeline_measures_uncapped_clearance_at_the_published_endpoint():
    from scripts.g1_o6_ascent_physics import DEFAULT_FIXTURE, prepare
    from scripts.g1_o6_liftoff_timeline import SoleGeometry

    run = Path("docs/g1_o6/one_rung_ascent/left_foot_liftoff")
    env, _ = prepare(None, DEFAULT_FIXTURE)
    model, data = env.model, env.data
    with np.load(run / "commands.npz") as stream:
        commands = stream["ctrl"][:-1]
    for cmd in commands[:-1]:
        data.ctrl[:] = cmd
        mujoco.mj_step(model, data, nstep=20)
        mujoco.mj_forward(model, data)
    data.ctrl[:] = commands[-1]
    mujoco.mj_step(model, data, nstep=19)
    mujoco.mj_forward(model, data)
    geometry = SoleGeometry(model)
    gap, pairs = geometry.clearance(data)
    assert geometry.source_contacts(data) == 0
    np.testing.assert_allclose(gap, [0.0327127824] * 3, atol=1e-9, rtol=0)
    assert list(pairs[0]) == ["left_foot_omni_019_collision", "left_ladder_rung_02"]
