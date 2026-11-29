from pathlib import Path

import mujoco
import numpy as np
import pytest

from teleopit.sim.g1_o6_support.ascent_feet import FeetPlan, StaticSupport


@pytest.fixture(scope="module")
def launch():
    root = Path(__file__).resolve().parents[1] / "outputs/g1_o6"
    scene = root / "g6_thumb_reference/runs/control_screen/scene.mjb"
    commands = root / "rung7_redistribution_verified/free_left_1/release/commands.npz"
    if not (scene.exists() and commands.exists()):
        pytest.skip("requires the archived G6 redistribution fixture")
    model = mujoco.MjModel.from_binary_path(str(scene))
    data = mujoco.MjData(model)
    with np.load(commands) as archive:
        data.qpos[:] = archive["qpos"][
            np.flatnonzero(np.isclose(archive["time"], 7.0))[0]
        ]
    mujoco.mj_forward(model, data)
    return model, data


@pytest.mark.parametrize("side", ("left", "right"))
def test_sole_passes_outside_tread_with_launch_orientation(launch, side):
    model, data = launch
    plan = FeetPlan(model, data)
    site = data.site(side + "_foot")
    pitch = (
        data.geom("left_ladder_rung_03").xpos - data.geom("left_ladder_rung_02").xpos
    )
    np.testing.assert_allclose(plan.sole(side, 0)[0], site.xpos)
    np.testing.assert_allclose(plan.sole(side, 1)[0], site.xpos + pitch)
    for p in np.linspace(0, 1, 101):
        center, rotation = plan.sole(side, p)
        np.testing.assert_allclose(rotation, site.xmat.reshape(3, 3))
        travel = center - site.xpos
        if 0.17 < travel[2] < pitch[2] + 0.005:
            assert travel[0] < -0.06 or p > 0.75
    pelvis, com, width = plan.body(1.0)
    np.testing.assert_allclose(pelvis, data.body("pelvis").xpos + pitch)
    np.testing.assert_allclose(com, data.body("pelvis").subtree_com + pitch)
    shifted, _, _ = plan.body(0.0, side, 1.0)
    assert (shifted[1] - data.body("pelvis").xpos[1]) * site.xpos[1] < 0
    assert np.all(width > 0)


def test_static_load_balances_at_launch_and_rejects_missing_support(launch):
    model, data = launch
    screen = StaticSupport(model)
    solution = screen.evaluate(data, [7, 7, 2, 2])
    assert solution["feasible"]
    gravity = model.body("pelvis").subtreemass[0] * model.opt.gravity
    np.testing.assert_allclose(
        np.sum(solution["force_world_N"], axis=0), -gravity, atol=1e-6
    )
    assert solution["moment_residual_Nm"] < 1e-6
    assert solution["torque_margin_fraction"] > 0
    assert solution["friction_margin_N"] >= -1e-6
    one_foot = screen.evaluate(data, [7, 7, 2, 0], com_corridor=True)
    assert one_foot["feasible"]
    assert one_foot["minimum_required_hand_excess_N"] == 0.0
    assert one_foot["com_lateral_foreaft_halfwidth_m"] > 0.005
    np.testing.assert_allclose(one_foot["force_world_N"][3], 0.0)
    wrong = screen.evaluate(data, [7, 7, 2, 3])
    assert not wrong["feasible"]
    assert wrong["missing_supports"] == ["right_foot"]
    unsupported = screen.evaluate(data, [7, 0, 0, 0])
    assert not unsupported["feasible"]
