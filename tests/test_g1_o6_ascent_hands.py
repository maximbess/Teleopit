from pathlib import Path

import mujoco
import numpy as np
import pytest

from teleopit.sim.g1_o6.posture import geom_clearance
from teleopit.sim.g1_o6_support.ascent_hands import HandTransfer

OUTPUT = Path(__file__).resolve().parents[1] / "outputs/g1_o6"
ARCHIVE = OUTPUT / "rung7_redistribution_verified"
SCENE = OUTPUT / "g6_thumb_reference/runs/control_screen/scene.mjb"


@pytest.fixture(scope="module")
def launch():
    if not SCENE.exists() or not ARCHIVE.exists():
        pytest.skip("requires compiled G6 scene and verified rung-7 release archives")
    model = mujoco.MjModel.from_binary_path(str(SCENE))
    with np.load(ARCHIVE / "free_left_1/release/commands.npz") as trace:
        i = np.flatnonzero(trace["phase"] == "opening1")[0] - 1
        return model, trace["qpos"][i], trace["ctrl"][i]


@pytest.mark.parametrize("destination", [7, 8])
@pytest.mark.parametrize("side", ["left", "right"])
def test_rung_relative_open_pass_and_regrasp(launch, side, destination):
    model, qpos, ctrl = launch
    hand = HandTransfer.from_archive(model, qpos, ctrl, ARCHIVE, side, 7, destination)
    data = mujoco.MjData(model)
    start = hand.at_rung(7)
    rung = model.geom(f"left_ladder_rung_{destination:02d}").id
    digit_geoms = {
        g
        for g in range(model.ngeom)
        if model.geom(g).name.startswith(side + "_o6") and model.geom_contype[g]
    }
    obstacles = {
        g
        for g in range(model.ngeom)
        if "_ladder_" in model.geom(g).name and model.geom_contype[g]
    }
    measured_groups = set()
    open_gap = 1.0
    for stage in ("release", "retreat", "traverse", "approach", "close", "hold"):
        for u in np.linspace(0, 1, 17):
            target = hand.sample(stage, u)
            # Move the whole robot to realize the requested wrist rigid transform.
            # This tests just the hand against both ladders, independently of arm IK.
            data.qpos[:] = qpos
            data.qpos[:3] += target.position - start.position
            data.qpos[hand.qpos_ids] = target.digit_qpos
            mujoco.mj_forward(model, data)
            for c in data.contact:
                a, b = c.geom
                if b in digit_geoms:
                    a, b = b, a
                if a not in digit_geoms or b not in obstacles:
                    continue
                assert b == (
                    model.geom("left_ladder_rung_07").id
                    if stage in ("release", "retreat")
                    else rung
                )
                assert stage in ("release", "close", "hold")
                if stage == "hold":
                    name = model.geom(a).name
                    group = next(
                        f
                        for f in ("thumb", "index", "middle", "ring", "pinky")
                        if f in name
                    )
                    assert (c.pos[2] < data.geom_xpos[rung, 2]) == (group == "thumb")
                    measured_groups.add(group)
            if stage == "traverse":
                open_gap = min(
                    open_gap,
                    *(
                        geom_clearance(model, data, a, b)[0]
                        for a in digit_geoms
                        for b in obstacles
                    ),
                )
    assert measured_groups == {"thumb", "index", "middle", "ring", "pinky"}
    assert open_gap >= 0.005
    np.testing.assert_array_equal(
        hand.sample("release", 0).digit_qpos, qpos[hand.qpos_ids]
    )
    np.testing.assert_array_equal(
        hand.sample("hold", 1).digit_ctrl, ctrl[hand.actuator_ids]
    )
    assert hand.sample("release", 0.5).grip_request < 0
    assert hand.sample("close", 0.5).grip_request > 0
    assert hand.sample("traverse", 0.5).support_rung == 0
    assert hand.at_rung(destination).support_rung == destination
