"""Check the physical ladder adaptation against the seven 96279c4 terms."""
import pytest
import torch

from teleopit.sim.g1_o6_support.ascent_launch import load_launch_model
from train_mimic.tasks.tracking.mdp.g6_rewards import LadderRewards, TERMS, collision_slots


@pytest.fixture
def inputs():
    model = load_launch_model()
    calc = LadderRewards(model, 2, "cpu", .02)
    qpos = torch.zeros(2, model.nq)
    qpos[:, calc.qpos_ids] = calc.center
    args = dict(points=torch.zeros(2, 5, 3), targets=torch.zeros(2, 5, 3),
                weights=torch.ones(2, 5), required=torch.ones(2, 2, dtype=torch.bool),
                grasp=torch.ones(2, 2, dtype=torch.bool), ground=torch.zeros(2, dtype=torch.bool),
                action=torch.zeros(2, 29), qpos=qpos, qacc=torch.zeros(2, model.nv),
                collisions=torch.zeros(2))
    return calc, args


def test_seven_terms_and_dt(inputs):
    calc, args = inputs
    args["points"][0, :2, 0] = .7
    args["action"][0, 0] = 2
    args["qpos"][0, calc.qpos_ids[0]] += calc.half_range[0] + .15
    args["qacc"][0, calc.ankle_ids] = 100
    args["qacc"][0, 0] = 1e6  # free root is outside ankle cost
    args["collisions"][0] = 2
    args["grasp"][0] = False
    terms = calc.compute(**args)
    assert tuple(terms) == TERMS
    assert sum(terms.values())[1].item() == pytest.approx(.025)
    assert {k: v[0].item() for k, v in terms.items()} == pytest.approx(dict(
        target_pos=.005, target_gain=0, latch_break=-.04, action_rate_l2=-.00016,
        joint_limit=-.003, feet_acc=-.002, self_collisions=-.004))
    assert len(calc.ankle_ids) == 4


def test_partial_reset_progress_and_retargeting(inputs):
    calc, args = inputs
    args["points"][:, 0, 0] = .4
    args["action"][:, 1] = 1.
    calc.compute(**args)
    calc.reset(torch.tensor([0]))
    args["points"][:, 0, 0] = .3
    args["weights"][:, 0] = .5
    terms = calc.compute(**args)
    assert terms["target_gain"].tolist() == pytest.approx([0., .1])
    assert terms["action_rate_l2"].tolist() == pytest.approx([-.00004, 0.])
    args["targets"][:, 0, 0] = .3
    assert not calc.compute(**args)["target_gain"].any()
    args["points"][:, 0, 0] = .2
    assert calc.compute(**args)["target_gain"].tolist() == pytest.approx([-.1, -.1])


def test_grasp_cost_is_per_required_hand_until_recovery(inputs):
    calc, args = inputs
    args["grasp"][:] = False
    args["required"][0] = False
    args["required"][1, 1] = False
    for _ in range(3):
        assert calc.compute(**args)["latch_break"].tolist() == pytest.approx([0., -.02])
    args["grasp"][1, 0] = True
    assert not calc.compute(**args)["latch_break"].any()


def test_collision_slots_exclude_ladder_and_wrist_primaries():
    model = load_launch_model()
    slots = collision_slots(model)
    assert slots[model.geom("left_ladder_rung_07").id] == -1
    for name in ("left_wrist_yaw_link", "right_wrist_yaw_link", "pelvis"):
        assert (slots[model.geom_bodyid == model.body(name).id] == 0).all()
    torso = model.body("torso_link").id
    assert (slots == torso).any()


def test_warp_self_collision_counts_unique_links_and_excludes_ladder():
    import numpy as np
    import warp as wp
    from train_mimic.tasks.tracking.mdp.g6_batch import _self_contacts

    def ints(values, dtype=wp.int32):
        return wp.array(np.array(values, dtype=np.int32), dtype=dtype, device="cpu")

    # Duplicate contacts exceed 1 N only after including tangential force.
    # The third pair touches the ladder. The fourth is exactly at threshold.
    slots = ints([1, 2, -1, 3])
    hits = wp.zeros((2, 4), dtype=wp.int32, device="cpu")
    force = wp.array(np.array([[.8, .8, 0], [1., 0., 0.]], dtype=np.float32), device="cpu")
    args = [ints([4]), ints([0, 0, 0, 1]), ints([[0, 1], [0, 1], [2, 3], [1, 3]], wp.vec2i),
            ints([3]*4), ints([[0, 1, 2]]*4), force, slots, hits]
    wp.launch(_self_contacts, dim=4, inputs=args, device="cpu")
    wp.launch(_self_contacts, dim=4, inputs=args, device="cpu")
    assert hits.numpy().tolist() == [[0, 1, 1, 0], [0, 0, 0, 0]]
