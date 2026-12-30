"""Protect the mirrored policy diagnostic against changes to temporal-v3."""
import torch

from scripts.g6_symmetry_probe import Reflection, read
from train_mimic.tasks.tracking.mdp.g6_controller import G6ClimbEnv
from train_mimic.tasks.tracking.mdp.g6_policy import PolicyInputs
from train_mimic.tasks.tracking.mdp.g6_sample import load_training_sampler


def test_reflected_policy_inputs_match_paired_native_resets():
    env = G6ClimbEnv()
    sampler = load_training_sampler()
    inputs = PolicyInputs(env.model, "cpu")
    reflection = Reflection(env.model)
    for p, q in zip(sampler.static_poses, sampler.reflected_poses, strict=True):
        a = read(inputs, env, env.reset(pose=p))
        b = read(inputs, env, env.reset(pose=q))
        before = a.clone()
        mirrored = reflection.actor(a)
        for key in ("actor", "actor_history", "actor_ladder"):
            torch.testing.assert_close(mirrored[key], b[key], rtol=0, atol=1e-5)
            torch.testing.assert_close(a[key], before[key])

    # The static resets alone cannot exercise nonzero past actions.
    frames = torch.randn(4, 10, 136)
    torch.testing.assert_close(reflection.frame(reflection.frame(frames)), frames)
    action = torch.linspace(-1., 1., 29)
    offset = torch.from_numpy(env.offset)
    scale = torch.from_numpy(env.scale)
    torch.testing.assert_close(reflection.joints(offset + action * scale),
                               offset + reflection.joints(action) * scale)


def test_contact_audit_compares_opposite_hands_within_each_pair():
    import numpy as np
    from scripts.g6_contact_audit import counts

    # A unilateral left grasp and its correct reflection. A second pair
    # incorrectly produces a left grasp in both orientations.
    flags = np.zeros((4, 6), dtype=int)
    flags[:, :2] = [[1, 0], [0, 1], [1, 0], [1, 0]]
    flags[0, 5] = 1
    result = counts(flags)
    assert result["grasp"] == dict(left=.75, right=.25, left_only=2, right_only=0)
    assert result["foot_load"]["right_only"] == 1
    assert result["hand_load"]["right_only"] == 0
