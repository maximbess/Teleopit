"""Cross-check the batched contact classifier against the reference on identical contacts."""
import numpy as np
import torch

from teleopit.sim.g1_o6_support.pose_contacts import contact_group, hand_body
from teleopit.sim.g1_o6_support.regrasp_measure import hand_state
from train_mimic.tasks.tracking.mdp.g6_batch import Batch


def test_warp_grasps_match_reference_on_warp_contacts():
    batch = Batch(6, "cpu", 42)
    obs = batch.observe()
    targets = torch.where(batch.demo[:, None], batch.rungs[batch.frames], batch.static_rungs)
    data = batch.data
    count = int(data.nacon.numpy()[0])
    assert count <= data.naconmax
    assert np.all(data.nefc.numpy() <= data.njmax)
    contacts = data.contact
    forces = data.efc.force.numpy()
    for world, target in enumerate(targets.tolist()):
        for h, side in enumerate(("left", "right")):
            details = []
            for j in np.flatnonzero(contacts.worldid.numpy()[:count] == world):
                geoms = [batch.model.geom(int(g)) for g in contacts.geom.numpy()[j]]
                bodies = [batch.model.body(int(g.bodyid[0])).name for g in geoms]
                hand = [hand_body(body, side) for body in bodies]
                if sum(hand) != 1:
                    continue
                k = hand.index(True)
                addr = contacts.efc_address.numpy()[j, 0]
                details.append(dict(
                    target=geoms[1-k].name == f"left_ladder_rung_{target[h]:02d}",
                    normal_force_N=forces[world, addr] if addr >= 0 else 0.,
                    group=contact_group(bodies[k]),
                    position_world_m=contacts.pos.numpy()[j],
                    normal_on_hand_world=contacts.frame.numpy()[j, 0] * (1 if k else -1),
                ))
            height = float(batch.rung_z[max(1, target[h])])
            expected = hand_state(details, height) == "grasp"
            assert bool(obs[world, 35+h]) == expected


def test_profiler_tracks_substeps_without_changing_contact_limits():
    from scripts.g6_profile_sim import ProfileBatch

    batch = ProfileBatch(2, "cpu", 42)
    batch.observe()
    obs, rewards, _, _ = batch.step(torch.zeros(2, 29))
    assert torch.isfinite(obs).all() and torch.isfinite(rewards).all()
    torch.testing.assert_close(rewards, sum(batch.reward_terms.values()))
    assert not batch.reward_terms["target_gain"].any()
    assert batch.data.njmax == 1200 and batch.data.naconmax == 400
    assert batch.counters["nefc"].size == 8
    assert batch.counters["nacon"].size == 4
    assert np.all(batch.counters["solver_niter"].numpy() > 0)
    assert np.max(batch.counters["nefc"].numpy()) < batch.data.njmax
    assert np.max(batch.counters["nacon"].numpy()) < batch.data.naconmax

def test_randomized_warp_temporal_controller():
    import warp as wp
    from train_mimic.tasks.tracking.mdp.g6_policy import PolicyInputs

    batch = Batch(2, "cpu", 42, randomize=True)
    inputs = PolicyInputs(batch.model, "cpu")
    first = inputs.batch(batch, batch.observe())
    assert wp.to_torch(batch.wm.geom_friction).shape[0] == 2
    torso = wp.to_torch(batch.wm.body_ipos)[:, batch.torso]
    assert not torch.equal(torso[0], torso[1])
    action = torch.full((2, 29), .01)
    obs, _, _, _ = batch.step(action)
    assert not batch.invalid_state().any()
    torch.testing.assert_close(batch.ctrl[:, :29], batch.offset + batch.scale * action)
    later = inputs.batch(batch, obs)
    torch.testing.assert_close(later["actor_history"][:, -2], first["actor"])
    torch.testing.assert_close(later["actor"][:, 99:128], action)
    assert all(t.isfinite().all() for t in later.values())


def test_warp_holds_original_and_mirrored_endpoints_until_step_250(monkeypatch):
    batch = Batch(3, "cpu", 42)
    # Exercise the final frame of each recording without simulating 250 steps.
    monkeypatch.setattr(batch, "_simulate", lambda: None)
    n = len(batch.sampler.intent)
    batch.demo[:] = torch.tensor([True, True, False])
    batch.end_frames[:] = torch.tensor([n - 1, 2*n - 1, 0])
    batch.frames[:] = batch.end_frames
    batch.age[:] = 248
    action = torch.zeros(3, 29)
    for step in (249, 250):
        obs, _, done, ground = batch.step(action)
        assert not ground.any()
        assert done.tolist() == [step == 250] * 3
        assert batch.frames.tolist() == [n - 1, 2*n - 1, 0]
        torch.testing.assert_close(obs[:2, -2:], batch.intent[batch.end_frames[:2]])


def test_demo_noise_is_applied_once_per_draw_without_changing_cache(monkeypatch):
    batch = Batch(1, "cpu", 42, random_fraction=0)
    sample = batch.first_sample
    end = int(batch.end_frames[0])
    clean = batch.goals[end].copy()
    monkeypatch.setattr(batch.sampler, "sample", lambda: sample)
    for _ in range(2):
        batch.draw(torch.tensor([0]))
        np.testing.assert_allclose(batch.targets[0].numpy(), clean + sample["target_noise"],
                                   atol=2e-7)
        np.testing.assert_array_equal(batch.goals[end], clean)


def test_random_batch_cache_distinguishes_both_orientations(monkeypatch):
    from train_mimic.tasks.tracking.mdp.g6_controller import G6ClimbEnv
    from train_mimic.tasks.tracking.mdp.g6_sample import load_training_sampler

    batch = Batch(2, "cpu", 19, random_fraction=1)
    samples = [load_training_sampler(seed=19, random_fraction=1, mirror_probability=p).sample()
               for p in (0, 1)]
    monkeypatch.setattr(batch.sampler, "sample", iter(samples).__next__)
    batch.draw(torch.arange(2))
    env = G6ClimbEnv()
    for i, sample in enumerate(samples):
        obs = env.reset(sample=sample)
        for values, expected in ((batch.pos, env.data.qpos), (batch.vel, env.data.qvel),
                                 (batch.ctrl, env.data.ctrl), (batch.targets, obs["targets"]),
                                 (batch.weights, obs["weights"]), (batch.static_rungs, sample["support"]),
                                 (batch.static_grip, sample["grip"])):
            np.testing.assert_allclose(values[i].numpy(), expected, atol=2e-6)
