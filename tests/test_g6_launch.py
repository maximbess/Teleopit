"""G6 CLI, training, playback and clean-checkout regression tests."""
import pytest
import torch

from train_mimic.scripts import train_ladder
from train_mimic.tasks.tracking.mdp import g6_controller, g6_windows
from train_mimic.tasks.tracking.rl.g6_ppo import Trainer, load_checkpoint


def test_old_training_command_and_clean_checkout(tmp_path, monkeypatch):
    args = train_ladder.parse_args(["--gpu_ids", "0", "1", "--num_envs", "4096",
                                    "--max_iterations", "50000"])
    assert args.experiment_name == "g6_ladder_rl"
    assert args.ascent_fraction == .4
    monkeypatch.setattr(g6_controller, "STATIC_POOL", tmp_path)
    monkeypatch.setattr(g6_windows, "DEFAULT_WINDOWS", tmp_path / "missing.npz")
    monkeypatch.setattr("train_mimic.tasks.tracking.mdp.g6_sample.DEFAULT_WINDOWS",
                        g6_windows.DEFAULT_WINDOWS)
    monkeypatch.setattr("train_mimic.tasks.tracking.rl.g6_ppo.STEPS", 4)
    trainer = Trainer(2, "cpu", 42)
    assert len(trainer.env.sampler.static_poses) == 23
    assert trainer.env.sampler.mirror_probability == .5
    assert trainer.train_step()["collect_s"] > 0
    first = trainer.save(tmp_path)
    assert first.is_file()
    trainer.train_step()
    path = trainer.save(tmp_path)
    assert path.name == "model_2.pt"
    assert list(tmp_path.glob("model_*.pt")) == [path]
    policy = load_checkpoint(path)
    from rsl_rl.algorithms import PPO
    assert isinstance(trainer.alg, PPO)
    assert trainer.alg.schedule == "adaptive"
    assert trainer.alg.desired_kl == .01 and trainer.alg.use_clipped_value_loss
    assert trainer.alg.num_learning_epochs == 5
    obs = trainer.env.get_observations()
    expected = trainer.get_inference_policy()(obs)
    torch.testing.assert_close(policy.actor(obs), expected)
    torch.testing.assert_close(policy.actor(obs[0]), expected[0])
    assert trainer.alg.actor.obs_normalization and trainer.alg.critic.obs_normalization
    resumed = Trainer(1, "cpu", 42, resume=path)
    assert resumed.current_learning_iteration == 2
    assert resumed.alg.optimizer.state
    assert resumed.alg.learning_rate == trainer.alg.learning_rate
    assert resumed.train_step()["learn_s"] > 0
    assert resumed.current_learning_iteration == 3


def test_welded_checkpoint_is_rejected(tmp_path):
    path = tmp_path / "model_100.pt"
    torch.save({"actor_state_dict": {}}, path)
    with pytest.raises(ValueError, match="Welded"):
        load_checkpoint(path)
    with pytest.raises(ValueError, match="G6 PPO"):
        Trainer(1, "cpu", 42, resume=path)


def test_managed_faults_timeouts_and_partial_resets(monkeypatch):
    from train_mimic.tasks.tracking.rl.g6_ppo import G6VecEnv
    env = G6VecEnv(4, "cpu", 42, .6)
    base = env.unwrapped
    assert base.cfg.decimation == 4 and base.physics_dt == .005
    assert env.max_episode_length == 250 and env.num_actions == 29
    assert base.sim.wp_data.njmax == 1200
    assert base.sim.wp_data.naconmax == 800
    assert list(base.sim.mj_model.actuator_forcerange[15:22, 1]) == [17.5]*5 + [3.5]*2
    # Inject faults just before termination, after physics has stepped.
    term = base.termination_manager
    compute = term.compute
    def inject():
        base.sim.data.qpos[2, 0] = 125.
        base.sim.data.qvel[2, 0] = float("nan")
        base.sim.data.sensordata[2, 0] = 1e4
        return compute()
    monkeypatch.setattr(term, "compute", inject)
    monkeypatch.setattr(term.get_term_cfg("touched_ground"), "func",
                        lambda *args, **kwargs: torch.tensor([False, True, False, False]))
    env.episode_length_buf[:2] = 249
    obs, rewards, dones, extras = env.step(torch.zeros(4, 29))
    assert extras["time_outs"].tolist() == [True, False, False, False]
    assert rewards[2] == 0 and env.stats[3] == 1
    # One bad world, three failed checks, retained through the automatic reset.
    assert env.stats[-4:].tolist() == [1, 1, 1, 0]
    detail = env.fault_summary()
    assert "world=2 step=1" in detail and "pose=" in detail
    assert "qpos[0]=125" in detail and "qvel[0]=nan" in detail
    assert not env.fault_summary()
    assert dones.tolist() == [1, 1, 1, 0]
    assert env.episode_length_buf.tolist() == [0, 0, 0, 1]
    assert all(v.isfinite().all() for v in obs.values())
    assert not obs["actor"][:3, 99:128].any()
    assert env.sampler.distribution()["draws"] == 7
    env.close()


def test_nonfinite_gradient_stops_before_optimizer_step():
    trainer = Trainer(1, "cpu", 42)
    param = next(trainer.alg.actor.parameters())
    param.grad = torch.full_like(param, float("nan"))
    with pytest.raises(FloatingPointError, match="Non-finite RSL-RL gradient"):
        trainer.alg.optimizer.step()
    assert not trainer.alg.optimizer.state


def test_temporal_inputs_noise_and_world_resets():
    from train_mimic.tasks.tracking.mdp.g6_policy import PolicyInputs
    from train_mimic.tasks.tracking.mdp.g6_batch import NativeBatch
    from scripts.g6_train import decode_action

    batch = NativeBatch(2, "cpu", 42, .6, randomize=True)
    inputs = PolicyInputs(batch.model, "cpu", noise=True)
    a, b = batch.envs
    assert a.model is not b.model
    assert (a.model.body("torso_link").ipos != b.model.body("torso_link").ipos).any()
    collision = [i for i in range(a.model.ngeom) if a.model.geom(i).name.endswith("_collision")]
    for world in (a, b):
        mu = world.model.geom_friction[collision, 0]
        assert .5 <= mu.min() == mu.max() <= 1.2
        assert (decode_action(world, torch.zeros(29))[:29] == world.offset).all()
        assert (decode_action(world, torch.ones(29)*2)[:29] == world.offset + 2*world.scale).all()
    assert a.scale[0] != a.scale[1]
    assert (a.offset == b.offset).all()
    initial = inputs.batch(batch, batch.observe())
    clean = PolicyInputs(batch.model, "cpu").batch(batch, batch.observe())
    torch.testing.assert_close(initial["critic"], clean["critic"])
    delta = (initial["actor"] - clean["actor"]).abs()
    assert delta[:, 35:99].any() and (delta[:, 35:99] <= inputs.amplitude + 1e-6).all()
    assert not delta[:, :35].any() and not delta[:, 99:].any()
    assert initial["actor_ladder"].shape == (2, 8, 6)
    assert initial["critic_privileged"].shape == (2, 6)
    actions = torch.full((2, 29), .01)
    later = inputs.batch(batch, batch.step(actions)[0])
    torch.testing.assert_close(later["actor"][:, 99:128], actions)
    torch.testing.assert_close(later["actor_history"][:, -2], initial["actor"])
    batch.reset(torch.tensor([0]))
    reset = inputs.batch(batch, batch.observe())
    for key in ("actor", "critic"):
        history = reset[key + "_history"]
        torch.testing.assert_close(history[0], reset[key][0].expand(10, -1))
        torch.testing.assert_close(history[1, -2], later[key][1])
    assert not reset["actor"][0, 99:128].any()


def test_registered_mjlab_actions_match_native_controller():
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from train_mimic.tasks.tracking.config.constants import LADDER_RL_TASK
    from train_mimic.tasks.tracking.mdp.g6_batch import NativeBatch
    from train_mimic.tasks.tracking.mdp.g6_policy import PolicyInputs

    cfg = load_env_cfg(LADDER_RL_TASK, play=True)
    cfg.seed = 42
    cfg.commands["ladder"].random_fraction = 0.
    assert tuple(load_rl_cfg(LADDER_RL_TASK).actor.hidden_dims) == (512, 256, 128)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cpu"))
    try:
        cmd = env.unwrapped.command_manager.get_term("ladder")
        native = NativeBatch(1, "cpu", 42, random_fraction=0.)
        first = PolicyInputs(native.model, "cpu").batch(native, native.observe())
        obs = env.get_observations()
        for key in ("actor_ladder", "critic_privileged"):
            torch.testing.assert_close(first[key], obs[key], atol=2e-5, rtol=1e-5)
        # Physical contact classification can differ between Warp and native.
        torch.testing.assert_close(first["actor"][:, :128], obs["actor"][:, :128],
                                   atol=2e-5, rtol=1e-5)
        action = torch.linspace(-.25, .25, 29)[None]
        env.step(action)
        native.step(action)
        torch.testing.assert_close(cmd.samples.ctrl[0],
                                   torch.tensor(native.envs[0].data.ctrl, dtype=torch.float32),
                                   rtol=1e-5, atol=1e-6)
    finally:
        env.close()
