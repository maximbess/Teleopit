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
    path = trainer.save(tmp_path)
    policy = load_checkpoint(path)
    assert policy.actor(trainer.obs).shape == (2, 29)
    resumed = Trainer(1, "cpu", 42, resume=path)
    assert resumed.iteration == 1
    assert resumed.optimizer.state
    assert resumed.train_step()["learn_s"] > 0
    assert resumed.iteration == 2


def test_welded_checkpoint_is_rejected(tmp_path):
    path = tmp_path / "model_100.pt"
    torch.save({"actor_state_dict": {}}, path)
    with pytest.raises(ValueError, match="Welded"):
        load_checkpoint(path)
    with pytest.raises(ValueError, match="G6 PPO"):
        Trainer(1, "cpu", 42, resume=path)
