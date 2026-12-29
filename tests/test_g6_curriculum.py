import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.g6_eval import cases
from train_mimic.scripts.g6_experiment import Experiment
from train_mimic.scripts.train_ladder import parse_args
from train_mimic.tasks.tracking.mdp.g6_controller import G6ClimbEnv, load_static_poses, ROOT
from train_mimic.tasks.tracking.mdp.g6_curriculum import DEFAULT_MIX, read_mix
from train_mimic.tasks.tracking.mdp.g6_sample import load_training_sampler


@pytest.fixture(scope="module")
def sampler():
    s = load_training_sampler(static_poses=load_static_poses(ROOT / "train_mimic/data/g6/mjlab_resets"))
    s.enable_curriculum(read_mix(DEFAULT_MIX))
    return s


def test_family_distribution_and_difficulty(sampler):
    c = sampler.curriculum
    found = set()
    index = {p["source"]: i for i, p in enumerate(sampler.static_poses)}
    for _ in range(10000):
        s = sampler.sample()
        if s["family"] == "hold":
            assert s["pose"]["validation_s"] >= 5 and s["swing"] is None
        if s["family"] == "lift":
            if s["stream"] == "random":
                foot = s["swing"]
                assert min(s["support"]) > 0 and s["goal_support"][foot] < 0
                start = c.points[index[s["source"]], s["mirrored"]]
                assert s["targets"][foot, 2] - start[foot, 2] <= .051
                found.add(foot)
            else:
                assert s["window_end"] in {v for _, ends in c.lifts for v in ends[:2]}
                assert not s["target_noise"].any()
        if s["swing"] is not None:
            assert s["weights"][s["swing"]] == 1
    assert found == {2, 3}
    for k, p in c.mix.items():
        assert abs(sampler.families[k]/10000 - p) < .02
    c.elapsed = 1000
    late = {ends[-1] for _, ends in c.lifts}
    assert any(s.get("window_end") in late and s["family"] == "lift"
               for s in (sampler.sample() for _ in range(2000)))
    c.elapsed = 0


def test_batch_native_agree_on_both_directions_and_holds(sampler, monkeypatch):
    from train_mimic.tasks.tracking.mdp.g6_batch import Batch
    c = sampler.curriculum
    i, j, foot = c.edges[0]
    samples = [c.pose(i, False), c.pose(i, True, foot, j), c.pose(j, False, foot, i),
               c.pose(i, True, foot, height=.10), sampler.window(100, 342, True)]
    batch = Batch(len(samples), "cpu", 42)
    monkeypatch.setattr(batch.sampler, "sample", iter(samples).__next__)
    batch.reset(torch.arange(len(samples)))
    env = G6ClimbEnv()
    for k, sample in enumerate(samples):
        obs = env.reset(sample=sample)
        np.testing.assert_allclose(batch.targets[k].numpy(), obs["targets"], atol=1e-6)
        np.testing.assert_allclose(batch.pos[k].numpy(), obs["qpos"], atol=1e-6)
        if k < 4:
            assert batch.static_rungs[k].tolist() == list(env.support_rungs)
    assert not batch.moving[0].any()
    assert batch.moving[1, 2] and batch.moving[2, 3]
    assert samples[1]["goal_support"][2] < 0 and samples[2]["goal_support"][3] > 0


def test_reload_keeps_last_valid_mix(tmp_path):
    args = parse_args(["--g6_2"])
    assert args.eval_interval == 500 and parse_args([]).eval_interval == 0
    e = Experiment(args, tmp_path)
    runner = SimpleNamespace(current_learning_iteration=50, is_distributed=False)
    c = SimpleNamespace(mix=e.mix)
    for broken in ("{", "null", '{"demo": 1}', json.dumps(dict(e.mix, hold=-.1))):
        e.path.write_text(broken)
        e.reload(runner, c)
        assert c.mix == read_mix(DEFAULT_MIX)
    new = dict(e.mix, hold=.25, demo=.15)
    e.path.write_text(json.dumps(new))
    e.reload(runner, c)
    assert c.mix == new
    assert json.loads((tmp_path / "mix_history.jsonl").read_text())["step"] == 50
    with pytest.raises(SystemExit):
        parse_args(["--g6_2", "--ascent_fraction", ".3"])


def test_fixed_suite_coverage(sampler):
    suite = list(cases(sampler))
    assert len(suite) == 23
    for task, point, kw in suite:
        if "sample" in kw:
            sample = kw["sample"]
            assert not sample["target_noise"].any()
            if task == "placement":
                assert sample["support"][point] < 0 and sample["support_sequence"][-1, point] == 3
        else:
            assert min(kw["pose"]["actual_rungs_1based"]) > 0


def test_curriculum_checkpoint_continuation(tmp_path):
    from train_mimic.tasks.tracking.rl.g6_ppo import Trainer
    mix = read_mix(DEFAULT_MIX)
    t = Trainer(1, "cpu", 42, horizon=4, mix=mix)
    t.env.sampler.curriculum.elapsed = 250
    path = t.save(tmp_path)
    t.env.close()
    resumed = Trainer(1, "cpu", 42, resume=path, horizon=4, mix=mix)
    assert resumed.env.sampler.curriculum.elapsed == 250
    assert resumed.train_step()["learn_s"] > 0
    assert resumed.env.sampler.curriculum.elapsed == 251
    resumed.env.close()


def test_lift_scoring_requires_unloading_and_retaining_support(monkeypatch):
    from scripts.g6_eval import rollout
    from train_mimic.tasks.tracking.rl import g6_ppo
    from scripts import g6_train

    monkeypatch.setattr(g6_ppo, "single_action", lambda *args: torch.zeros(29))
    monkeypatch.setattr(g6_train, "flat_obs", lambda obs: np.zeros(43))
    monkeypatch.setattr(g6_train, "decode_action", lambda env, raw: raw)

    class Lift:
        model = SimpleNamespace(jnt_qposadr=np.arange(29), actuator_trnid=np.zeros((29, 2), dtype=int))

        def reset(self):
            self.steps = 0
            return {"points": np.zeros((5, 3))}

        def set_targets(self, targets, weights):
            self.targets = targets

        def observe(self):
            return dict(points=self.targets, qpos=np.zeros(29), loaded=np.array(self.loaded),
                        grasp=np.array([self.steps != self.lost, True]))

        def step(self, *args, **kwargs):
            self.steps += 1
            return self.observe(), 0., False, {"ground_contact": False}

    env = Lift()
    for foot, stance, lost, expected in [(True, True, -1, 0), (False, False, -1, 0),
                                         (False, True, 30, 0), (False, True, -1, 1)]:
        env.loaded = [True, True, foot, stance]
        env.lost = lost
        result = rollout(env, None, "lift_left", 2, {})
        assert result["height_m"] == pytest.approx(.10)
        assert result["success"] == expected
