"""Offline movement tester and replay regression checks."""
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest

from train_mimic.scripts import g6_discover as worker
from train_mimic.scripts.train_ladder import parse_args
from train_mimic.tasks.tracking.mdp.g6_bank import PoseBank, merge, reflect
from train_mimic.tasks.tracking.mdp.g6_sample import load_training_sampler


def candidate(source):
    return dict(source=source, active=[0, 3], difficulty=2.,
                target=np.arange(15).reshape(5, 3).tolist())


def test_bank_mirrors_and_preserves_backbone():
    s = load_training_sampler(seed=10, mirror_probability=1.)
    s.bank = PoseBank(s, .3, 10)
    assert s.bank.draw() is None
    row = candidate(s.static_poses[0]["source"])
    s.bank.install(merge([], [row, row]))
    assert len(s.bank.rows) == 1
    for _ in range(3000):
        sample = s.sample()
        if sample.get("family") == "bank":
            assert sample["mirrored"] and sample["swing"] == 1
            np.testing.assert_array_equal(sample["moving"], [False, True, True, False])
            np.testing.assert_array_equal(reflect(sample["targets"]), row["target"])
    assert .27 < s.bank.draws/3000 < .33
    assert s.bank.rows[0]["draws"] == s.bank.draws
    assert s.families["bank"] == s.bank.draws


def test_agent_payload_and_validation(monkeypatch):
    catalog = [dict(movable=[1, 2, 3, 4])]
    test = dict(pose=0, point="right_hand", cm=[0, 0, 20])
    monkeypatch.setattr(worker, "api_key", lambda: "dummy-secret")

    def send(request, timeout):
        assert timeout == 300 and b"dummy-secret" not in request.data
        assert request.get_header("Authorization") == "Bearer dummy-secret"
        body = json.loads(request.data)
        assert body["model"] == "deepseek-v4-pro"
        assert body["thinking"] == {"type": "enabled"}
        assert body["reasoning_effort"] == "max"
        assert body["max_tokens"] == 32768
        payload = json.loads(body["messages"][1]["content"])
        assert payload["poses"][0]["slots"] == 1
        assert "left_hand" not in payload["poses"][0]["choices"]
        message = dict(content=json.dumps(dict(tests=[test])))
        return io.BytesIO(json.dumps(dict(choices=[dict(message=message)], usage={"total_tokens": 815})).encode())

    monkeypatch.setattr(worker, "urlopen", send)
    usage = []
    assert worker.propose(catalog, [], 1, usage) == [test]
    assert usage == [{"model": "deepseek-v4-pro", "reasoning_effort": "max", "usage": {"total_tokens": 815}}]
    assert worker.parse_test(test, catalog)[1][1, 2] == .2
    for bad in (None, dict(test, pose=-1), dict(test, pose=True),
                dict(test, point="left_hand"), dict(test, cm=[0, 0, np.nan]),
                dict(test, point="head", cm=[15, 15, 0]), dict(test, cm=["x"]),
                dict(test, point="hold"), dict(test, cm=[40, 40, 0])):
        assert worker.parse_test(bad, catalog) is None


def test_offline_fallback_and_recursive_seed(monkeypatch):
    pose = dict(source="a", latched=[True, True], validation_s=5)
    env = SimpleNamespace(static_poses=[pose], reset=lambda pose: {"points": np.zeros((5, 3))})
    monkeypatch.setattr(worker, "G6ClimbEnv", lambda **kwargs: env)
    monkeypatch.setattr(worker, "load_checkpoint", lambda path: None)
    monkeypatch.setattr(worker, "propose", lambda *args: (_ for _ in ()).throw(TimeoutError()))
    y = np.zeros((5, 3))
    y[2, 2] = .2
    targets = []
    def trial(env, policy, pose, target):
        targets.append(target)
        return {"fell": True}, None
    monkeypatch.setattr(worker, "trial", trial)
    previous = dict(rows=[dict(source="a", target=y.tolist())], results=[])
    output = worker.discover(None, previous, 3, 42, True)
    assert len(output["results"]) == 3 and not output["candidates"]
    assert np.linalg.norm(targets[0]-y) <= .16
    assert not np.any(np.asarray(targets)[:, :2])


def test_jitter_drift_and_settling():
    target = np.zeros((5, 3))
    target[0, 2] = .2
    history = np.tile(target, (150, 1, 1))
    history[:50] = 0.
    history[50:, 1, 0] = .02
    history[100::2, 0, 2] += .02
    scores = worker.score(np.zeros_like(target), target, history)
    assert scores["jitter_cm"] == scores["error_cm"] == 1.
    assert scores["settle_s"] == 1 and scores["drift_cm"] == 2


def test_opt_in_and_validation():
    args = parse_args([])
    assert not (args.g6_3 or args.g6_4 or args.g6_5)
    assert (args.bank_fraction, args.probe_count, args.probe_interval) == (.3, 30, 500)
    for args in (["--bank_fraction", "1.1"], ["--probe_count", "0"], ["--probe_interval", "-1"]):
        with pytest.raises(SystemExit):
            parse_args(args)


def test_async_merge_checkpoint_and_replay(tmp_path, monkeypatch):
    from train_mimic.scripts.g6_exploration import Exploration
    from train_mimic.tasks.tracking.rl.g6_ppo import Trainer
    import torch

    launches = []
    monkeypatch.setattr(Exploration, "launch", lambda self, trainer, step: launches.append(step))
    trainer = Trainer(2, "cpu", 42, horizon=4)
    args = parse_args(["--g6_3", "--g6_4", "--bank_fraction", "1"])
    exploration = Exploration(args, tmp_path, trainer, 42)
    assert launches == [0]
    samples = trainer.env.samples
    source = trainer.env.sampler.static_poses[0]["source"]
    row = candidate(source)
    goal = samples.static[source, False][2].copy()
    goal[3, 2] += .04
    row.update(target=goal.tolist(), active=[3])
    monkeypatch.setattr(exploration, "poll", lambda: dict(
        results=[dict(accepted=True, origin="agent")], candidates=[row]))
    assert trainer.train_step()["bank/accepted"] == 1
    assert (tmp_path / "exploration/bank.json").is_file()
    samples.draw(torch.arange(2))
    assert samples.moving.sum().item() == 2
    assert exploration.bank.draws == 2
    resumed = Trainer(2, "cpu", 42, resume=trainer.save(tmp_path), horizon=4)
    replay = Exploration(parse_args(["--g6_4"]), tmp_path, resumed, 42)
    assert replay.bank.rows == exploration.bank.rows
    assert replay.results == exploration.results
    assert launches == [0]


def test_drift_gets_one_matched_hold(monkeypatch):
    pose = dict(source="a", latched=[True, True], validation_s=5)
    env = SimpleNamespace(static_poses=[pose], reset=lambda pose: {"points": np.zeros((5, 3))})
    monkeypatch.setattr(worker, "G6ClimbEnv", lambda **kwargs: env)
    monkeypatch.setattr(worker, "load_checkpoint", lambda path: None)
    def trial(env, policy, pose, target):
        if target.any():
            return {"rejected": "drift"}, None
        return {"jitter_cm": 1.}, dict(source="a", target=target.tolist(), active=[], difficulty=1.)
    monkeypatch.setattr(worker, "trial", trial)
    output = worker.discover(None, dict(rows=[], results=[]), 3, 42, False)
    assert len(output["results"]) == 4
    assert output["results"][-1]["origin"] == "control"
    assert len(output["candidates"]) == 1 and not output["candidates"][0]["active"]

def test_live_direction_labels_and_support():
    catalog = [dict(movable=[1, 2, 3, 4]), dict(movable=list(range(5)))]
    cmd = dict(pose=0, point="left_foot", cm=[-4, -6, 12])
    assert worker.parse_test(cmd, catalog)[2] == "left_foot 4 back 6 right 12 up"
    assert worker.parse_test(dict(cmd, pose=1), catalog) is None
    assert worker.parse_test(dict(cmd, cm=[0, 0, 0]), catalog)[2] == "hold"
    assert worker.parse_test(dict(cmd, point="right_foot", cm=[0, 6, 0]), catalog)[2] == "right_foot 6 left"


def test_adaptive_agent_stops_on_distinct_hard_results(monkeypatch):
    pose = dict(source="a", latched=[True, True], validation_s=5)
    env = SimpleNamespace(static_poses=[pose], reset=lambda pose: {"points": np.zeros((5, 3))})
    monkeypatch.setattr(worker, "G6ClimbEnv", lambda **kwargs: env)
    monkeypatch.setattr(worker, "load_checkpoint", lambda path: None)
    batches = iter([[2, 8], [9, 12], [20, 28]])
    feedback = []

    def propose(catalog, previous, count, usage_log):
        feedback.append(len(previous))
        return [dict(pose=0, point="left_foot", cm=[0, 0, z]) for z in next(batches)]

    def trial(env, policy, pose, target):
        height = round(target[2, 2]*100)
        if height == 12:
            return dict(invalid=True), None
        return dict(error_cm=height), candidate("a")

    monkeypatch.setattr(worker, "propose", propose)
    monkeypatch.setattr(worker, "trial", trial)
    output = worker.discover(None, dict(rows=[], results=[]), 2, 42, True)
    assert feedback == [0, 2, 3]
    assert output["stop"] == "target_reached" and output["hard_count"] == 2
    assert len(output["candidates"]) == 2
    assert [r["offsets"]["2"][2] for r in output["results"]] == [2, 8, 12, 20]


def test_round_limit_and_local_results_dont_count(monkeypatch):
    pose = dict(source="a", latched=[True, True], validation_s=5)
    env = SimpleNamespace(static_poses=[pose], reset=lambda pose: {"points": np.zeros((5, 3))})
    monkeypatch.setattr(worker, "G6ClimbEnv", lambda **kwargs: env)
    monkeypatch.setattr(worker, "load_checkpoint", lambda path: None)
    monkeypatch.setattr(worker, "propose", lambda *args: [dict(pose=0, point="hold", cm=[0]*3)])
    monkeypatch.setattr(worker, "trial", lambda *args: (dict(jitter_cm=1.5), None))
    result = worker.discover(None, dict(rows=[], results=[]), 3, 42, True, max_rounds=2)
    assert result["agent_calls"] == 2 and result["stop"] == "round_limit"
    assert result["hard_count"] == 1 and len(result["results"]) == 3


def test_startup_connection(monkeypatch, capsys):
    def send(request, timeout):
        body = json.loads(request.data)
        assert timeout == 15 and body["max_tokens"] == 32
        assert body["model"] == "deepseek-v4-pro"
        assert request.get_header("Authorization") == "Bearer dummy-secret"
        return io.BytesIO(json.dumps(dict(choices=[dict(message=dict(content='{"ok":true}'))],
                                          usage=dict(total_tokens=23))).encode())

    monkeypatch.setattr(worker, "api_key", lambda: "dummy-secret")
    monkeypatch.setattr(worker, "urlopen", send)
    status = worker.check_connection()
    assert status["ok"] and status["usage"]["total_tokens"] == 23
    output = capsys.readouterr().out
    assert "DeepSeek OK" in output and "dummy-secret" not in output


@pytest.mark.parametrize("error,expected", [
    (worker.HTTPError("url", 401, "dummy-secret", {}, None), "invalid API key"),
    (worker.HTTPError("url", 402, "dummy-secret", {}, None), "insufficient balance"),
    (TimeoutError("dummy-secret"), "timeout"),
    (FileNotFoundError("dummy-secret"), "DEEPSEEK_API_KEY"),
    (ValueError("dummy-secret"), "invalid API response"),
])
def test_startup_failure_is_safe(monkeypatch, capsys, error, expected):
    def fail(body, timeout):
        raise error
    monkeypatch.setattr(worker, "chat", fail)
    status = worker.check_connection()
    assert not status["ok"] and expected in status["reason"]
    output = capsys.readouterr().out
    assert "DeepSeek FAILED" in output
    assert "dummy-secret" not in output + json.dumps(status)


def test_priority_by_orientation_and_live_remap():
    import torch

    sampler = load_training_sampler(seed=10)
    bank = PoseBank(sampler, 1., 10, adaptive=True)
    a, b = [candidate(p["source"]) for p in sampler.static_poses[:2]]
    bank.install(merge([], [a, b], adaptive=True))
    bank.update_scores(torch.tensor([0, 0, 1, -1, 3]),
                       torch.tensor([-1., 3., 8., 100., float("nan")]))
    # First batch mean = 4. Each orientation gets one EMA update.
    assert bank.rows[0]["scores"] == pytest.approx([3.8, 4.4])
    assert bank.rows[1]["scores"] == [4., 4.]
    c = candidate(sampler.static_poses[2]["source"])
    rows = merge(bank.rows, [c, a], adaptive=True)
    assert len(rows) == 3 and rows[2]["scores"] == pytest.approx([4.05, 4.05])
    live = torch.tensor([0, 1, 2, 3, -1])
    bank.install([rows[2], rows[0]], live)
    assert live.tolist() == [2, 3, -1, -1, -1]
    bank.rows[0]["scores"] = [0., 0.]
    bank.rows[1]["scores"] = [0., 1.]
    bank.refresh()
    assert np.diff([0., *bank.cdf]) == pytest.approx([.0125]*3 + [.9625])
    draws = [bank.draw() for _ in range(500)]
    assert sum(s["bank_id"] == 3 and s["mirrored"] for s in draws) > 450


def test_requested_discovery_keeps_failed_destination(monkeypatch):
    poses = [dict(source=str(t), latched=[True, True], validation_s=t,
                  actual_rungs_1based=[8, 8, 4, 4]) for t in (.3, 5)]
    env = SimpleNamespace(static_poses=poses, reset=lambda pose: {"points": np.zeros((5, 3))})
    monkeypatch.setattr(worker, "G6ClimbEnv", lambda **kwargs: env)
    monkeypatch.setattr(worker, "load_checkpoint", lambda path: None)

    def chat(body, timeout):
        catalog = json.loads(body["messages"][1]["content"])["poses"]
        assert [p["validation_s"] for p in catalog] == [5, .3]
        assert all("slots" not in p for p in catalog)
        tests = [dict(pose=1, point="left_foot", cm=[-3, 0, 20])]
        return dict(choices=[dict(message=dict(content=json.dumps(dict(tests=tests))))])

    monkeypatch.setattr(worker, "chat", chat)
    monkeypatch.setattr(worker, "trial", lambda *args: (dict(rejected="no_progress"), None))
    result = worker.discover(None, dict(rows=[], results=[]), 1, 42, True, requested=True)
    assert result["agent_calls"] == 1
    row, = result["candidates"]
    assert row["source"] == "0.3" and row["active"] == [2]
    assert row["target"][2] == [-.03, 0., .2]
    assert result["results"][0]["trial_issue"] == "no_progress"


def test_priority_ppo_and_resume(tmp_path):
    import torch
    from train_mimic.scripts.g6_exploration import Exploration
    from train_mimic.tasks.tracking.rl.g6_ppo import Trainer

    trainer = Trainer(2, "cpu", 42, horizon=4)
    samples = trainer.env.samples
    source = samples.sampler.static_poses[0]["source"]
    row = dict(source=source, target=samples.static[source, False][2].tolist(),
               active=[], difficulty=1., draws=0, scores=[1., 1.])
    trainer.exploration_state = dict(rows=[row], results=[])
    args = parse_args(["--g6_6", "--bank_fraction", "1"])
    exploration = Exploration(args, None, trainer, 42)
    trainer.env.unwrapped.reset()
    samples.bank_ids.copy_(torch.tensor([0, 1]))
    trainer.env.unwrapped.episode_length_buf[:] = trainer.env.unwrapped.max_episode_length - 1
    ids = []
    original = trainer.on_returns

    def inspect(storage):
        ids.extend(torch.stack(trainer.env.bank_history).tolist())
        original(storage)

    trainer.on_returns = inspect
    trainer.train_step()
    assert ids[0] == [0, 1] and ids[1] == samples.bank_ids.tolist()
    storage = trainer.alg.storage
    raw = (storage.returns-storage.values).abs().squeeze(-1)
    expected = [.9 + .1*raw[torch.tensor(ids) == i].mean().item() for i in (0, 1)]
    assert exploration.bank.rows[0]["scores"] == pytest.approx(expected)
    resumed = Trainer(2, "cpu", 42, resume=trainer.save(tmp_path), horizon=4)
    restored = Exploration(args, None, resumed, 42)
    assert restored.bank.rows == exploration.bank.rows
