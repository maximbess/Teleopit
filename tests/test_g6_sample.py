"""G6 training sampler draws verified static resets and native windows only."""

from __future__ import annotations

import numpy as np

from train_mimic.tasks.tracking.mdp.g6_controller import G6ClimbEnv
from train_mimic.tasks.tracking.mdp.g6_sample import load_training_sampler
from train_mimic.tasks.tracking.mdp.g6_windows import load_native_windows


def test_sampler_mix_uses_static_pool_and_demo_windows() -> None:
    sampler = load_training_sampler(seed=7, random_fraction=0.60)
    static_names = {str(pose.get("name") or pose.get("source")) for pose in sampler.static_poses}
    windows = load_native_windows()
    assert len(sampler.static_poses) == 23
    assert len(windows["window_start"]) == 49
    drawn = set()
    streams = []
    for _ in range(400):
        sample = sampler.sample()
        streams.append(sample["stream"])
        if sample["stream"] == "random":
            assert sample["name"] in static_names
            drawn.add(sample["source"])
            assert sample["pose"] is not None
            assert 0 <= int(sample["swing"]) <= 3
            assert float(np.linalg.norm(sample["offset"])) <= 0.25 + 1e-9
        else:
            assert sample["name"].startswith("window_")
            assert sample["qpos"].shape == (58,)
            assert sample["end_qpos"].shape == (58,)
    from train_mimic.tasks.tracking.mdp.g6_controller import ARCHIVE_POOL, load_static_poses
    assert drawn == {p["source"] for p in load_static_poses(ARCHIVE_POOL)}
    share = streams.count("random") / len(streams)
    assert 0.50 <= share <= 0.70
    dist = sampler.distribution()
    assert dist["draws"] == 400
    assert dist["static_pool"]
    assert "rejected" not in " ".join(dist["names"])


def test_training_reset_applies_random_and_demo_samples() -> None:
    env = G6ClimbEnv(episode_length_s=1.0)
    sampler = load_training_sampler(seed=3, random_fraction=1.0)
    random_sample = sampler.sample()
    obs = env.reset(sample=random_sample)
    assert env.last_sample["stream"] == "random"
    assert obs["targets"].shape == (5, 3)
    swing = int(random_sample["swing"])
    moved = float(np.linalg.norm(obs["targets"][swing] - obs["points"][swing]))
    assert moved <= 0.25 + 1e-6

    demo = load_training_sampler(seed=4, random_fraction=0.0).sample()
    obs = env.reset(sample=demo)
    assert env.last_sample["stream"] == "demo"
    assert np.allclose(env.data.qpos, demo["qpos"])
    assert obs["points"].shape == (5, 3)


def test_grasped_hands_do_not_receive_free_reach_offsets():
    sampler = load_training_sampler(seed=19, random_fraction=1.0)
    for _ in range(500):
        sample = sampler.sample()
        i = sample["swing"]
        assert i >= 2 or not sample["latched"][i]


def test_native_schedule_handles_free_and_new_rungs():
    from train_mimic.tasks.tracking.mdp.g6_sample import demo_schedule

    windows = load_native_windows()
    intent, modes, progress, rungs = demo_schedule(windows)
    assert (rungs > 0).all()
    for hand, side in enumerate(("left", "right")):
        for phase, rung, request in (("release", 7, -1), ("approach", 8, -1), ("close", 8, 1)):
            idx = np.where(windows["phase"] == f"{side}_hand_{phase}")[0]
            assert idx.size
            assert (rungs[idx, hand] == rung).all()
            assert (intent[idx, hand] == request).all()
            assert progress[idx[0], hand] == 0


def test_refit_excludes_stale_rejected_pose(tmp_path, monkeypatch):
    import json
    from train_mimic.tasks.tracking.pose_bank import g6_fit
    from train_mimic.tasks.tracking.mdp.g6_controller import load_static_poses

    snapshot = load_static_poses()[0]
    source = snapshot["source"]
    monkeypatch.setattr(g6_fit, "OUT", tmp_path)
    monkeypatch.setattr(g6_fit, "load_inventory", lambda: [{"source": source}])
    folder = tmp_path / g6_fit.Path(source).stem
    folder.mkdir()
    result = dict(source=source, intent="test", accepted=True, classification="static",
                  snapshot=snapshot, hold=dict(ok=True, measured_supports_1based=snapshot["actual_rungs_1based"]))
    for accepted in (True, False):
        result.update(accepted=accepted, classification="static" if accepted else "rejected")
        (folder / "result.json").write_text(json.dumps(result))
        g6_fit.write_inventory_outcomes()
        assert len(load_static_poses(tmp_path / "static_resets")) == int(accepted)


def test_policy_preserves_planner_channels_and_rollout_state():
    from scripts.g6_train import decode_action
    from train_mimic.tasks.tracking.mdp.g6_batch import NativeBatch
    import torch

    adapter = NativeBatch(1, "cpu", 1, random_fraction=1.)
    env = adapter.envs[0]
    assert np.array_equal(decode_action(env, np.ones(31))[29:], [0, 0])
    for _ in range(6):
        adapter.step(torch.zeros(1, 29))
    assert env.steps == 6
    assert adapter.sampler.distribution()["draws"] == 1


def test_variable_horizons_and_transition_sampling():
    from train_mimic.tasks.tracking.mdp.g6_sample import HAND_PHASES, HORIZONS, HORIZON_PROBS

    sampler = load_training_sampler(seed=21, random_fraction=0)
    counts = np.zeros(len(HORIZONS))
    starts, phases = set(), set()
    for _ in range(10000):
        sample = sampler.sample()
        i, j = sample["window_start"], sample["window_end"]
        starts.add(i)
        assert 0 <= i < j < len(sampler.intent)
        assert len(sample["rung_sequence"]) == j - i + 1
        assert np.isclose(sample["end_s"] - sample["start_s"], sample["horizon_s"])
        counts[next(k for k, (lo, hi) in enumerate(HORIZONS) if lo <= j-i <= hi)] += 1
        if sample["event_frame"] is not None:
            assert i < sample["event_frame"] < j
            phases.add(sample["event_phase"])
    assert phases == HAND_PHASES
    assert len(starts) > 2500
    assert 2300 < sampler.event_draws < 2700
    assert 4800 < sampler.mirrored_draws < 5200
    np.testing.assert_allclose(counts / 10000, HORIZON_PROBS, atol=0.02)


def test_demo_holds_target_until_five_seconds(monkeypatch):
    from train_mimic.tasks.tracking.mdp import g6_sample
    monkeypatch.setattr(g6_sample, "HORIZON_PROBS", (0, 0, 0, 0, 1))
    sampler = load_training_sampler(seed=5, random_fraction=0, grip_event_fraction=0)
    sample = next(s for s in (sampler.sample() for _ in range(2000))
                  if s["horizon_s"] > 2 and s["start_s"] > 56.7)
    env = G6ClimbEnv()
    target = env.reset(sample=sample)["targets"].copy()
    steps = sample["window_end"] - sample["window_start"]
    for step in range(1, 251):
        obs, _, done, info = env.step(env.hold_action())
        assert not info["ground_contact"]
        assert done == info["timeout"] == (step == 250)
        if step == steps:
            request = obs["grip_request"].copy()
        if step > steps:
            np.testing.assert_array_equal(obs["targets"], target)
            np.testing.assert_array_equal(obs["grip_request"], request)
            np.testing.assert_array_equal(env.support_rungs, sample["rung_sequence"][-1])
    assert env.time_s == 5.0


def test_mirroring_is_an_involution_and_swaps_event_commands():
    from train_mimic.tasks.tracking.mdp.g6_sample import mirror_recording

    original = load_training_sampler(seed=42, random_fraction=0, grip_event_fraction=1,
                                     mirror_probability=0)
    reflected = load_training_sampler(seed=42, random_fraction=0, grip_event_fraction=1,
                                      mirror_probability=1)
    restored = mirror_recording(reflected.reflected)
    for key in original.windows:
        np.testing.assert_array_equal(restored[key], original.windows[key])
    env = G6ClimbEnv()
    for _ in range(8):
        a, b = original.sample(), reflected.sample()
        assert b["mirrored"] and not a["mirrored"]
        assert (a["window_start"], a["window_end"]) == (b["window_start"], b["window_end"])
        assert a["event_phase"].split("_")[0] != b["event_phase"].split("_")[0]
        for key in ("support_sequence", "rung_sequence"):
            np.testing.assert_array_equal(a[key][:, [1, 0, 3, 2]], b[key])
        np.testing.assert_array_equal(a["mode_sequence"][:, ::-1], b["mode_sequence"])
        assert a["grip"][::-1] == b["grip"]
        x = env.reset(sample=a)
        env.step(env.hold_action())
        ctrl = env.data.ctrl.copy()
        y = env.reset(sample=b)
        for key in ("points", "targets"):
            expected = x[key][[1, 0, 3, 2, 4]] * [1, -1, 1]
            np.testing.assert_allclose(y[key], expected, atol=1.1e-5)
        env.step(env.hold_action())
        np.testing.assert_allclose(env.data.ctrl[29:35], ctrl[35:41])
        np.testing.assert_allclose(env.data.ctrl[35:41], ctrl[29:35])


def test_demo_stops_mid_profile_without_advancing_fingers():
    sampler = load_training_sampler(seed=9, random_fraction=0, grip_event_fraction=1)
    sample = next(s for s in (sampler.sample() for _ in range(500))
                  if s["event_phase"].endswith("_close") and s["window_end"] - s["event_frame"] < 5)
    hand = sample["event_phase"].split("_")[0]
    index = int(hand == "right")
    env = G6ClimbEnv()
    env.reset(sample=sample)
    end = sample["window_end"] - sample["window_start"]
    env.steps = end - 1
    for _ in range(4):
        env.step(env.hold_action())
        assert env.grip.mode[hand] == "close"
        assert env.grip.progress[hand] == sample["progress_sequence"][-1, index]


def test_demo_noise_is_seeded_per_axis_and_only_changes_targets():
    noisy = load_training_sampler(seed=9, random_fraction=0)
    clean = load_training_sampler(seed=9, random_fraction=0, demo_target_std_m=0)
    env = G6ClimbEnv()
    for _ in range(5):
        a, b = noisy.sample(), clean.sample()
        for key in ("window_start", "window_end", "mirrored", "qpos", "end_qpos",
                    "mode_sequence", "support_sequence"):
            np.testing.assert_array_equal(a[key], b[key])
        expected = env.reset(sample=b)["targets"]
        actual = env.reset(sample=a)["targets"]
        np.testing.assert_allclose(actual - expected, a["target_noise"], atol=1e-12)
        assert not np.any(b["target_noise"])
    draws = np.stack([noisy.sample()["target_noise"] for _ in range(3000)])
    assert draws.shape == (3000, 5, 3)
    np.testing.assert_allclose(draws.mean(axis=0), 0, atol=.0004)
    np.testing.assert_allclose(draws.std(axis=0), .005, atol=.0003)


def test_random_mirroring_reflects_every_reset_and_command():
    from train_mimic.tasks.tracking.mdp.g6_sample import mirror_poses

    original = load_training_sampler(seed=17, random_fraction=1, mirror_probability=0)
    reflected = load_training_sampler(seed=17, random_fraction=1, mirror_probability=1)
    assert mirror_poses(reflected.reflected_poses) == original.static_poses
    env = G6ClimbEnv()
    seen = set()
    for _ in range(500):
        a, b = original.sample(), reflected.sample()
        assert a["source"] == b["source"]
        assert b["mirrored"] and not a["mirrored"]
        assert b["swing"] == (a["swing"] ^ 1)
        assert b["grip"] == a["grip"][::-1]
        assert b["latched"] == a["latched"][::-1]
        assert b["support"] == tuple(a["support"][i] for i in (1, 0, 3, 2))
        np.testing.assert_array_equal(b["weights"], a["weights"][[1, 0, 3, 2, 4]])
        np.testing.assert_array_equal(b["offset"], a["offset"] * [1, -1, 1])
        if a["source"] in seen:
            continue
        seen.add(a["source"])
        x = env.reset(sample=a)
        y = env.reset(sample=b)
        for key in ("points", "targets"):
            expected = x[key][[1, 0, 3, 2, 4]] * [1, -1, 1]
            np.testing.assert_allclose(y[key], expected, atol=1.1e-5)
        np.testing.assert_allclose(env.data.ctrl, b["ctrl"])
        np.testing.assert_allclose(env.data.qvel, b["pose"]["qvel"])
    assert len(seen) == 23


def test_default_mirroring_covers_both_streams():
    sampler = load_training_sampler(seed=17)
    for _ in range(10000):
        sampler.sample()
    stats = sampler.distribution()
    for stream in ("demo", "random"):
        assert .47 < stats[f"mirrored_{stream}_draws"] / stats["streams"][stream] < .53
