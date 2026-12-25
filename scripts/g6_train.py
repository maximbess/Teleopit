#!/usr/bin/env python3
"""Run the physical G6 RSL-RL trainer on CPU with optional Viser playback."""

from __future__ import annotations

import argparse
import json
import time
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train_mimic.tasks.tracking.mdp.g6_controller import BODY_DIM, G6ClimbEnv

ROOT = Path(__file__).resolve().parents[1]
OBS_DIM = 43


def flat_obs(obs: dict) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(obs["points"], dtype=np.float32).ravel(),
            np.asarray(obs["targets"], dtype=np.float32).ravel(),
            np.asarray(obs["weights"], dtype=np.float32).ravel(),
            np.asarray(obs["grasp"], dtype=np.float32).ravel(),
            np.asarray(obs["loaded"], dtype=np.float32).ravel(),
            np.asarray(obs["grip_request"], dtype=np.float32).ravel(),
        ]
    )


class TinyActorCritic(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = BODY_DIM) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.5))


def decode_action(env: G6ClimbEnv, raw: np.ndarray) -> np.ndarray:
    action = env.hold_action()
    # Ignore the two unconstrained grip logits in legacy smoke checkpoints.
    raw = np.asarray(raw, dtype=np.float64)
    if raw.shape not in ((BODY_DIM,), (BODY_DIM + 2,)):
        raise ValueError("Expected a single body action")
    action[:29] = (env.reset_body + .12 * np.tanh(raw[:29]) if env.legacy_actions
                   else env.offset + env.scale * raw[:29])
    return action


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=6)
    parser.add_argument("--horizon", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--viser", action="store_true")
    parser.add_argument("--port", type=int, default=8012)
    parser.add_argument("--play-steps", type=int, default=150)
    parser.add_argument("--keep-open", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/g6_train/cpu_smoke.json")
    args = parser.parse_args()

    if args.iterations < 1 or args.horizon < 2:
        parser.error("Use positive iterations and at least two rollout steps")
    torch.manual_seed(args.seed)
    from train_mimic.tasks.tracking.rl.g6_ppo import Trainer, TemporalPolicy, single_action

    torch.set_num_threads(1)
    runner = Trainer(1, "cpu", args.seed, horizon=args.horizon)
    sampler = runner.env.sampler
    viewer = None
    if args.viser:
        from scripts.g6_view_train import TrainViewer, play_policy
        import mujoco
        from train_mimic.tasks.tracking.mdp.g6_rewards import TERMS
        env = G6ClimbEnv()
        viewer = TrainViewer(env, sampler, port=args.port)

        def preview(managed, reward, ground, terms):
            batch = managed.command_manager.get_term("ladder").samples
            if env.last_sample is not batch.first_sample:
                env.reset(sample=batch.first_sample)
            env.data.qpos[:] = batch.pos[0].numpy()
            env.data.qvel[:] = batch.vel[0].numpy()
            env.data.ctrl[:] = batch.ctrl[0].numpy()
            env.steps = int(managed.episode_length_buf[0])
            env.time_s = env.steps * managed.step_dt
            if env.last_sample["stream"] == "demo":
                env._advance_demo(min(env.steps, len(env.last_sample["rung_sequence"]) - 1))
            mujoco.mj_forward(env.model, env.data)
            info = dict(ground_contact=bool(ground[0]), reward_terms=dict(zip(TERMS, terms[0].tolist())))
            viewer._record_step(env.observe(), float(reward[0]), info)
            viewer.show_current()

        runner.env.on_step = preview
        print(f"G6 training viewer: http://localhost:{args.port}", flush=True)

    start = time.perf_counter()
    runner.learn(args.iterations)
    history = runner.history
    model = TemporalPolicy(runner.get_inference_policy())
    elapsed = time.perf_counter() - start
    distribution = sampler.distribution()
    play = None
    if viewer is not None:
        def policy(obs: dict) -> np.ndarray:
            with torch.no_grad():
                raw = single_action(model, env, torch.as_tensor(flat_obs(obs), dtype=torch.float32))
            return decode_action(env, raw.numpy())

        play = play_policy(
            env,
            sampler,
            policy,
            viewer,
            steps=args.play_steps,
            realtime=True,
        )

    steps = args.iterations * args.horizon
    report = {
        "iterations": args.iterations,
        "horizon": args.horizon,
        "steps": steps,
        "action_dim": BODY_DIM,
        "obs_dim": runner.env.get_observations()["actor"].shape[-1],
        "elapsed_s": elapsed,
        "env_steps_per_s": steps / elapsed if elapsed else None,
        "history": history,
        "distribution": distribution,
        "play": play,
        "device": "cpu",
        "note": "CPU smoke PPO on the G6 60/40 sample mix. This is not the full GPU training run.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    ckpt = args.out.with_suffix(".pt")
    runner.save(ckpt)
    print(json.dumps({k: report[k] for k in ("steps", "elapsed_s", "distribution", "play")}, indent=2))
    if viewer is not None and args.keep_open:
        viewer.run_idle()


if __name__ == "__main__":
    main()
