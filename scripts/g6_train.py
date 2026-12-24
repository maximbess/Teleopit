#!/usr/bin/env python3
"""CPU smoke trainer for the physical G6 controller.

This Mac has no CUDA, so the script runs a short PPO loop on the real G6
training sample mix and can open that mix in Viser. Full PPO belongs on a
GPU host with the same sampler.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from train_mimic.tasks.tracking.mdp.g6_controller import BODY_DIM, G6ClimbEnv
from train_mimic.tasks.tracking.mdp.g6_sample import load_training_sampler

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

    def dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        mean = self.actor(obs)
        std = self.log_std.exp().expand_as(mean)
        return torch.distributions.Normal(mean, std)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)


def decode_action(env: G6ClimbEnv, raw: np.ndarray) -> np.ndarray:
    action = env.hold_action()
    # Ignore the two unconstrained grip logits in legacy smoke checkpoints.
    raw = np.asarray(raw, dtype=np.float64)
    if raw.shape not in ((BODY_DIM,), (BODY_DIM + 2,)):
        raise ValueError("Expected a single body action")
    action[:29] = env.hold_body + 0.12 * np.tanh(raw[:29])
    return action


def ppo_update(
    model: TinyActorCritic,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    *,
    clip: float = 0.2,
    epochs: int = 3,
) -> dict[str, float]:
    obs = batch["obs"]
    actions = batch["actions"]
    old_logp = batch["logp"]
    returns = batch["returns"]
    advantages = batch["advantages"]
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-6)
    last = {"policy_loss": 0.0, "value_loss": 0.0}
    for _ in range(epochs):
        dist = model.dist(obs)
        logp = dist.log_prob(actions).sum(dim=-1)
        ratio = torch.exp(logp - old_logp)
        unclipped = ratio * advantages
        clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * advantages
        policy_loss = -torch.min(unclipped, clipped).mean()
        value_loss = 0.5 * (model.value(obs) - returns).pow(2).mean()
        entropy = dist.entropy().sum(dim=-1).mean()
        loss = policy_loss + value_loss - 0.001 * entropy
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        last = {
            "policy_loss": float(policy_loss.detach()),
            "value_loss": float(value_loss.detach()),
        }
    return last


def collect_rollout(
    env: G6ClimbEnv,
    sampler,
    model: TinyActorCritic,
    *,
    horizon: int,
    viewer=None,
) -> tuple[dict[str, torch.Tensor], dict]:
    obs = env.reset(sample=sampler.sample()) if env.last_sample is None else env.observe()
    if viewer is not None:
        viewer.show_current("collecting rollout")
    obs_buf = []
    act_buf = []
    logp_buf = []
    rew_buf = []
    episode_rewards = []
    val_buf = []
    done_buf = []
    resets = 0
    for _ in range(horizon):
        if viewer is not None:
            viewer.apply_pending()
            obs = env.observe()
        obs_t = torch.as_tensor(flat_obs(obs), dtype=torch.float32)
        with torch.no_grad():
            dist = model.dist(obs_t)
            raw = dist.sample()
            logp = dist.log_prob(raw).sum()
            value = model.value(obs_t)
        action = decode_action(env, raw.numpy())
        next_obs, reward, done, info = env.step(action)
        episode_rewards.append(float(reward))
        if done and info["timeout"] and not info["ground_contact"]:
            # Bootstrap the terminal observation before reset, cutting GAE at done.
            with torch.no_grad():
                reward += 0.99 * float(model.value(torch.as_tensor(flat_obs(next_obs))))
        obs_buf.append(obs_t)
        act_buf.append(raw)
        logp_buf.append(logp)
        rew_buf.append(float(reward))
        val_buf.append(float(value))
        done_buf.append(bool(done))
        if viewer is not None:
            viewer.show_current("collecting rollout")
        if done:
            resets += 1
            next_obs = env.reset(sample=sampler.sample())
            if viewer is not None:
                viewer.show_current("training reset")
        obs = next_obs
    with torch.no_grad():
        last_value = float(model.value(torch.as_tensor(flat_obs(obs), dtype=torch.float32)))
    rewards = np.asarray(rew_buf, dtype=np.float32)
    values = np.asarray(val_buf + [last_value], dtype=np.float32)
    dones = np.asarray(done_buf, dtype=np.float32)
    advantages = np.zeros(horizon, dtype=np.float32)
    gae = 0.0
    for index in reversed(range(horizon)):
        mask = 1.0 - dones[index]
        delta = rewards[index] + 0.99 * values[index + 1] * mask - values[index]
        gae = delta + 0.99 * 0.95 * mask * gae
        advantages[index] = gae
    returns = advantages + values[:-1]
    batch = {
        "obs": torch.stack(obs_buf),
        "actions": torch.stack(act_buf),
        "logp": torch.stack(logp_buf),
        "returns": torch.as_tensor(returns),
        "advantages": torch.as_tensor(advantages),
    }
    stats = {
        "return": float(np.sum(episode_rewards)),
        "resets": resets,
        "mean_reward": float(np.mean(episode_rewards)),
    }
    return batch, stats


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
    env = G6ClimbEnv(episode_length_s=2.0)
    sampler = load_training_sampler(seed=args.seed)
    env.sampler = sampler
    viewer = None
    if args.viser:
        from scripts.g6_view_train import TrainViewer, play_policy

        viewer = TrainViewer(env, sampler, port=args.port)
        print(f"G6 training viewer: http://localhost:{args.port}", flush=True)
        viewer.reset_sample()

    model = TinyActorCritic()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    start = time.perf_counter()
    history = []
    for iteration in range(args.iterations):
        batch, stats = collect_rollout(
            env, sampler, model, horizon=args.horizon, viewer=viewer
        )
        losses = ppo_update(model, optimizer, batch)
        row = {"iteration": iteration + 1, **stats, **losses}
        history.append(row)
        print(json.dumps(row), flush=True)

    elapsed = time.perf_counter() - start
    distribution = sampler.distribution()
    play = None
    if viewer is not None:
        def policy(obs: dict) -> np.ndarray:
            with torch.no_grad():
                raw = model.actor(torch.as_tensor(flat_obs(obs), dtype=torch.float32))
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
        "obs_dim": OBS_DIM,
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
    torch.save({"model": model.state_dict(), "obs_dim": OBS_DIM, "act_dim": BODY_DIM}, ckpt)
    print(json.dumps({k: report[k] for k in ("steps", "elapsed_s", "distribution", "play")}, indent=2))
    if viewer is not None and args.keep_open:
        viewer.run_idle()


if __name__ == "__main__":
    main()
