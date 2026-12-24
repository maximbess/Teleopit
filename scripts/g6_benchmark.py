#!/usr/bin/env python3
"""Profile the physical G6 controller and compact versus full MLP throughput."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from train_mimic.tasks.tracking.mdp.g6_controller import BODY_DIM, G6ClimbEnv

ROOT = Path(__file__).resolve().parents[1]


class MLP(nn.Module):
    def __init__(self, dims: tuple[int, ...]) -> None:
        super().__init__()
        layers = []
        for inbound, outbound in zip(dims, dims[1:]):
            layers.extend([nn.Linear(inbound, outbound), nn.ELU()])
        self.net = nn.Sequential(*layers[:-1])

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


def _time_module(module: nn.Module, obs: torch.Tensor, steps: int) -> float:
    module.eval()
    with torch.no_grad():
        for _ in range(5):
            module(obs)
        start = time.perf_counter()
        for _ in range(steps):
            module(obs)
        elapsed = time.perf_counter() - start
    return steps / elapsed if elapsed else 0.0


def _time_learn(module: nn.Module, obs: torch.Tensor, steps: int) -> float:
    opt = torch.optim.Adam(module.parameters(), lr=3e-4)
    start = time.perf_counter()
    for _ in range(steps):
        pred = module(obs)
        loss = pred.square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    elapsed = time.perf_counter() - start
    return steps / elapsed if elapsed else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-steps", type=int, default=200)
    parser.add_argument("--net-steps", type=int, default=200)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/g6_benchmark/report.json")
    args = parser.parse_args()

    env = G6ClimbEnv(episode_length_s=30.0)
    env.reset()
    action = env.hold_action()
    start = time.perf_counter()
    for _ in range(args.env_steps):
        env.step(action)
        action = env.hold_action()
    env_elapsed = time.perf_counter() - start

    obs_dim = 128
    batch = 64
    obs = torch.randn(batch, obs_dim)
    full_actor = MLP((obs_dim, 2048, 1536, 768, 384, 256, BODY_DIM))
    full_critic = MLP((obs_dim, 3072, 1536, 768, 384, 256, 1))
    compact_actor = MLP((obs_dim, 512, 256, 128, BODY_DIM))
    compact_critic = MLP((obs_dim, 768, 512, 256, 1))
    report = {
        "device": "cpu",
        "env_steps": args.env_steps,
        "env_steps_per_s": args.env_steps / env_elapsed,
        "full_actor_infer_per_s": _time_module(full_actor, obs, args.net_steps),
        "compact_actor_infer_per_s": _time_module(compact_actor, obs, args.net_steps),
        "full_learn_per_s": _time_learn(full_actor, obs, max(args.net_steps // 4, 1)),
        "compact_learn_per_s": _time_learn(compact_actor, obs, max(args.net_steps // 4, 1)),
        "full_critic_params": sum(p.numel() for p in full_critic.parameters()),
        "compact_critic_params": sum(p.numel() for p in compact_critic.parameters()),
        "compact_actor_params": sum(p.numel() for p in compact_actor.parameters()),
        "full_actor_params": sum(p.numel() for p in full_actor.parameters()),
    }
    report["compact_infer_speedup"] = (
        report["compact_actor_infer_per_s"] / report["full_actor_infer_per_s"]
        if report["full_actor_infer_per_s"]
        else None
    )
    report["compact_learn_speedup"] = (
        report["compact_learn_per_s"] / report["full_learn_per_s"]
        if report["full_learn_per_s"]
        else None
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
