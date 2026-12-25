#!/usr/bin/env python3
"""Profile G6 Warp physics, observations and resets separately, without training."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import warp as wp

from train_mimic.tasks.tracking.mdp.g6_batch import Batch
from train_mimic.tasks.tracking.rl.g6_ppo import load_checkpoint, batch_action


class ProfileBatch(Batch):
    """Collect substep counters on device, including inside the CUDA graph."""

    def __init__(self, count, device, seed):
        wp.init()
        from train_mimic.tasks.tracking.config.g6 import make_g6_env_cfg
        substeps = make_g6_env_cfg().decimation
        self.counters = {
            name: wp.empty(substeps * width, dtype=wp.int32, device=device)
            for name, width in (("solver_niter", count), ("nefc", count),
                                ("nacon", 1), ("ncollision", 1))
        }
        super().__init__(count, device, seed)

    def _record_substep(self, index):
        for name, dst in self.counters.items():
            src = getattr(self.data, name)
            wp.copy(dst, src, dest_offset=index * src.size, count=src.size)

    def now(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return perf_counter()

    def _simulate(self):
        start = self.now()
        super()._simulate()
        self.physics_s = self.now() - start


@torch.no_grad()
def profile(args):
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        args.device = "cuda:0"
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
        torch.cuda.set_stream(torch.cuda.Stream(device=args.device))
    else:
        torch.set_num_threads(1)
    policy = load_checkpoint(args.checkpoint).to(args.device) if args.checkpoint else None
    batch = ProfileBatch(args.num_envs, args.device, args.seed)
    if args.eager_reset:
        batch.reset_graph = None
    obs = batch.observe()
    timers = []
    samples = {k: [] for k in batch.counters}
    invalid_count = resets = 0
    for i in range(args.warmup + args.steps):
        if policy is None:
            action = .25 * torch.randn(args.num_envs, 29, device=args.device)
        else:
            action = batch_action(policy, batch, args.device, obs)
        start = batch.now()
        obs, reward, done, _ = batch.step(action)
        invalid = batch.invalid_state() | ~torch.isfinite(reward) | ~(obs.abs() < 100).all(-1)
        ids = torch.where(done | invalid)[0]
        middle = batch.now()
        if len(ids):
            batch.reset(ids)
            obs = batch.observe()
        end = batch.now()
        if i < args.warmup:
            continue
        invalid_count += int(invalid.sum())
        resets += len(ids)
        timers.append([batch.physics_s, middle - start - batch.physics_s, end - middle])
        for name, buf in batch.counters.items():
            samples[name].append(buf.numpy().copy())

    elapsed = np.sum(timers, axis=0)
    counts = {name: np.concatenate(rows) for name, rows in samples.items()}
    limits = {"solver_niter": batch.wm.opt.iterations, "nefc": batch.data.njmax,
              "nacon": batch.data.naconmax, "ncollision": batch.data.naconmax}
    report = dict(device=args.device, worlds=args.num_envs, commands=args.steps,
                  seed=args.seed, warmup=args.warmup, checkpoint=args.checkpoint,
                  captured_reset=batch.reset_graph is not None,
                  invalid_transitions=invalid_count, resets=resets,
                  physics_s=float(elapsed[0]), control_observation_s=float(elapsed[1]),
                  reset_s=float(elapsed[2]), samples_per_s=args.num_envs*args.steps/float(elapsed.sum()))
    for name, values in counts.items():
        report[name] = dict(median=float(np.median(values)), p99=float(np.percentile(values, 99)),
                            peak=int(values.max()), limit=int(limits[name]),
                            at_or_above_limit=int((values >= limits[name]).sum()))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num_envs", type=int, default=8)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint")
    parser.add_argument("--eager-reset", action="store_true", help="Compare uncaptured reset solves")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if min(args.num_envs, args.steps) < 1 or args.warmup < 0:
        parser.error("Use positive counts and nonnegative warmup")
    result = json.dumps(profile(args), indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
