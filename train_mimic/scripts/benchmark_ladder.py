#!/usr/bin/env python3
"""Evaluate an RL-only G1 ladder checkpoint and optionally record an MP4.

This entry point is intentionally independent from the motion-tracking
benchmark: it does not load a motion dataset and reports five-point swing
and stance error, ground contact, capture, release cause, timeout, and
failure. Terminal metrics are snapshotted before a done environment resets.

Examples:
    python train_mimic/scripts/benchmark_ladder.py \
        --checkpoint logs/rsl_rl/g6_ladder_rl/<run>/model_60000.pt \
        --num_envs 64 --num_eval_steps 5000

    python train_mimic/scripts/benchmark_ladder.py \
        --checkpoint logs/rsl_rl/g6_ladder_rl/<run>/model_60000.pt \
        --num_envs 1 --video --video_length 1000
"""

from __future__ import annotations

import argparse
import sys
import json
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from typing import Any, Sequence

import numpy as np

from train_mimic.app import validate_checkpoint_path
from train_mimic.tasks.tracking.config.constants import LADDER_RL_TASK


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark an RL-only G1 ladder-climbing PPO checkpoint."
    )
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument(
        "--robot_xml",
        type=str,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument(
        "--num_eval_steps",
        type=int,
        default=5000,
        help="Policy steps measured after warmup (default: 5000).",
    )
    parser.add_argument(
        "--warmup_steps",
        type=int,
        default=100,
        help="Unmeasured policy steps before a fresh evaluation reset (default: 100).",
    )
    parser.add_argument(
        "--episode_length_s",
        type=float,
        default=20.0,
        help=(
            "Random reach timeout in seconds (default 20). Demonstrations end at the target frame. "
            "Timeouts count as completed unsuccessful episodes."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--video", action="store_true")
    parser.add_argument(
        "--video_length",
        type=int,
        default=None,
        help="Frames to record (default all evaluation steps).",
    )
    parser.add_argument(
        "--video_folder",
        type=str,
        default=None,
        help="MP4 output directory (default: benchmark_results/videos).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="benchmark_results",
        help="Text and JSON report directory (default: benchmark_results).",
    )
    parser.add_argument("--ladder_phase", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if vars(args).pop("ladder_phase", None):
        print("Ignoring --ladder_phase. Physical G6 uses the training sampler.")
    return args


def _validate_args(args: argparse.Namespace) -> None:
    if args.num_envs <= 0:
        raise ValueError(f"--num_envs must be positive, got {args.num_envs}")
    if args.num_eval_steps <= 0:
        raise ValueError(
            f"--num_eval_steps must be positive, got {args.num_eval_steps}"
        )
    if args.warmup_steps < 0:
        raise ValueError(f"--warmup_steps must be >= 0, got {args.warmup_steps}")
    if args.episode_length_s <= 0.0:
        raise ValueError(
            f"--episode_length_s must be positive, got {args.episode_length_s}"
        )
    if args.video and args.num_envs != 1:
        raise ValueError("--video requires --num_envs 1")
    if args.video_length is not None and args.video_length <= 0:
        raise ValueError(f"--video_length must be positive, got {args.video_length}")


def _stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {
            "mean": None,
            "std": None,
            "p50": None,
            "p95": None,
            "min": None,
            "max": None,
        }
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "std": float(array.std()),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "min": float(array.min()),
        "max": float(array.max()),
    }


FIVE_POINT_REPORT_METRICS = (
    "swing_error",
    "stance_error",
    "ground_contact",
    "capture",
    "release_cause",
)


def classify_episode_end(
    done_mask,
    timeout_mask,
    failure_mask,
    success_mask=None,
):
    """Split finished episodes into success, timeout, and failure.

    The five-point task has no success termination. A timeout is unsuccessful
    and is counted separately from an explicit failure such as ground contact.
    """

    if success_mask is None:
        success_mask = done_mask & False
    classified_success = done_mask & success_mask
    classified_timeout = done_mask & ~classified_success & timeout_mask & ~failure_mask
    classified_failure = done_mask & ~classified_success & ~classified_timeout
    return classified_success, classified_timeout, classified_failure


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    _validate_args(args)
    if args.robot_xml:
        print("Ignoring --robot_xml. G6 uses the fixed physical O6 scene.")

    try:
        validate_checkpoint_path(args.checkpoint)
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return 1

    from contextlib import ExitStack
    from train_mimic.scripts import record_ladder_video as video
    if args.video:
        video._configure_video_backend()
    import torch
    from train_mimic.tasks.tracking.mdp.g6_batch import NativeBatch
    from train_mimic.tasks.tracking.rl.g6_ppo import load_checkpoint

    device = args.device or "cpu"
    policy = load_checkpoint(args.checkpoint).to(device)
    batch = NativeBatch(args.num_envs, "cpu", args.seed, episode_length_s=args.episode_length_s)
    stem = Path(args.checkpoint).stem
    returns = np.zeros(args.num_envs)
    episodes, swing_error, stance_error = [], [], []
    successes = falls = captures = releases = 0
    with torch.inference_mode(), ExitStack() as stack:
        for _ in range(args.warmup_steps):
            _, _, done, _ = batch.step(policy.actor(batch.observe().to(device)))
            batch.reset(torch.where(done)[0])
        if args.warmup_steps:
            batch.reset(torch.arange(args.num_envs))
        if args.video:
            output = Path(args.video_folder or "benchmark_results/videos") / f"ladder-{stem}.mp4"
            record = video.open_recorder(stack, batch.envs[0], output,
                                         video.parse_args(["--checkpoint", args.checkpoint]))
        start = time.perf_counter()
        for step in range(args.num_eval_steps):
            if args.video and step < (args.video_length or args.num_eval_steps):
                record()
            _, reward, done, _ = batch.step(policy.actor(batch.observe().to(device)))
            returns += reward.numpy()
            for i, (row, info) in enumerate(zip(batch.rows, batch.infos)):
                error = np.linalg.norm(row["points"] - row["targets"], axis=1)
                sample = batch.envs[i].last_sample
                if sample["stream"] == "demo":
                    moving = np.any(np.asarray(sample["support_sequence"]) <= 0, axis=0)
                else:
                    moving = np.arange(4) == sample["swing"]
                swing_error.extend(error[:4][moving].tolist())
                stance_error.extend(error[:4][~moving].tolist())
                captures += int(info["capture"])
                releases += int(bool(info["lost_grasp"]))
                if done[i]:
                    episodes.append(float(returns[i]))
                    returns[i] = 0
                    successes += int(info["success"])
                    falls += int(info["ground_contact"])
            batch.reset(torch.where(done)[0])
        elapsed = time.perf_counter() - start

    transitions = args.num_envs * args.num_eval_steps
    report = dict(vars(args), task="g6_o6", evaluated_transitions=transitions,
                  samples_per_s=transitions / elapsed, completed_episodes=len(episodes),
                  success_rate=_rate(successes, len(episodes)), ground_contacts=falls,
                  timeouts=len(episodes)-falls-successes, episode_return=_stats(episodes),
                  swing_error=_stats(swing_error), stance_error=_stats(stance_error),
                  capture_rate=captures / transitions, lost_grasp_steps=releases)
    folder = Path(args.output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    base = folder / f"{LADDER_RL_TASK}-{stem}"
    base.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    summary = "\n".join(f"{k} = {v}" for k, v in report.items())
    base.with_suffix(".txt").write_text(summary + "\n")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
