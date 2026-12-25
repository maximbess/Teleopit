#!/usr/bin/env python3
"""Record one RL-only G1 ladder-policy rollout directly to MP4.

Unlike ``benchmark_ladder.py``, this entry point does not aggregate rewards,
classify terminations, calculate metrics, or write text/JSON reports.  It uses
one environment and stops at the first episode termination or the requested
frame limit.

Example:
    python train_mimic/scripts/record_ladder_video.py \
        --checkpoint logs/rsl_rl/g6_ladder_rl/<run>/model_60000.pt \
        --output ladder.mp4 --frames 1000
"""

from __future__ import annotations

import argparse
import sys
import os
import platform
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from typing import Any, Sequence

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Record one trained G1 ladder-policy episode to MP4 without "
            "benchmark metrics."
        )
    )
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=("Output MP4 path (default: <checkpoint_dir>/videos/ladder-<model>.mp4)."),
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=1000,
        help="Maximum number of video frames (default: 1000).",
    )
    parser.add_argument(
        "--warmup_steps",
        type=int,
        default=0,
        help="Unrecorded policy steps before resetting and recording (default: 0).",
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument(
        "--camera_distance",
        type=float,
        default=4.5,
        help="Distance from the fixed overview camera to its target (default: 4.5).",
    )
    parser.add_argument(
        "--camera_azimuth",
        type=float,
        default=30.0,
        help="Fixed outside-ladder camera azimuth in degrees (default: 30).",
    )
    parser.add_argument(
        "--camera_elevation",
        type=float,
        default=-5.0,
        help="Fixed overview camera elevation in degrees (default: -5).",
    )
    parser.add_argument(
        "--camera_lookat",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        default=(-0.45, 0.0, 1.45),
        help=("World-space camera target as X Y Z (default: -0.45 0.0 1.45)."),
    )
    parser.add_argument(
        "--camera_fovy",
        type=float,
        default=48.0,
        help="Vertical field of view in degrees (default: 48).",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=None,
        help="Output FPS (default: policy frequency, normally 50).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--robot_xml",
        type=str,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing output MP4.",
    )
    parser.add_argument("--ladder_phase", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if vars(args).pop("ladder_phase", None):
        print("Ignoring --ladder_phase. Physical G6 uses the training sampler.")
    return args


def _validate_args(args: argparse.Namespace) -> None:
    if args.frames <= 0:
        raise ValueError(f"--frames must be positive, got {args.frames}")
    if args.warmup_steps < 0:
        raise ValueError(f"--warmup_steps must be >= 0, got {args.warmup_steps}")
    if args.width <= 0 or args.height <= 0:
        raise ValueError(
            f"--width and --height must be positive, got {args.width}x{args.height}"
        )
    if args.fps is not None and args.fps <= 0:
        raise ValueError(f"--fps must be positive, got {args.fps}")
    if args.camera_distance <= 0.0:
        raise ValueError(
            f"--camera_distance must be positive, got {args.camera_distance}"
        )
    if not 1.0 <= args.camera_fovy < 180.0:
        raise ValueError(f"--camera_fovy must be in [1, 180), got {args.camera_fovy}")


def _configure_recording_camera(env_cfg: Any, args: argparse.Namespace) -> None:
    """Use a fixed outside-ladder overview instead of torso tracking."""

    env_cfg.viewer.origin_type = env_cfg.viewer.OriginType.WORLD
    env_cfg.viewer.entity_name = None
    env_cfg.viewer.body_name = None
    env_cfg.viewer.lookat = tuple(args.camera_lookat)
    env_cfg.viewer.distance = args.camera_distance
    env_cfg.viewer.azimuth = args.camera_azimuth
    env_cfg.viewer.elevation = args.camera_elevation
    env_cfg.viewer.fovy = args.camera_fovy


def _configure_video_backend() -> None:
    # These variables must be set before importing MuJoCo/GL-dependent modules.
    if "MUJOCO_GL" not in os.environ:
        backend = "egl" if platform.system() == "Linux" else "glfw"
        os.environ["MUJOCO_GL"] = backend
        print(f"[INFO] Defaulting MUJOCO_GL={backend}")
    if (
        os.environ.get("MUJOCO_GL", "").lower() == "egl"
        and "PYOPENGL_PLATFORM" not in os.environ
    ):
        os.environ["PYOPENGL_PLATFORM"] = "egl"
        print("[INFO] Defaulting PYOPENGL_PLATFORM=egl")


def _output_path(args: argparse.Namespace) -> Path:
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    if args.output is None:
        path = checkpoint.parent / "videos" / f"ladder-{checkpoint.stem}.mp4"
    else:
        path = Path(args.output).expanduser().resolve()
    if path.suffix.lower() != ".mp4":
        raise ValueError(f"--output must end with .mp4, got {path}")
    return path


def open_recorder(stack, env, output, args):
    import imageio.v2 as imageio
    import mujoco
    from train_mimic.tasks.tracking.mdp.g6_controller import CONTROL_DT

    output.parent.mkdir(parents=True, exist_ok=True)
    settings = env.model.vis.global_
    settings.offwidth, settings.offheight = args.width, args.height
    settings.fovy = args.camera_fovy
    camera = mujoco.MjvCamera()
    camera.lookat[:] = args.camera_lookat
    camera.distance = args.camera_distance
    camera.azimuth = args.camera_azimuth
    camera.elevation = args.camera_elevation
    renderer = stack.enter_context(mujoco.Renderer(env.model, height=args.height, width=args.width))
    writer = stack.enter_context(imageio.get_writer(str(output), fps=args.fps or round(1 / CONTROL_DT),
                                                   macro_block_size=1))

    def record():
        renderer.update_scene(env.data, camera=camera)
        writer.append_data(renderer.render())
    return record


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    _validate_args(args)
    if args.robot_xml:
        print("Ignoring --robot_xml. G6 uses the fixed physical O6 scene.")

    checkpoint_path = Path(args.checkpoint).expanduser()
    if not checkpoint_path.is_file():
        print(f"Error: Checkpoint not found: {args.checkpoint}")
        return 1
    try:
        output_path = _output_path(args)
    except ValueError as exc:
        print(f"Error: {exc}")
        return 1

    if output_path.exists() and not args.force:
        print(
            f"Error: output already exists: {output_path}. "
            "Pass --force to overwrite it."
        )
        return 1

    _configure_video_backend()
    from contextlib import ExitStack
    import torch
    from train_mimic.tasks.tracking.mdp.g6_batch import NativeBatch
    from train_mimic.tasks.tracking.rl.g6_ppo import load_checkpoint, batch_action

    device = args.device or "cpu"
    policy = load_checkpoint(checkpoint_path).to(device)
    batch = NativeBatch(1, "cpu", args.seed)
    with torch.inference_mode(), ExitStack() as stack:
        for _ in range(args.warmup_steps):
            _, _, done, _ = batch.step(batch_action(policy, batch, device))
            batch.reset(torch.where(done)[0])
        if args.warmup_steps:
            batch.reset(torch.arange(1))
        record = open_recorder(stack, batch.envs[0], output_path, args)
        for step in range(args.frames):
            record()
            _, _, done, _ = batch.step(batch_action(policy, batch, device))
            if done.item():
                break
    print(f"Recorded {step+1} frames to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
