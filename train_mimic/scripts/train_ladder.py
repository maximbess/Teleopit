#!/usr/bin/env python3
"""Train the physical G6/O6 five-point controller with batched PPO."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from train_mimic.scripts import train as shared_train


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num_envs", type=int, default=1, help="G6 worlds per device")
    parser.add_argument("--max_iterations", type=int, default=60000)
    parser.add_argument("--save_interval", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logger", choices=["tensorboard", "wandb", "swanlab"], default="tensorboard")
    parser.add_argument("--experiment_name", default="g6_ladder_rl")
    parser.add_argument("--robot_xml", help=argparse.SUPPRESS)
    parser.add_argument("--resume")
    parser.add_argument("--device")
    parser.add_argument("--gpu_ids", type=int, nargs="+")
    parser.add_argument("--master_port", type=int, default=29500)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ascent_fraction", type=float, default=.4)
    mode.add_argument("--g6_2", action="store_true", help="Use the live five-family curriculum")
    parser.add_argument("--mix", help="Live JSON file for --g6_2 (default: run-local mix.json)")
    parser.add_argument("--eval_interval", type=int, help="0 disables, defaults to 500 with --g6_2")
    parser.add_argument("--no_eval_video", action="store_true")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--video_interval", type=int, default=2000)
    parser.add_argument("--video_length", type=int, default=300)
    args = parser.parse_args(argv)
    if args.mix and not args.g6_2:
        parser.error("--mix requires --g6_2")
    if args.eval_interval is None:
        args.eval_interval = 500 if args.g6_2 else 0
    if args.eval_interval < 0:
        parser.error("--eval_interval cannot be negative")
    if min(args.num_envs, args.max_iterations, args.save_interval, args.video_interval, args.video_length) < 1:
        parser.error("Environment, iteration, video and save counts must be positive")
    if not 0 <= args.ascent_fraction <= 1:
        parser.error("--ascent_fraction must be in [0,1]")
    return args


def _run_worker(args):
    import torch
    from train_mimic.tasks.tracking.rl.g6_ppo import Trainer
    device = shared_train._resolve_device(args, torch)
    if args.gpu_ids and not shared_train._is_distributed_env():
        device = f"cuda:{args.gpu_ids[0]}"
    if device == "cuda":
        device = "cuda:0"
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("G6 GPU training requires CUDA. No CPU fallback for a GPU launch.")
        torch.cuda.set_device(device)
        torch.cuda.set_stream(torch.cuda.Stream(device=device))
    elif device == "cpu":
        torch.set_num_threads(1)
    else:
        raise ValueError("G6 requires CUDA or CPU")
    # The RSL-RL runner initializes NCCL and handles synchronization.
    rank = int(os.getenv("RANK", "0"))
    world = int(os.getenv("WORLD_SIZE", "1"))
    seed = shared_train._resolve_worker_seed(args.seed)
    torch.manual_seed(seed)
    print(f"G6/O6 rank {rank} on {device}, {args.num_envs} worlds per rank, "
          f"{world*args.num_envs} total", flush=True)
    folder = None
    external = None
    experiment = None
    try:
        if rank == 0:
            stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
            folder = ROOT / "logs/rsl_rl" / args.experiment_name / stamp
            folder.mkdir(parents=True)
            config = dict(vars(args), task="g6_o6", framework="rsl_rl",
                          world_size=world, multiccd=False, environment="mjlab")
            (folder / "g6.json").write_text(json.dumps(config, indent=2))
            print(f"G6 runs in {folder}", flush=True)
            if args.logger == "swanlab":
                import swanlab as external
                external.init(project=args.experiment_name, config=config)
        from train_mimic.scripts.g6_experiment import Experiment
        experiment = Experiment(args, folder)
        trainer = Trainer(args.num_envs, device, seed, args.resume, 1 - args.ascent_fraction,
                          mix=experiment.mix, restore_mix=experiment.use_saved_mix,
                          log_dir=folder, experiment_name=args.experiment_name,
                          save_interval=args.save_interval, max_iterations=args.max_iterations,
                          logger="tensorboard" if args.logger == "swanlab" else args.logger)

        experiment.start(trainer)

        def on_iteration(runner, metrics):
            experiment.evaluate(runner)
            step = runner.current_learning_iteration
            if external:
                external.log(metrics, step=step)
            if args.video and step % args.video_interval == 0:
                from train_mimic.scripts.record_ladder_video import main as record
                path = runner.save(folder)
                record(["--checkpoint", str(path), "--frames", str(args.video_length)])

        trainer.on_iteration = on_iteration
        trainer.learn(args.max_iterations)
    finally:
        if external:
            external.finish()
        shared_train._destroy_process_group(torch)
        if experiment:
            experiment.wait()


def main(argv=None):
    cli = list(sys.argv if argv is None else argv)
    args = parse_args(cli[1:])
    if args.robot_xml:
        print("Ignoring --robot_xml. G6 uses the fixed physical O6 scene.")
    shared_train._validate_multi_gpu_args(args)
    if shared_train._should_launch_multi_gpu(args):
        return shared_train._launch_multi_gpu(args, cli)
    _run_worker(args)


if __name__ == "__main__":
    main()
