#!/usr/bin/env python3
"""Train the physical G6/O6 five-point controller with batched PPO."""
import argparse
from datetime import datetime
import json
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
    parser.add_argument("--ascent_fraction", type=float, default=.4)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--video_interval", type=int, default=2000)
    parser.add_argument("--video_length", type=int, default=300)
    args = parser.parse_args(argv)
    if min(args.num_envs, args.max_iterations, args.save_interval, args.video_interval, args.video_length) < 1:
        parser.error("Environment, iteration, video and save counts must be positive")
    if not 0 <= args.ascent_fraction <= 1:
        parser.error("--ascent_fraction must be in [0,1]")
    return args


def _run_worker(args):
    import torch
    from train_mimic.tasks.tracking.rl.g6_ppo import Trainer, STEPS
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
    dist = torch.distributed
    if shared_train._is_distributed_env():
        dist.init_process_group("nccl")
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    stamp = [datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")]
    if world > 1:
        dist.broadcast_object_list(stamp, src=0)
    folder = ROOT / "logs/rsl_rl" / args.experiment_name / stamp[0]
    writer = external = None
    try:
        seed = shared_train._resolve_worker_seed(args.seed)
        torch.manual_seed(seed)
        print(f"G6/O6 rank {rank} on {device}, {args.num_envs} worlds per rank, {world*args.num_envs} total", flush=True)
        if rank == 0:
            folder.mkdir(parents=True)
            config = dict(vars(args), task="g6_o6", world_size=world, multiccd=device == "cpu")
            (folder / "g6.json").write_text(json.dumps(config, indent=2))
            if args.logger == "tensorboard":
                from torch.utils.tensorboard import SummaryWriter
                writer = SummaryWriter(str(folder))
            else:
                import importlib
                external = importlib.import_module(args.logger)
                external.init(project=args.experiment_name, config=config)
        trainer = Trainer(args.num_envs, device, seed, args.resume, 1 - args.ascent_fraction)
        print(f"G6 runs in {folder}", flush=True)
        for i in range(args.max_iterations):
            metrics = trainer.train_step()
            if rank != 0:
                continue
            step = trainer.iteration
            metrics["fps"] = STEPS * args.num_envs * world / (metrics["collect_s"] + metrics["learn_s"])
            if writer:
                for key, value in metrics.items():
                    writer.add_scalar("G6/" + key, value, step)
            else:
                external.log(metrics, step=step)
            if i == 0 or step % 10 == 0:
                print(step, metrics, flush=True)
            video = args.video and step % args.video_interval == 0
            if video or step % args.save_interval == 0 or i == args.max_iterations - 1:
                path = trainer.save(folder)
                print("Saved", path, flush=True)
                if video:
                    from train_mimic.scripts.record_ladder_video import main as record
                    record(["--checkpoint", str(path), "--frames", str(args.video_length)])
    finally:
        if writer:
            writer.close()
        if external:
            external.finish()
        shared_train._destroy_process_group(torch)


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
