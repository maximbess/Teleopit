"""Compare paired native and managed Warp resets, without actions or randomization."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from train_mimic.tasks.tracking.config.g6 import make_g6_env_cfg
from train_mimic.tasks.tracking.mdp.g6_controller import G6ClimbEnv
from train_mimic.tasks.tracking.mdp.g6_sample import load_training_sampler


def counts(values):
    result = {}
    for i, name in enumerate(("grasp", "hand_load", "foot_load")):
        pair = values[:, 2*i:2*i+2]
        # Match left in the original against right in the reflected state,
        # and left in the reflection against right in the original.
        left = pair[:, 0]
        right = pair[:, 1].reshape(-1, 2)[:, ::-1].flatten()
        result[name] = dict(left=float(left.mean()), right=float(right.mean()),
                            left_only=int((left > right).sum()), right_only=int((right > left).sum()))
    return result


def compare(device, stride):
    torch.set_num_threads(1)
    if device.startswith("cuda"):
        import warp as wp
        torch.cuda.set_device(device)
        wp.init()
        wp.set_device(device)
        wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream(device)))
    sampler = load_training_sampler()
    frames = list(range(0, len(sampler.intent)-50, stride))
    samples = [sampler.window(i, i+50, mirror) for i in frames for mirror in (False, True)]
    native = G6ClimbEnv()
    rows = []
    for sample in samples:
        obs = native.reset(sample=sample)
        rows.append(np.r_[obs["grasp"], obs["loaded"]].astype(int))
    cfg = make_g6_env_cfg(len(samples), seed=42, play=True)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device=device))
    try:
        batch = env.unwrapped.command_manager.get_term("ladder").samples
        batch.sampler.sample = iter(samples).__next__
        obs, _ = env.reset()
        warp = obs["actor"][:, 128:134].cpu().numpy().astype(int)
        return dict(device=device, pairs=len(frames), native=counts(np.array(rows)), warp=counts(warp),
                    frames=frames, native_flags=np.array(rows).tolist(), warp_flags=warp.tolist())
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--stride", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("Use a positive stride")
    result = compare(args.device, args.stride)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(result["native"], result["warp"])
