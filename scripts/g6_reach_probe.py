"""Measure command response relative to a matched zero-displacement rollout.

Run with python -m scripts.g6_reach_probe --checkpoint PATH --out results.json.
All commands use equal point weights. Only hands starting free are moved.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.g6_train import decode_action, flat_obs
from train_mimic.tasks.tracking.mdp.g6_controller import G6ClimbEnv, ROOT, load_static_poses
from train_mimic.tasks.tracking.mdp.g6_sample import mirror_poses
from train_mimic.tasks.tracking.rl.g6_ppo import load_checkpoint, single_action


def probe(env, policy, pose, limbs, height, retreat):
    obs = env.reset(pose=pose)
    start = obs["points"]
    target = start.copy()
    target[limbs, 2] += height
    target[limbs, 0] -= retreat
    env.set_targets(target, np.ones(5))
    obs = env.observe()
    points, loads, joints = [], [], []
    ids = env.model.actuator_trnid[:29, 0]
    for _ in range(150):
        raw = single_action(policy, env, torch.from_numpy(flat_obs(obs))).numpy()
        obs, _, done, info = env.step(decode_action(env, raw), raw_action=raw)
        points.append(obs["points"])
        loads.append(obs["loaded"])
        joints.append(obs["qpos"][env.model.jnt_qposadr[ids]])
        if done:
            break
    tail = np.asarray(points[-50:])
    span = np.ptp(joints[-50:], axis=0)
    return dict(pose=pose["name"], limbs=limbs, height_cm=height*100, retreat_cm=retreat*100,
                steps=len(points), ground=info["ground_contact"],
                rise_cm=((tail.mean(0)-start)[:, 2]*100).tolist(),
                xyz_error_cm=(np.linalg.norm(tail-target, axis=2).mean(0)*100).tolist(),
                loaded_fraction=np.mean(loads[-50:], axis=0).tolist(),
                max_span_deg=float(np.rad2deg(span.max())),
                joint=env.model.joint(int(ids[span.argmax()])).name)


@torch.inference_mode()
def run(path, out, mirror_feet=False):
    torch.set_num_threads(1)
    policy = load_checkpoint(path)
    env = G6ClimbEnv(episode_length_s=3.)
    poses = load_static_poses(ROOT / "train_mimic/data/g6/mjlab_resets")
    reflected = mirror_poses(poses)
    rows = []
    for i, pose in enumerate(poses):
        if pose["validation_s"] < 5:
            continue
        free = [j for j, rung in enumerate(pose["actual_rungs_1based"][:2]) if rung < 0]
        if mirror_feet:
            if not free:
                for limb, height in ((2, 0.), (2, .10), (3, .10)):
                    rows.append(probe(env, policy, reflected[i], [limb], height, 0.))
            continue
        if free:
            trials = [(pose, free), (reflected[i], sorted(j ^ 1 for j in free))]
        else:
            trials = [(pose, [2]), (pose, [3])]
        for k, (p, limbs) in enumerate(trials):
            if k == 0 or free:
                control = probe(env, policy, p, limbs, 0., 0.)
            for height, retreat in [(.10, 0.), (.20, 0.), (.10, .10)]:
                row = probe(env, policy, p, limbs, height, retreat)
                row.update(mirrored=bool(k and free), control=control,
                           response_cm=float(np.mean([row["rise_cm"][j]-control["rise_cm"][j]
                                                      for j in limbs])))
                rows.append(row)
        print(pose["name"], len(rows), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mirror-feet", action="store_true",
                        help="Run only mirrored holds and 10 cm lifts, returning raw rollouts")
    args = parser.parse_args()
    run(args.checkpoint, args.out, args.mirror_feet)
