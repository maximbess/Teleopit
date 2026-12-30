"""Diagnose handedness without changing training. Run as python -m scripts.g6_symmetry_probe."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.g6_train import decode_action, flat_obs
from train_mimic.tasks.tracking.mdp.g6_controller import G6ClimbEnv
from train_mimic.tasks.tracking.mdp.g6_policy import PolicyInputs
from train_mimic.tasks.tracking.mdp.g6_sample import _opposite, load_training_sampler
from train_mimic.tasks.tracking.rl.g6_ppo import load_checkpoint


class Reflection:
    """Reflect temporal-v3 actor channels across y=0, including rung endpoint order."""

    def __init__(self, model):
        names = [model.joint(int(j)).name for j in model.actuator_trnid[:29, 0]]
        self.order = [names.index(_opposite(n)) for n in names]
        self.sign = torch.tensor([-1 if n.endswith(("_roll_joint", "_yaw_joint")) else 1
                                  for n in names])

    def joints(self, x):
        return x[..., self.order] * self.sign

    def frame(self, x):
        out = x.clone()
        order = [1, 0, 3, 2, 4]
        out[..., :5] = x[..., order]
        for j in (5, 20):
            points = x[..., j:j+15].unflatten(-1, (5, 3))[..., order, :]
            points[..., 1] *= -1
            out[..., j:j+15] = points.flatten(-2)
        out[..., [35, 37, 39]] *= -1  # angular x,z and gravity y
        for j in (41, 70, 99):
            out[..., j:j+29] = self.joints(x[..., j:j+29])
        out[..., 128:] = x[..., [129, 128, 131, 130, 133, 132, 135, 134]]
        return out

    def actor(self, inputs):
        out = inputs.clone()
        for key in ("actor", "actor_history"):
            out[key] = self.frame(inputs[key])
        ladder = inputs["actor_ladder"][..., [3, 4, 5, 0, 1, 2]]
        ladder[..., [1, 4]] *= -1
        out["actor_ladder"] = ladder
        return out


def read(inputs, env, obs):
    return inputs.native([env], torch.from_numpy(flat_obs(obs))[None])


@torch.inference_mode()
def audit(path):
    torch.set_num_threads(1)
    env = G6ClimbEnv()
    sampler = load_training_sampler()
    inputs = PolicyInputs(env.model, "cpu")
    reflect = Reflection(env.model)
    policy = load_checkpoint(path)
    errors, differences, trials = [], [], []
    for pose, opposite in zip(sampler.static_poses, sampler.reflected_poses):
        a = read(inputs, env, env.reset(pose=pose))
        b = read(inputs, env, env.reset(pose=opposite))
        mirrored = reflect.actor(a)
        errors.append(max((mirrored[k]-b[k]).abs().max().item()
                          for k in ("actor", "actor_history", "actor_ladder")))
        delta = (policy.actor(a) - reflect.joints(policy.actor(mirrored)))[0].numpy()
        differences.append(delta * env.scale)
        if pose["validation_s"] < 5 or min(pose["actual_rungs_1based"]) <= 0:
            continue
        for mode in ("original", "reflected"):
            for limb in (None, 2, 3):
                obs = env.reset(pose=pose)
                start = obs["points"]
                if limb is not None:
                    goal = start.copy()
                    goal[limb, 2] += .10
                    env.set_targets(goal, np.ones(5))
                    obs = env.observe()
                heights, loads, joints = [], [], []
                for _ in range(150):
                    x = read(inputs, env, obs)
                    raw = (policy.actor(x) if mode == "original" else
                           reflect.joints(policy.actor(reflect.actor(x))))[0].numpy()
                    obs, _, done, info = env.step(decode_action(env, raw), raw_action=raw)
                    heights.append(obs["points"][2:4, 2] - start[2:4, 2])
                    loads.append(obs["loaded"][2:])
                    joints.append(obs["qpos"][inputs.q.numpy()])
                    if done:
                        break
                span = np.ptp(joints[-50:], axis=0)
                trials.append(dict(pose=pose["name"], mode=mode, limb=limb, steps=len(loads),
                                   ground=info["ground_contact"],
                                   height_cm=(np.mean(heights[-50:], axis=0)*100).tolist(),
                                   loaded=np.mean(loads[-50:], axis=0).tolist(),
                                   largest_joint=env.model.actuator(int(span.argmax())).name,
                                   span_deg=float(np.rad2deg(span.max()))))
                print(trials[-1], flush=True)
    return dict(checkpoint=str(path), max_input_error=max(errors),
                first_action_rms_rad=float(np.mean(np.square(differences))**.5),
                trials=trials)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.checkpoint)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
