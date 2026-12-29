"""Fixed, deterministic native G6 evaluation for temporal checkpoints."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))


def cases(sampler):
    # Keep this independent of the training mix, random seeds and local pose fits.
    for pose in sampler.static_poses:
        if pose["validation_s"] >= 5 and min(pose["actual_rungs_1based"]) > 0:
            for task, point in (("hold", None), ("lift_left", 2), ("lift_right", 3)):
                yield task, point, dict(pose=pose)
    for mirror in (False, True):
        for task, point, start, end in (
            ("placement", 3, 540, 625), ("hand", 1, 1320, 1460),
            ("demo", 3, 90, 240), ("demo", 2, 870, 1010),
        ):
            yield task, point ^ int(mirror), dict(sample=sampler.window(start, end, mirror))


def rollout(env, policy, task, point, reset, frames=None):
    import torch
    from scripts.g6_train import decode_action, flat_obs
    from train_mimic.tasks.tracking.rl.g6_ppo import single_action

    obs = env.reset(**reset)
    start = obs["points"]
    if task.startswith("lift"):
        target = start.copy()
        target[point, 2] += .10
        env.set_targets(target, np.ones(5))
        obs = env.observe()
    joints = env.model.jnt_qposadr[env.model.actuator_trnid[:29, 0]]
    points, positions, loads, retained, supports = [], [], [], [], []
    sample = reset.get("sample")
    for step in range(150):
        raw = single_action(policy, env, torch.from_numpy(flat_obs(obs))).numpy()
        obs, _, done, info = env.step(decode_action(env, raw), raw_action=raw)
        if frames is not None and step % 2 == 0:
            frames.append(obs["qpos"].copy())
        points.append(obs["points"])
        positions.append(obs["qpos"][joints])
        loads.append(obs["loaded"])
        required = np.ones(4, dtype=bool)
        if sample:
            seq = sample["support_sequence"]
            required = seq[min(step + 1, len(seq)-1)] > 0
        elif point is not None:
            required[point] = False
        retained.append(bool(obs["grasp"][required[:2]].all()))
        supports.append(bool(obs["loaded"][required].all()))
        if done:
            break
    tail = np.asarray(points[-50:])
    error = np.linalg.norm(tail - env.targets, axis=2)
    complete = len(points) == 150 and not info["ground_contact"]
    metrics = dict(completed=float(complete), grasp_fraction=float(np.mean(retained)),
                   continuous_grasp=float(all(retained) and complete),
                   support_fraction=float(np.mean(supports)),
                   error_m=float(error.mean()))
    if task == "hold":
        q = np.asarray(positions[-50:])
        metrics.update(joint_step_rms_rad=float(np.mean(np.diff(q, axis=0)**2)**.5) if len(q)>1 else 0.,
                       max_joint_span_rad=float(np.ptp(q, axis=0).max()),
                       point_jitter_m=float(np.linalg.norm(tail.std(axis=0), axis=1).max()),
                       max_drift_m=float(error.max()))
    else:
        metrics["moving_error_m"] = float(error[:, point].mean())
        loaded = np.asarray(loads[-50:])
        if task.startswith("lift"):
            rise = tail[:, point, 2] - start[point, 2]
            transfer = ~loaded[:, point] & loaded[:, point ^ 1]
            metrics.update(height_m=float(rise.mean()), peak_m=float(np.max(np.asarray(points)[:, point, 2])-start[point, 2]),
                           unload_fraction=float(transfer.mean()),
                           success=float(complete and all(retained) and
                                         np.mean((rise >= .08) & transfer) >= .9))
        elif task == "placement":
            metrics.update(contact_fraction=float(loaded[:, point].mean()),
                           success=float(complete and all(retained) and
                                         np.mean(loaded[:, point] & (error[:, point] <= .03)) >= .9))
    return metrics


def evaluate(checkpoint, out, video=False):
    from train_mimic.scripts.record_ladder_video import _configure_video_backend, open_recorder, parse_args
    if video:
        _configure_video_backend()
    import torch
    from torch.utils.tensorboard import SummaryWriter
    from train_mimic.tasks.tracking.mdp.g6_sample import load_training_sampler
    from train_mimic.tasks.tracking.mdp.g6_controller import G6ClimbEnv, load_static_poses
    from train_mimic.tasks.tracking.rl.g6_ppo import load_checkpoint
    torch.set_num_threads(1)
    step = torch.load(checkpoint, map_location="cpu", weights_only=True)["iter"]
    policy = load_checkpoint(checkpoint)
    env = G6ClimbEnv(episode_length_s=3.)
    sampler = load_training_sampler(static_poses=load_static_poses(ROOT / "train_mimic/data/g6/mjlab_resets"))
    out.mkdir(parents=True, exist_ok=True)
    rows, totals, clips = [], {}, {}
    start = perf_counter()
    with torch.inference_mode():
        for task, point, reset in cases(sampler):
            source = reset.get("sample", reset.get("pose"))
            name = source["name"]
            frames = None
            if video and task in ("hold", "lift_right", "placement") and task not in clips:
                frames = clips[task] = []
            metrics = rollout(env, policy, task, point, reset, frames)
            rows.append(dict(task=task, name=name, point=point, mirrored=source.get("mirrored", False),
                             metrics=metrics))
            for key, value in metrics.items():
                totals.setdefault(f"{task}/{key}", []).append(value)
    summary = {key: float(np.mean(values)) for key, values in totals.items()}
    report = dict(step=step, checkpoint=str(checkpoint), elapsed_s=perf_counter()-start,
                  summary=summary, cases=rows)
    (out / f"{step}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with SummaryWriter(str(out)) as writer:
        for key, value in summary.items():
            writer.add_scalar("Eval/" + key, value, step)
    print(json.dumps(summary, indent=2), flush=True)
    # Persist metrics before touching GL. Headless nodes can lack a renderer.
    if clips:
        import mujoco
        args = parse_args(["--checkpoint", str(checkpoint), "--width", "640",
                           "--height", "480", "--fps", "25", "--camera_distance", "3"])
        for task, frames in clips.items():
            with ExitStack() as stack:
                record = open_recorder(stack, env, out / f"{step}_{task}.mp4", args)
                for qpos in frames:
                    env.data.qpos[:] = qpos
                    mujoco.mj_forward(env.model, env.data)
                    record()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    evaluate(args.checkpoint, args.out, args.video)
