"""Refit archived continuations with fixed commands on the nominal mjlab model."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from scripts.g1_o6_ascent_physics import observe
from teleopit.sim.g1_o6_support.ascent_launch import fixture
from train_mimic.tasks.tracking.config.g6 import playback_model
from train_mimic.tasks.tracking.mdp.g6_controller import (
    ARCHIVE_POOL as ARCHIVE,
    REFIT_PROFILE,
    load_static_poses,
)
from train_mimic.tasks.tracking.mdp.g6_sample import mirror_poses
from .g6_validate import (
    CONTROL_DT,
    SLIP_M,
    control_substeps,
    named_qpos,
    support_points,
    write_named_qpos,
)


STATIC_SECONDS = 5.0
TRANSITION_SECONDS = 0.3


def restore(model, pose):
    data = mujoco.MjData(model)
    write_named_qpos(
        model, data, pose["joint_pos"], pose["root_pos"], pose["root_rot"], pose["qvel"]
    )
    data.ctrl[:] = pose["ctrl"]
    mujoco.mj_forward(model, data)
    return data


def evaluate(model, pose, seconds=STATIC_SECONDS):
    """Return the worst support displacement and a penalty for invalid holds."""
    data = restore(model, pose)
    env = SimpleNamespace(model=model, data=data)
    rungs = np.asarray(pose["actual_rungs_1based"])
    active = rungs > 0
    origin = support_points(data)[active]
    worst = penalty = 0.0
    floor = model.geom("floor").id
    steps = control_substeps(model)
    if seconds not in (STATIC_SECONDS, TRANSITION_SECONDS):
        raise ValueError("Unknown reset validation duration")
    ticks = round(seconds / CONTROL_DT)
    checkpoints = (
        (0, round(2 / CONTROL_DT), ticks) if seconds == STATIC_SECONDS else (0, ticks)
    )
    for tick in range(ticks + 1):
        if tick:
            mujoco.mj_step(model, data, nstep=steps)
            mujoco.mj_forward(model, data)
        if (
            not np.isfinite(data.qpos).all()
            or not np.isfinite(data.qvel).all()
            or np.any(data.contact.geom == floor)
            or data.time + 1e-6 < tick * CONTROL_DT
        ):
            return 1.0, 1000 - tick
        drift = np.linalg.norm(support_points(data)[active] - origin, axis=1)
        worst = max(worst, drift.max())
        if worst > 0.06:
            return worst, 500 - tick
        if tick in checkpoints:
            obs, unintended, _ = observe(env, np.maximum(rungs, 1))
            penalty += 12 * np.sum(obs["loaded"] != active)
            penalty += 8 * np.sum(obs["grasp"] != pose["latched"])
            penalty += 5 * len(unintended)
    return float(worst), int(penalty)


def evaluate_pair(model, pose, seconds=STATIC_SECONDS):
    """Gate both sampled orientations and report the worse drift."""
    slip, penalty = evaluate(model, pose, seconds)
    if penalty or slip > SLIP_M:
        return slip, penalty
    other_slip, other_penalty = evaluate(model, mirror_poses([pose])[0], seconds)
    return max(slip, other_slip), other_penalty


def candidate(model, seed, delta, stance, ratio, *, transition=False):
    data = restore(model, seed)
    q = model.jnt_qposadr[model.actuator_trnid[:29, 0]]
    # Match initial stance torque after removing archive gain multipliers.
    data.ctrl[stance] += (data.ctrl[stance] - data.qpos[q[stance]]) * (ratio - 1)
    data.ctrl[:29] += delta[:29]
    data.qvel[:] = 0
    if seed["actual_rungs_1based"][3] > 0:
        # Shift right sole placement, keeping ankle pitch relative to the rung.
        shift = delta[-1] / 0.8
        data.qpos[q[[6, 10]]] += [-shift, shift]
        data.ctrl[[6, 10]] += [-shift, shift]
    mujoco.mj_forward(model, data)
    for _ in range(1 if transition else 3):
        settle_steps = 10 if transition else 20
        mujoco.mj_step(model, data, nstep=settle_steps * control_substeps(model))
        mujoco.mj_forward(model, data)
    pose = dict(
        seed,
        root_pos=data.qpos[:3].tolist(),
        root_rot=data.qpos[3:7].tolist(),
        joint_pos=named_qpos(model, data),
        ctrl=data.ctrl.tolist(),
        qvel=data.qvel.tolist(),
        close_s=0.0,
        nominal_hold=True,
        validation_s=TRANSITION_SECONDS if transition else STATIC_SECONDS,
    )
    slip, penalty = evaluate_pair(model, pose, pose["validation_s"])
    return (1000 * slip + penalty + np.linalg.norm(delta), slip, penalty, pose)


def fit(model, seed, index, pool, generations):
    launch = fixture()
    stance, ratio = launch["stance_ids"], launch["gain_ratio"]
    rng = np.random.default_rng(412 + index)
    # Angular command scales in radians, last coordinate in metres.
    sigma = np.array(
        [0.035, 0.025, 0.03, 0.035, 0.08, 0.05] * 2
        + [0.05, 0.03, 0.065]
        + [0.04, 0.034, 0.035, 0.03, 0.025, 0.02, 0.02] * 2
        + [0.023]
    )
    mean = np.zeros_like(sigma)
    elite = []
    for generation in range(generations):
        trials = rng.normal(size=(16, len(mean))) * sigma + mean
        if generation == 0:
            trials[0] = 0
        results = pool.map(lambda x: candidate(model, seed, x, stance, ratio), trials)
        for x, (loss, slip, penalty, pose) in zip(trials, results):
            if not penalty and slip <= SLIP_M:
                return pose, slip
            elite.append((loss, x))
        elite = sorted(elite, key=lambda item: item[0])[:4]
        best = np.stack([x for _, x in elite])
        mean = best.mean(axis=0)
        sigma = np.maximum(0.7 * sigma + 0.3 * best.std(axis=0), 0.0015)
    return None, None


def fit_transition(model, seed, index, pool):
    """Settle independent variants, including repeated lifted-foot seeds."""
    launch = fixture()
    rng = np.random.default_rng(10000 + index)

    def trial(delta):
        return candidate(
            model,
            seed,
            delta,
            launch["stance_ids"],
            launch["gain_ratio"],
            transition=True,
        )

    for scale in (0.008, 0.016, 0.032, 0.05):
        trials = rng.normal(0, scale, (32, 30))
        results = list(pool.map(trial, trials))
        valid = [r for r in results if r[1] <= SLIP_M and not r[2]]
        if valid:
            return min(valid, key=lambda r: r[0])[3]
    return None


def publish(model, seeds, candidates, output):
    """Recheck serialized snapshots and publish only distinct passing fits."""
    if not np.isclose(model.opt.timestep, 0.005) or np.any(
        model.eq_type == mujoco.mjtEq.mjEQ_WELD
    ):
        raise ValueError("Expected nominal 5 ms G6 without welds")
    output.mkdir(parents=True, exist_ok=True)
    accepted = []
    audit = []
    seen = set()
    for index, seed in enumerate(seeds):
        source = seed["source"]
        row = {
            "source": source,
            "rungs": seed["actual_rungs_1based"],
            "result": "no passing fit",
        }
        audit.append(row)
        pose = candidates.get(source)
        if pose is None:
            continue
        if any(
            seed[k] != pose[k]
            for k in ("latched", "actual_rungs_1based", "scene_sha256")
        ):
            raise ValueError(f"Changed support or scene for {source}")
        pose = dict(pose, nominal_hold=True, close_s=0.0)
        seconds = pose.setdefault("validation_s", STATIC_SECONDS)
        slip, penalty = evaluate_pair(model, pose, seconds)
        if penalty or slip > SLIP_M:
            continue
        signature = tuple(restore(model, pose).qpos.round(6))
        if signature in seen:
            row["result"] = "duplicate"
            continue
        seen.add(signature)
        # Legacy source names describe intent on a different ladder.
        lh, rh, lf, rf = (str(r) if r > 0 else "free" for r in row["rungs"])
        pose["name"] = f"g6_{index:02d}_hands_{lh}_{rh}_feet_{lf}_{rf}"
        name = Path(source).stem + ".json"
        if "translated_from" in pose:
            row["translated_from"] = pose["translated_from"]
        row.update(
            result="accepted", validation_s=seconds, max_slip_mm=round(1000 * slip, 4)
        )
        accepted.append(name)
        (output / name).write_text(json.dumps(pose, indent=2) + "\n")
    if not accepted:
        raise ValueError("No verified poses to publish")
    manifest = dict(
        profile=REFIT_PROFILE, count=len(accepted), poses=accepted, audit=audit
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return len(accepted)


def refit(source_dir, output):
    model = playback_model()
    seeds = load_static_poses(source_dir)
    bundled = load_static_poses(ARCHIVE.parent / "mjlab_resets")
    prior = {p["source"]: p for p in bundled}
    candidates = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, seed in enumerate(seeds):
            source = seed["source"]
            pose = prior.get(source) if source_dir == ARCHIVE else None
            if pose:
                slip, penalty = evaluate_pair(
                    model, pose, pose.get("validation_s", STATIC_SECONDS)
                )
                if penalty or slip > SLIP_M:
                    pose = None
            if not pose:
                pose = fit_transition(model, seed, i, pool)
                if pose:
                    slip, penalty = evaluate_pair(model, pose)
                    if not penalty and slip <= SLIP_M:
                        pose["validation_s"] = STATIC_SECONDS
            if not pose:
                pose, _ = fit(model, seed, i, pool, 16)
            if not pose:
                pose, _ = fit(model, seed, i + 100, pool, 36)
            candidates[source] = pose
    return complete_bank(model, seeds, candidates, output)


def complete_bank(model, seeds, candidates, output):
    # A rigid translation can reuse a lower stance only if every support
    # moves exactly one rung. Revalidate from scratch at the new height.
    for seed in seeds:
        source = seed["source"]
        if candidates[source]:
            continue
        lower = [r - 1 if r > 0 else r for r in seed["actual_rungs_1based"]]
        # Prefer the closest body posture and preserve crossed-arm intent.
        bases = [
            p
            for p in candidates.values()
            if p
            and p["actual_rungs_1based"] == lower
            and p["source"].startswith("arms_crossed")
            == source.startswith("arms_crossed")
        ]

        def distance(pose):
            return np.linalg.norm(np.subtract(pose["ctrl"][:29], seed["ctrl"][:29]))

        for base in sorted(bases, key=distance):
            data = restore(model, base)
            shift = (
                data.geom("left_ladder_rung_03").xpos
                - data.geom("left_ladder_rung_02").xpos
            )
            pose = dict(
                base,
                root_pos=(data.qpos[:3] + shift).tolist(),
                translated_from=base["source"],
                validation_s=STATIC_SECONDS,
                source=source,
                actual_rungs_1based=seed["actual_rungs_1based"],
                candidate_rungs_1based=seed["candidate_rungs_1based"],
            )
            slip, penalty = evaluate_pair(model, pose)
            if not penalty and slip <= SLIP_M:
                candidates[source] = pose
                break
    return publish(model, seeds, candidates, output)
