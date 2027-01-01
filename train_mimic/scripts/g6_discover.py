"""CPU-only movement tests. Only compact pose and score data go to DeepSeek."""
import argparse
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import torch

from scripts.g6_train import decode_action, flat_obs
from train_mimic.tasks.tracking.mdp.g6_controller import G6ClimbEnv, ROOT
from train_mimic.tasks.tracking.mdp.g6_sample import POINT_NAMES
from train_mimic.tasks.tracking.rl.g6_ppo import load_checkpoint, single_action


MODEL = "deepseek-v4-pro"


def api_key():
    if os.getenv("DEEPSEEK_API_KEY"):
        return os.environ["DEEPSEEK_API_KEY"]
    for line in (ROOT / ".env").read_text().splitlines():
        name, _, value = line.partition("=")
        if name.strip() == "DEEPSEEK_API_KEY" and value.strip():
            return value.strip().strip("'\"")
    raise FileNotFoundError("Missing API key")


def chat(body, timeout):
    request = Request("https://api.deepseek.com/chat/completions", json.dumps(body).encode(),
                      {"Authorization": "Bearer " + api_key(), "Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def check_connection():
    """Verify authentication, model access and JSON output without sending training data."""
    print(f"G6 DeepSeek checking {MODEL} connectivity...", flush=True)
    body = dict(model=MODEL, thinking={"type": "disabled"}, max_tokens=32,
                response_format={"type": "json_object"},
                messages=[dict(role="user", content='Return only this JSON: {"ok":true}')])
    try:
        reply = chat(body, timeout=15)
        result = json.loads(reply["choices"][0]["message"]["content"])
        if not isinstance(result, dict) or result.get("ok") is not True:
            raise ValueError("Unexpected response")
    except HTTPError as exc:
        cause = {401: "invalid API key", 402: "insufficient balance", 403: "access denied",
                 429: "rate limited"}.get(exc.code, "API request failed")
        reason = f"HTTP {exc.code} ({cause})"
    except (FileNotFoundError, PermissionError):
        reason = "missing DEEPSEEK_API_KEY or unreadable .env"
    except (TimeoutError, URLError, OSError):
        reason = "network, TLS or timeout error"
    except Exception as exc:
        # Never echo request headers, response bodies or exception messages.
        reason = f"invalid API response ({type(exc).__name__})"
    else:
        usage = reply.get("usage") or {}
        print(f"G6 DeepSeek OK | {MODEL} | authenticated JSON response | "
              f"tokens={usage.get('total_tokens', 'unknown')} | discovery reasoning=max", flush=True)
        return dict(ok=True, model=MODEL, usage=usage)
    print(f"G6 DeepSeek FAILED | {reason} | training continues, discovery will retry "
          "with local fallback", flush=True)
    return dict(ok=False, model=MODEL, reason=reason)


def choices(pose):
    # For single-point probes keep at least one hand attached during foot moves.
    free = pose["movable"]
    return [j for j in free if j not in (2, 3) or not {0, 1} <= set(free)]


def propose(poses, previous, count, usage_log=None, *, requested=False):
    if requested:
        task = f"""Propose {count} distinct movements you believe a humanoid can physically perform.
Choose any starting pose for each test. Move one point while the others stay near
their starting positions. Include intermediate steps, corrections, lateral motion
and diagonals across different limbs, not just full rung climbs. A rung is about
26 cm up and 10 cm forward. Check starting coordinates, supports (nonpositive
rungs are free), reach and clearance. Short validation_s indicates a transitional
start. Avoid repeats. A previous failure may reflect controller limitations.
Accepted means queued for practice, not proof of feasibility."""
        catalog = [dict(id=i, xyz=p["xyz"], rungs=p["rungs"], validation_s=p["validation_s"],
                        choices=[POINT_NAMES[j] for j in choices(p)]) for i, p in enumerate(poses)]
    else:
        task = f"""Invent {count} distinct, useful climbing tests for a humanoid on a ladder.
Choose ONE point per test to isolate what the controller struggles with. Other points
hold still. Each pose has a "slots" count. Generate exactly that many tests for
each pose in order, then move on. Think of everyday moves and challenging ones.
Suspected blind spots: reaching high overhead with either hand, raising one foot,
and holding still without shaking. Vary direction and distance, include left/right
comparisons. A rung is roughly 26 cm up and 10 cm forward. Include intermediate
steps, larger reaches, small corrections, lateral shifts and diagonals. Don't copy
one displacement across poses. Favor hand and foot tests over head-only commands.
For upward reaches try straight up as well as angled. Feet start on rungs, so
clear the rung before moving up. Avoid commanding a foot down through its rung.
Seek new realistic weak spots. Avoid repeats and near copies of previous commands.
Do not maximize distance to force failures. High error, jitter
or drift is bad. Accepted includes partial reaches saved for practice."""
        base, extra = divmod(count, len(poses))
        catalog = [dict(id=i, slots=base + int(i < extra), xyz=p.get("xyz"),
                        choices=[POINT_NAMES[j] for j in choices(p)])
                   for i, p in enumerate(poses) if base or i < extra]
    prompt = f"""{task}

Use only the named choices for the selected pose id. xyz lists absolute cm in order
{POINT_NAMES}. Head moves with torso. Give RELATIVE integer cm [forward,left,up].
Negative values mean back, right, down. Limit vector length to 50 cm for limbs,
20 cm for head. Use "hold" with [0,0,0] to test stillness.
Return JSON only, e.g. {{"tests":[{{"pose":0,"point":"right_hand","cm":[0,-4,24]}},
{{"pose":2,"point":"left_foot","cm":[-6,0,12]}}]}}."""
    feedback = []
    for row in previous:
        result = {k: row[k] for k in (
            "pose", "error_cm", "jitter_cm", "drift_cm", "joint_span_deg",
            "rejected", "trial_issue", "fell", "invalid", "accepted", "hard") if k in row}
        result["requested_cm"] = {POINT_NAMES[int(k)]: v for k, v in row["offsets"].items()}
        if "achieved_cm" in row:
            result["moved_cm"] = {POINT_NAMES[int(j)]: row["achieved_cm"][int(j)]
                                  for j in row["offsets"]}
        feedback.append(result)
    payload = json.dumps(dict(poses=catalog, previous=feedback), separators=(",", ":"))
    body = dict(model=MODEL, thinking={"type": "enabled"}, reasoning_effort="max",
                response_format={"type": "json_object"}, max_tokens=32768,
                messages=[dict(role="system", content=prompt),
                          dict(role="user", content=payload)])
    reply = chat(body, timeout=300)
    if usage_log is not None:
        usage_log.append(dict(model=reply.get("model", body["model"]), usage=reply.get("usage"),
                              reasoning_effort=body["reasoning_effort"]))
    content = reply["choices"][0]["message"]["content"]
    tests = json.loads(content)["tests"]
    if not isinstance(tests, list):
        raise ValueError("Expected tests")
    return tests[:count]


def parse_test(test, poses):
    if not isinstance(test, dict) or type(test.get("pose")) is not int:
        return None
    i = test["pose"]
    if not 0 <= i < len(poses):
        return None
    point, xyz = test.get("point"), test.get("cm")
    if not isinstance(xyz, list) or len(xyz) != 3:
        return None
    if any(type(x) not in (int, float) or not -50 <= x <= 50 for x in xyz):
        return None
    delta = np.zeros((5, 3))
    # A zero displacement is a hold even when the model names a fixed hand.
    if not any(xyz) and (point == "hold" or point in POINT_NAMES):
        return i, delta, "hold"
    if point not in POINT_NAMES:
        return None
    j = POINT_NAMES.index(point)
    if j not in choices(poses[i]) or not 1 <= np.linalg.norm(xyz) <= (20 if j == 4 else 50):
        return None
    delta[j] = np.asarray(xyz) / 100
    axes = [("forward", "back"), ("left", "right"), ("up", "down")]
    directions = [f"{abs(v):g} {pos if v > 0 else neg}"
                  for v, (pos, neg) in zip(xyz, axes) if v]
    return i, delta, point + " " + " ".join(directions)


def score(start, target, points):
    tail = points[-50:]
    mean = tail.mean(0)
    def distance(x):
        return np.linalg.norm(x, axis=-1)

    active = distance(target - start) > .005
    errors = distance(points - target)
    outside = np.flatnonzero(errors.max(1) > .05)
    settled = int(outside[-1]+1) if outside.size else 0
    jitter = distance(tail - mean).max(1)
    drift = distance(mean - start)[~active].max(initial=0.)
    error = errors[-50:, active if active.any() else slice(None)].mean(0).max()
    reach = None
    if active.any():
        direction = (target-start)[active]
        projection = ((points-start)[:, active]*direction).sum(2)/(direction**2).sum(1)
        reach = round(float(projection.mean(1).max()), 2)
    return dict(max_reach_fraction=reach, error_cm=round(float(error)*100, 2), jitter_cm=round(float(jitter.mean())*100, 2),
                drift_cm=round(float(drift)*100, 2),
                settle_s=round(settled*.02, 2) if settled <= len(points)-25 else None,
                achieved_cm=np.rint((mean-start)*100).astype(int).tolist())


def trial(env, policy, pose, target):
    obs = env.reset(pose=pose)
    start = obs["points"]
    env.set_targets(target, np.ones(5))
    obs = env.observe()
    history, collisions, joints = [], [], []
    body = env.model.jnt_qposadr[env.model.actuator_trnid[:29, 0]]
    for _ in range(150):
        raw = single_action(policy, env, torch.from_numpy(flat_obs(obs))).numpy()
        if not np.isfinite(raw).all():
            return {"invalid": True}, None
        obs, _, done, info = env.step(decode_action(env, raw), raw_action=raw)
        if info["ground_contact"]:
            return {"fell": True}, None
        if not (np.all(np.abs(obs["qpos"]) < 100) and np.all(np.abs(obs["qvel"]) < 1e4)
                and np.isfinite(obs["points"]).all()):
            return {"invalid": True}, None
        history.append(obs["points"])
        joints.append(obs["qpos"][body])
        collisions.append(info["reward_terms"]["self_collisions"] < 0)
        if done:
            break
    points = np.stack(history)
    metrics = score(start, target, points)
    metrics["joint_span_deg"] = round(float(np.rad2deg(np.ptp(joints[-50:], axis=0).max())), 2)
    metrics["collision_fraction"] = round(float(np.mean(collisions[-50:])), 2)
    # Use a real frame close to the tail centroid, never extrapolate a failed reach.
    tail = points[-50:]
    error = np.linalg.norm(tail-tail.mean(0), axis=2).max(1)
    reached = tail[error.argmin()]
    for failed, reason in [(len(points) < 150, "short"), (error.max() > .06, "unstable"),
                           (not obs["loaded"].any(), "unsupported"),
                           (metrics["collision_fraction"] > .5, "collision")]:
        if failed:
            return dict(metrics, rejected=reason), None
    active = np.flatnonzero(np.linalg.norm(target-start, axis=1) > .005)
    if active.size:
        if metrics["drift_cm"] > 5:
            return dict(metrics, rejected="drift"), None
        direction = (target-start)[active]
        progress = ((reached-start)[active]*direction).sum(1)/np.linalg.norm(direction, axis=1)
        active = active[progress >= .015]
        if not active.size:
            return dict(metrics, rejected="no_progress"), None
    elif metrics["jitter_cm"] < .4 and metrics["error_cm"] < 2 and metrics["joint_span_deg"] < 5:
        return dict(metrics, rejected="easy_hold"), None
    difficulty = min(5., metrics["error_cm"]/5 + metrics["jitter_cm"] +
                     metrics["drift_cm"]/4 + metrics["joint_span_deg"]/10)
    replay = start.copy()
    replay[active] = reached[active]
    return metrics, dict(source=pose["source"], target=replay.tolist(),
                         active=active.tolist(), difficulty=difficulty)


def weak_spot(metrics):
    """Count tracking failures independently of reachability for replay."""
    if metrics.get("invalid") or metrics.get("rejected") in {"short", "easy_hold"}:
        return False
    return bool(metrics.get("fell") or metrics.get("rejected") or
                metrics.get("error_cm", 0) > 5 or metrics.get("drift_cm", 0) > 5 or
                metrics.get("jitter_cm", 0) >= 1 or metrics.get("joint_span_deg", 0) >= 5)


@torch.inference_mode()
def discover(path, previous, count, seed, agent, max_rounds=6, *, requested=False):
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    policy = load_checkpoint(path)
    env = G6ClimbEnv(episode_length_s=3.)
    poses = [p for p in env.static_poses if p["validation_s"] >= 5]
    if requested:
        # Append transitional starts so legacy feedback keeps its original IDs.
        poses.extend(p for p in env.static_poses if p["validation_s"] < 5)
    starts = [env.reset(pose=p)["points"] for p in poses]
    catalog = [dict(id=i, xyz=np.rint(x*100).astype(int).tolist(),
                    rungs=p.get("actual_rungs_1based"), validation_s=p["validation_s"],
                    movable=[j for j in range(5) if j >= 2 or not p["latched"][j]])
               for i, (p, x) in enumerate(zip(poses, starts))]
    results, candidates = [], []
    holds, drift = set(), set()

    def evaluate(i, delta, name, origin):
        metrics, entry = trial(env, policy, poses[i], starts[i]+delta)
        if not delta.any():
            holds.add(i)
        if metrics.get("rejected") == "drift":
            drift.add(i)
        hard = weak_spot(metrics)
        accepted = entry is not None and (origin != "agent" or hard)
        if requested:
            accepted = not metrics.get("invalid", False)
            entry = dict(source=poses[i]["source"], target=(starts[i]+delta).tolist(),
                         active=np.flatnonzero(delta.any(axis=1)).tolist(), difficulty=0.)
            if "rejected" in metrics:
                metrics["trial_issue"] = metrics.pop("rejected")
        results.append(dict(pose=i, name=name, origin=origin,
                            offsets={str(j): np.rint(x*100).astype(int).tolist()
                                     for j, x in enumerate(delta) if np.linalg.norm(x) > .005},
                            hard=hard, accepted=accepted, **metrics))
        if accepted:
            candidates.append(entry)
        return hard

    api_usage = []
    hard_count = calls = 0
    stop = "offline"
    if agent:
        seen = {}
        stop = "round_limit"
        for _ in range(max_rounds):
            calls += 1
            feedback = (previous["results"] + results)[-50:]
            try:
                if requested:
                    proposals = propose(catalog, feedback, min(30, count-len(candidates)),
                                        api_usage, requested=True)
                else:
                    proposals = propose(catalog, feedback, min(30, max(len(poses), count-hard_count)), api_usage)
            except Exception as exc:
                print("DeepSeek unavailable, using local proposals", type(exc).__name__, flush=True)
                stop = "api_error"
                break
            for test in proposals:
                parsed = parse_test(test, catalog)
                if parsed is None:
                    continue
                i, delta, name = parsed
                key = (i, tuple(np.flatnonzero(delta.any(axis=1))))
                attempts = seen.setdefault(key, [])
                if any(np.linalg.norm(delta-old) < .025 for old in attempts):
                    continue
                attempts.append(delta)
                hard_count += int(evaluate(i, delta, name, "agent"))
                progress = len(candidates) if requested else hard_count
                if progress == count:
                    stop = "target_reached"
                    break
            progress = len(candidates) if requested else hard_count
            label = "requested" if requested else "hard"
            print(f"DeepSeek round {calls}: {progress}/{count} {label} movements", flush=True)
            if progress == count:
                break

    # Always reserve local exploration, including extensions of previous reaches.
    by_source = {p["source"]: i for i, p in enumerate(poses)}
    seeds = [e for e in previous["rows"] if e["source"] in by_source]
    for k in range(max(count-len(results), count//3)):
        if not requested and seeds and k % 2 == 0:
            row = seeds[rng.integers(len(seeds))]
            i = by_source[row["source"]]
            delta = row["target"] - starts[i]
        else:
            i = int(rng.integers(len(poses)))
            delta = np.zeros((5, 3))
        j = int(rng.choice(choices(catalog[i])))
        direction = rng.normal(size=3)
        delta[j] += direction / np.linalg.norm(direction) * rng.uniform(.04, .16 if j < 4 else .08)
        evaluate(i, delta, POINT_NAMES[j], "local")
    for i in sorted(drift - holds):
        evaluate(i, np.zeros((5, 3)), "hold", "control")
    return dict(results=results, candidates=candidates, hard_count=hard_count,
                hard_target=count if agent and not requested else 0, agent_calls=calls, api_usage=api_usage, stop=stop)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("step", type=int)
    parser.add_argument("count", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("--max-rounds", type=int, default=6)
    parser.add_argument("--agent", action="store_true")
    parser.add_argument("--requested", action="store_true")
    args = parser.parse_args()
    prior = json.loads((args.folder / "input.json").read_text())
    output = discover(args.folder / "actor.pt", prior, args.count, args.seed, args.agent, args.max_rounds,
                      requested=args.requested)
    (args.folder / f"{args.step}.json").write_text(json.dumps(output, allow_nan=False))
