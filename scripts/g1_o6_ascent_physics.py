"""Replay G6 ascent commands on the floating MuJoCo robot and gate each transfer."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from teleopit.sim.g1_o6.diagnostics import contacts
from teleopit.sim.g1_o6_support.ascent_launch import (
    DEFAULT_FIXTURE,
    fixture,
    load_launch_model,
)
from teleopit.sim.g1_o6_support.guards import CRITERIA, measured_opening
from teleopit.sim.g1_o6_support.kinematics import collision_pair
from teleopit.sim.g1_o6_support.pose_contacts import LOADED_N, external_hand_contacts
from teleopit.sim.g1_o6_support.regrasp_balance import StanceServos
from teleopit.sim.g1_o6_support.regrasp_measure import (
    SUPPORTS,
    Gap,
    hand_state,
    pelvis_angle,
)
from teleopit.sim.g1_o6_support.regrasp_unassisted import require_floating_root

OUTPUT = Path("outputs/g1_o6")
ARCHIVE = OUTPUT / "rung7_redistribution_verified"
SCENE = OUTPUT / "g6_thumb_reference/runs/control_screen/scene.mjb"
START = np.array([7, 7, 2, 2])
END = START + 1
CONTROL_DT = 0.02


def verify_model(model):
    require_floating_root(model)
    if (
        model.opt.timestep != 0.001
        or model.na
        or model.neq != 10
        or np.any(model.eq_type != mujoco.mjtEq.mjEQ_JOINT)
        or not all("_o6_" in model.joint(j).name for j in model.eq_obj1id)
    ):
        raise ValueError(
            "requires floating G6/physical O6 with 1 ms native integration"
        )


def prepare(scene, archive):
    model = load_launch_model(scene, archive)
    verify_model(model)
    source = fixture(archive)
    data = mujoco.MjData(model)
    data.qpos[:], data.qvel[:], data.ctrl[:] = (
        source[f"initial_{k}"] for k in ("qpos", "qvel", "ctrl")
    )
    mujoco.mj_forward(model, data)
    ids = source["stance_ids"]
    servos = StanceServos(
        model, ids, data.actuator_length[ids], data.ctrl[ids], source["gain_ratio"]
    )
    for command in source["preparation_ctrl"]:
        servos.target(data.time)
        data.ctrl[:] = command
        mujoco.mj_step(model, data, nstep=20)
        mujoco.mj_forward(model, data)
    err = float(np.max(np.abs(data.qpos - source["launch_qpos"])))
    if err > 1e-7 or np.max(np.abs(data.qvel - source["launch_qvel"])) > 1e-5:
        raise ValueError(f"prepared launch differs from the archive (qpos max {err})")
    return SimpleNamespace(model=model, data=data, support_targets={}), err


def baseline_hold(archive):
    """Archived commands are stamped at interval end. Convert to left-held targets."""
    source = fixture(archive)
    return {
        "time": np.arange(101) * CONTROL_DT,
        "qpos": source["baseline_qpos"],
        "ctrl": source["baseline_ctrl"],
        "moving": np.full(101, -1),
        "phase": np.full(101, "baseline_hold"),
        "support": np.tile(START, (101, 1)),
        "grip": np.zeros((101, 2)),
    }


def validate(stream, env):
    n, model = len(stream["time"]), env.model
    for name, shape in (
        ("ctrl", (n, model.nu)),
        ("qpos", (n, model.nq)),
        ("moving", (n,)),
        ("phase", (n,)),
        ("support", (n, 4)),
        ("grip", (n, 2)),
    ):
        if stream[name].shape != shape:
            raise ValueError(f"{name} must have shape {shape}")
    if n < 2 or not np.allclose(
        stream["time"], np.arange(n) * CONTROL_DT, atol=1e-8, rtol=0
    ):
        raise ValueError("ascent replay requires a 20 ms stream starting at zero")
    if (
        not np.isfinite(stream["qpos"]).all()
        or not np.isfinite(stream["ctrl"]).all()
        or not np.isin(stream["moving"], [-1, 0, 1, 2, 3]).all()
    ):
        raise ValueError("invalid ascent motion or limb index")
    if not np.allclose(stream["qpos"][0], env.data.qpos, rtol=0, atol=1e-7):
        raise ValueError("trajectory must start at the measured launch")


class LimbGap(Gap):
    def __init__(self, model, limb):
        self.model = model
        side, part = SUPPORTS[limb].split("_")

        def belongs(name):
            return (
                name.startswith(side + "_o6_")
                if part == "hand"
                else name == side + "_ankle_roll_link"
            )

        self.hand = {
            g
            for g in range(model.ngeom)
            if model.geom_contype[g] and belongs(model.body(model.geom_bodyid[g]).name)
        }
        pairs = [
            (a, b)
            for a in self.hand
            for b in range(model.ngeom)
            if b not in self.hand and collision_pair(model, a, b)
        ]
        self.a, self.b = np.array(pairs).T

    def minimum(self, data):
        rotations = data.geom_xmat.reshape(-1, 3, 3)
        centers = data.geom_xpos + np.einsum(
            "gij,gj->gi", rotations, self.model.geom_aabb[:, :3]
        )
        extent = np.einsum("gij,gj->gi", np.abs(rotations), self.model.geom_aabb[:, 3:])
        return self.measure(data, centers, extent)


def assigned_rungs(support, moving, stage):
    rungs = np.asarray(support).copy()
    if moving >= 0 and not rungs[moving]:
        rungs[moving] = (
            END if stage in ("land", "load", "approach", "close", "hold") else START
        )[moving]
    return rungs


def support_reactions(rows, targets):
    reaction_world, slip = np.zeros((4, 3)), np.zeros(4)
    loaded = np.zeros(4, dtype=bool)
    unintended = []
    for row in rows:
        regs, geoms = row["regions"], row["geoms"]
        if regs.count("environment") != 1:
            if row["normal_force"] >= 1.0:
                unintended.append(geoms)
            continue
        j = 1 - regs.index("environment")
        limb = regs[j]
        if limb not in targets or targets[limb] != geoms[1 - j]:
            if row["normal_force"] >= 1.0:
                unintended.append(geoms)
            continue
        k = SUPPORTS.index(limb)
        reaction_world[k] += (1 if j else -1) * np.array(row["force_on_second_world"])
        if row["normal_force"] >= LOADED_N:
            loaded[k] = True
            slip[k] = max(slip[k], row["slip_m_s"])
    return reaction_world, slip, loaded, unintended


def observe(env, rung_ids):
    rows, _ = contacts(env.model, env.data)
    targets = {
        limb: f"left_ladder_rung_{int(rung):02d}"
        for limb, rung in zip(SUPPORTS, rung_ids)
    }
    env.support_targets = targets
    reaction_world, slip, loaded, unintended = support_reactions(rows, targets)
    grasp = []
    for side in ("left", "right"):
        details = external_hand_contacts(env, rows, side)
        height = env.data.geom(targets[side + "_hand"]).xpos[2]
        grasp.append(hand_state(details, height) == "grasp")
    return (
        {
            "force_world_N": reaction_world,
            "fz": reaction_world[:, 2],
            "loaded": loaded,
            "slip": slip,
            "grasp": np.asarray(grasp),
        },
        unintended,
        rows,
    )


class TransferGates:
    def __init__(self, env):
        self.dt = env.model.opt.timestep
        self.gaps = [LimbGap(env.model, k) for k in range(4)]
        self.initial_digits = {}
        for side in ("left", "right"):
            ids = [
                i
                for i in range(env.model.nu)
                if env.model.actuator(i).name.startswith(side + "_o6_")
            ]
            self.initial_digits[side] = (ids, env.data.actuator_length[ids].copy())
        self.limb = -1
        self.confirmed_s = 0.0
        self.finished = []
        self.events = []
        self.last_phase = None

    def enter_limb(self, moving, obs):
        if moving == self.limb:
            return None
        if self.limb >= 0:
            if self.confirmed_s + 1e-9 < CRITERIA.persistence_s:
                return (
                    "destination load confirmation below 0.5 s: " + SUPPORTS[self.limb]
                )
            self.finished.append(self.limb)
        self.limb, self.confirmed_s = moving, 0.0
        if moving >= 0:
            self.initial_load = abs(obs["fz"][moving])
        return None

    def unload_error(self, env, stage, moving, obs):
        if abs(obs["fz"][moving]) > max(
            LOADED_N, (1 - CRITERIA.unload_reduction) * self.initial_load
        ):
            return "source still loaded before " + stage + ": " + SUPPORTS[moving]
        if stage == "retreat":
            ids, start = self.initial_digits[SUPPORTS[moving].split("_")[0]]
            if not measured_opening(start, env.data.actuator_length[ids]):
                return (
                    "six digit encoders have not verified opening: " + SUPPORTS[moving]
                )
        return None

    def check(self, env, phase, moving, support, obs, wrong, t):
        stage = phase.split("_")[-1]
        stable = obs["loaded"].copy()
        stable[:2] &= obs["grasp"]
        stable[2:] &= obs["fz"][2:] > LOADED_N
        stable &= obs["slip"] < 0.02
        error = anchored_error(stable, support, moving, wrong) or self.enter_limb(
            moving, obs
        )
        if error:
            return error, np.nan
        changing = phase != self.last_phase
        self.last_phase = phase
        if changing:
            self.events.append({"time_s": t, "phase": phase})
        if stage in ("close", "hold", "land", "load") and moving >= 0:
            self.confirmed_s = self.confirmed_s + self.dt if stable[moving] else 0.0
        return self.swing_state(env, stage, moving, changing, obs)

    def swing_state(self, env, stage, moving, changing, obs):
        if changing and stage in ("retreat", "lift"):
            return self.unload_error(env, stage, moving, obs), np.nan
        if stage == "traverse":
            gap = self.gaps[moving].minimum(env.data)
            if gap < CRITERIA.clearance_m or obs["loaded"][moving]:
                return "traverse clearance below 5 mm: " + SUPPORTS[moving], gap
            return None, gap
        return None, np.nan


def anchored_error(stable, support, moving, wrong):
    planted = np.asarray(support) > 0
    if moving >= 0:
        planted[moving] = False
    if np.count_nonzero(planted) != (3 if moving >= 0 else 4):
        return "missing anchored support assignment"
    if wrong:
        return "unintended loaded contact"
    missing = np.flatnonzero(planted & ~stable)
    if len(missing):
        return "anchored support lost or slipped: " + SUPPORTS[missing[0]]
    return None


def failure_receipt(sample, moving, reason, obs, rows, wrong):
    desired = sample["desired_force_world_N"]
    return {
        "time_s": sample["time"],
        "phase": sample["phase"],
        "limb": SUPPORTS[moving] if moving >= 0 else None,
        "reason": reason,
        "fz_N": obs["fz"].tolist(),
        "force_world_N": obs["force_world_N"].tolist(),
        "desired_force_world_N": desired.tolist()
        if np.isfinite(desired).all()
        else None,
        "loaded": obs["loaded"].tolist(),
        "grasp": obs["grasp"].tolist(),
        "slip_m_s": obs["slip"].tolist(),
        "active_contacts": [r["geoms"] for r in rows if r["normal_force"] >= LOADED_N],
        "unintended": wrong,
    }


def native_replay(env, stream, controller, gates):
    model, data = env.model, env.data
    dt = model.opt.timestep
    pelvis = model.body("pelvis").id
    traces = defaultdict(list)
    failure = None
    for i in range(len(stream["time"]) - 1):
        data.ctrl[:] = controller.command(data, i) if controller else stream["ctrl"][i]
        phase, moving = str(stream["phase"][i]), int(stream["moving"][i])
        support = stream["support"][i]
        rungs = assigned_rungs(support, moving, phase.split("_")[-1])
        for j in range(20):
            t = round(i * CONTROL_DT + j * dt, 9)
            q, v = data.qpos.copy(), data.qvel.copy()
            mujoco.mj_step(model, data)
            obs, wrong, rows = observe(env, rungs)
            reason, gap = gates.check(env, phase, moving, support, obs, wrong, t)
            fraction = j / 20
            ref = (1 - fraction) * stream["qpos"][i] + fraction * stream["qpos"][i + 1]
            sample = dict(
                time=t,
                command_index=i,
                phase=phase,
                moving=moving,
                support=support,
                measured_rung=np.where(obs["loaded"], rungs, 0),
                qpos=q,
                qvel=v,
                ctrl=data.ctrl.copy(),
                com=data.subtree_com[pelvis].copy(),
                pelvis_error_m=np.linalg.norm(q[:3] - ref[:3]),
                orientation_error_rad=pelvis_angle(q[3:7], ref[3:7]),
                joint_error_rad=np.max(np.abs(q[7:] - ref[7:])),
                grip_request=stream["grip"][i],
                clearance_m=gap,
                desired_force_world_N=controller.last_forces
                if controller
                else np.full((4, 3), np.nan),
                unintended_count=len(wrong),
                **obs,
            )
            for k, val in sample.items():
                traces[k].append(val)
            if reason:
                failure = failure_receipt(sample, moving, reason, obs, rows, wrong)
                break
        if failure:
            break
        mujoco.mj_forward(model, data)

    return {k: np.asarray(v) for k, v in traces.items()}, failure


def terminal_stance(env, stream, traces, gates, initial_pelvis, initial_com, pitch):
    dt = env.model.opt.timestep
    data = env.data
    n = len(traces["time"])
    window = slice(-round(2 / dt), None)
    dp = traces["qpos"][window, :3].mean(axis=0) - initial_pelvis - pitch
    dc = traces["com"][window].mean(axis=0) - initial_com - pitch
    angle = float(
        pelvis_angle(traces["qpos"][window, 3:7], stream["qpos"][0, 3:7]).max()
    )
    terminal = {
        "pelvis_xyz_error_m": dp.tolist(),
        "com_xyz_error_m": dc.tolist(),
        "max_orientation_error_rad": angle,
        "terminal_qvel": data.qvel.tolist(),
    }
    checks = (
        n >= 2 / dt,
        np.all(traces["phase"][window] == "final_hold"),
        np.all(traces["measured_rung"][window] == END),
        traces["grasp"][window].all(),
        len(gates.finished) == 4,
        set(gates.finished) == set(range(4)),
        np.linalg.norm(dp) <= 0.02,
        np.linalg.norm(dc) <= 0.02,
        angle <= np.deg2rad(5),
    )
    failure = None
    if not all(checks):
        failure = {
            "time_s": float(n * dt),
            "phase": "terminal",
            "reason": "four transfers and two-second terminal stance",
        }
    return terminal, failure


def load_stream(archive, trajectory):
    if trajectory is None:
        return baseline_hold(archive)
    fields = ("time", "qpos", "qvel", "ctrl", "phase", "moving", "support", "grip")
    with np.load(trajectory, allow_pickle=False) as saved:
        return {key: saved[key] for key in fields}


def run(scene, archive, out, trajectory, *, feedback=False):
    env, launch_error = prepare(scene, archive)
    model, data = env.model, env.data
    baseline = trajectory is None
    stream = load_stream(archive, trajectory)
    validate(stream, env)
    controller = None
    if feedback:
        from teleopit.sim.g1_o6_support.ascent_servos import AscentServos

        controller = AscentServos(model, data, stream)
    gates = TransferGates(env)
    dt = model.opt.timestep
    initial_pelvis = data.qpos[:3].copy()
    pelvis = model.body("pelvis").id
    initial_com = data.subtree_com[pelvis].copy()
    pitch = (
        data.geom("left_ladder_rung_08").xpos - data.geom("left_ladder_rung_07").xpos
    )
    traces, failure = native_replay(env, stream, controller, gates)
    n = len(traces["time"])
    terminal = None
    if not baseline and failure is None:
        terminal, failure = terminal_stance(
            env, stream, traces, gates, initial_pelvis, initial_com, pitch
        )
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "physics.npz", **traces)
    result = {
        "verdict": "PASS" if failure is None else "FAIL",
        "mode": "baseline_hold" if baseline else "ascent",
        "controller": "wrench_feedback" if feedback else "archived_commands",
        "duration_s": float(n * dt),
        "preparation_s": 7.0,
        "native_dt_s": dt,
        "control_dt_s": CONTROL_DT,
        "launch_qpos_error_rad_or_m": launch_error,
        "completed_transfers": [SUPPORTS[i] for i in gates.finished],
        "first_failure": failure,
        "events": gates.events,
        "terminal": terminal,
        "max_pelvis_tracking_error_m": float(traces["pelvis_error_m"].max()),
        "max_joint_tracking_error_rad": float(traces["joint_error_rad"].max()),
        "min_fz_N": traces["fz"].min(axis=0).tolist(),
        "max_fz_N": traces["fz"].max(axis=0).tolist(),
    }
    (out / "physics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--baseline-hold", action="store_true")
    group.add_argument("--trajectory", type=Path)
    parser.add_argument("--archive", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--scene", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--feedback",
        action="store_true",
        help="apply 20 ms native servo feedback to the reference",
    )
    args = parser.parse_args()
    if args.feedback and args.baseline_hold:
        parser.error("the baseline fixture replays its recorded commands")
    result = run(
        args.scene, args.archive, args.out, args.trajectory, feedback=args.feedback
    )
    print(json.dumps(result))
    return int(result["verdict"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
