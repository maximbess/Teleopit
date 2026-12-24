#!/usr/bin/env python3
"""Physical OPEN/GRIP trials from the native G6 demonstration stance.

The body follows the archived ascent commands. Each hand is opened, cleared,
reacquired and loaded through persistent grip requests and the fitted six-servo
profiles. Welds and external support are absent from the archived model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import mujoco
import numpy as np

from scripts.g1_o6_ascent_physics import LimbGap, load_stream, observe
from scripts.g6_replay_ascent import prepare_with_archive_launch
from teleopit.sim.g1_o6_support.ascent_launch import DEFAULT_FIXTURE
from teleopit.sim.g1_o6_support.grip_control import PersistentGrip
from teleopit.sim.g1_o6_support.guards import CRITERIA, measured_opening
from teleopit.sim.g1_o6_support.hand_profiles import (
    CLOSE_REQUEST,
    DEFAULT_COMMANDS,
    FINGER_SLICES,
    HOLD_REQUEST,
    OPEN_REQUEST,
    SIDES,
    fit_hand_profiles,
)
from teleopit.sim.g1_o6_support.regrasp_measure import SUPPORTS

ROOT = Path(__file__).resolve().parents[1]
CONTROL_DT = 0.02
HOLD_S = 2.0
LOAD_S = 1.0


def _hand_clearance(env, side: str) -> float:
    limb = 0 if side == "left" else 1
    return float(LimbGap(env.model, limb).minimum(env.data))


def _finger_qpos(model, data, side: str) -> np.ndarray:
    values = []
    for name in (
        f"{side}_o6_{'lh' if side == 'left' else 'rh'}_thumb_cmc_pitch",
        f"{side}_o6_{'lh' if side == 'left' else 'rh'}_thumb_cmc_yaw",
        f"{side}_o6_{'lh' if side == 'left' else 'rh'}_index_mcp_pitch",
        f"{side}_o6_{'lh' if side == 'left' else 'rh'}_middle_mcp_pitch",
        f"{side}_o6_{'lh' if side == 'left' else 'rh'}_ring_mcp_pitch",
        f"{side}_o6_{'lh' if side == 'left' else 'rh'}_pinky_mcp_pitch",
    ):
        joint = model.joint(name)
        values.append(float(data.qpos[joint.qposadr[0]]))
    return np.asarray(values)


def _measure(env, rungs) -> dict:
    obs, unintended, rows = observe(env, rungs)
    ground = any(
        "environment" in row["regions"]
        and any(body == "pelvis" or body.endswith("_link") for body in row["bodies"])
        and "ladder" not in "".join(row["geoms"])
        and row["normal_force"] >= 1.0
        and any(geom in ("floor", "ground", "terrain") or "floor" in geom for geom in row["geoms"])
        for row in rows
    )
    # Native G6 floor geom is unnamed in some compiles; treat any environment
    # contact that is not a ladder geom as ground.
    if not ground:
        ground = any(
            "environment" in row["regions"]
            and not any("ladder" in geom for geom in row["geoms"])
            and row["normal_force"] >= 1.0
            for row in rows
        )
    return {
        "grasp": obs["grasp"].astype(bool).tolist(),
        "loaded": obs["loaded"].astype(bool).tolist(),
        "fz": obs["fz"].tolist(),
        "slip": obs["slip"].tolist(),
        "unintended": len(unintended),
        "ground": bool(ground),
        "clearance_m": {side: _hand_clearance(env, side) for side in SIDES},
        "fingers": {side: _finger_qpos(env.model, env.data, side).tolist() for side in SIDES},
    }


def _step_hold(env, ctrl, steps: int) -> None:
    env.data.ctrl[:] = ctrl
    for _ in range(steps):
        mujoco.mj_step(env.model, env.data, nstep=20)
        mujoco.mj_forward(env.model, env.data)


def _phase_bounds(stream) -> dict[str, tuple[int, int]]:
    phase = stream["phase"]
    bounds = {}
    start = 0
    for index in range(1, len(phase) + 1):
        if index == len(phase) or phase[index] != phase[start]:
            bounds[str(phase[start])] = (start, index)
            start = index
    return bounds


def run_trial(commands: Path, out: Path) -> dict:
    profiles = fit_hand_profiles(commands)
    stream = load_stream(DEFAULT_FIXTURE, commands)
    bounds = _phase_bounds(stream)
    grip = PersistentGrip(profiles)
    launch_rungs = np.array([7, 7, 2, 2])

    env, residual = prepare_with_archive_launch()
    launch_ctrl = env.data.ctrl.copy()
    hold_steps = int(round(HOLD_S / CONTROL_DT))
    _step_hold(env, launch_ctrl, hold_steps)
    hold = _measure(env, launch_rungs)
    hold_ok = (
        all(hold["grasp"])
        and all(hold["loaded"])
        and not hold["ground"]
        and hold["unintended"] == 0
    )

    def replay_until(end: int):
        env, launch_residual = prepare_with_archive_launch()
        for index in range(end):
            env.data.ctrl[:] = stream["ctrl"][index]
            mujoco.mj_step(env.model, env.data, nstep=20)
            mujoco.mj_forward(env.model, env.data)
        return env, launch_residual

    env, residual = replay_until(bounds["right_hand_unload"][0])
    transfer_rungs = np.array([7, 7, 3, 3])
    stance = _measure(env, transfer_rungs)

    def snapshot(env):
        saved = mujoco.MjData(env.model)
        mujoco.mj_copyData(saved, env.model, env.data)
        return (
            saved,
            dict(grip.request),
            dict(grip.frozen),
            dict(grip.mode),
            dict(grip.progress),
            {side: values.copy() for side, values in grip.finger_ctrl.items()},
        )

    def restore(env, saved) -> None:
        data, request, frozen, mode, progress, fingers = saved
        mujoco.mj_copyData(env.data, env.model, data)
        grip.request.update(request)
        grip.frozen.update(frozen)
        grip.mode.update(mode)
        grip.progress.update(progress)
        grip.finger_ctrl = {side: values.copy() for side, values in fingers.items()}

    hands = {}
    for side, moving in (("right", 1), ("left", 0)):
        other = 1 - moving
        start_phase = f"{side}_hand_unload"
        env, residual = replay_until(bounds[start_phase][0])
        grip = PersistentGrip(profiles)
        grip.sync(env.data.ctrl)
        cursor = bounds[start_phase][0]
        result = {"side": side, "stages": {}}
        start_fingers = _finger_qpos(env.model, env.data, side)
        source_rungs = transfer_rungs if side == "right" else np.array([7, 8, 3, 3])
        dest = np.array([7, 8, 3, 3]) if side == "right" else np.array([8, 8, 3, 3])

        def play(request, rungs, until, *, approach=False):
            nonlocal cursor
            samples = []
            if approach:
                grip.begin_approach(side)
            else:
                grip.set_request(side, request)
            grip.set_request(SIDES[other], HOLD_REQUEST)
            while cursor < until:
                phase = str(stream["phase"][cursor])
                if phase.endswith("approach") and grip.mode[side] != "approach":
                    grip.begin_approach(side)
                elif phase.endswith("close") and grip.mode[side] != "close":
                    grip.set_request(side, CLOSE_REQUEST)
                elif phase.endswith(("release", "retreat", "traverse")):
                    grip.set_request(side, OPEN_REQUEST)
                body = stream["ctrl"][cursor].copy()
                command = grip.apply(body, CONTROL_DT)
                env.data.ctrl[:] = command
                mujoco.mj_step(env.model, env.data, nstep=20)
                mujoco.mj_forward(env.model, env.data)
                samples.append(_measure(env, rungs))
                cursor += 1
            return samples

        held_unload = play(HOLD_REQUEST, source_rungs, bounds[f"{side}_hand_unload"][1])
        opened = play(OPEN_REQUEST, source_rungs, bounds[f"{side}_hand_release"][1])
        open_meas = opened[-1]
        open_ok = bool(
            measured_opening(start_fingers, np.asarray(open_meas["fingers"][side]))
            and not open_meas["grasp"][moving]
            and held_unload[-1]["loaded"][other]
            and not held_unload[-1]["ground"]
        )
        result["stages"]["open"] = {"ok": open_ok, "measure": open_meas}

        retreated = play(OPEN_REQUEST, source_rungs, bounds[f"{side}_hand_retreat"][1])
        retreat_meas = retreated[-1]
        retreat_ok = (
            retreat_meas["clearance_m"][side] >= CRITERIA.clearance_m
            and not retreat_meas["loaded"][moving]
            and retreat_meas["loaded"][other]
            and not retreat_meas["ground"]
        )
        result["stages"]["clearance"] = {"ok": bool(retreat_ok), "measure": retreat_meas}

        saved = snapshot(env)
        grip.set_request(side, CLOSE_REQUEST)
        air_ctrl = env.data.ctrl.copy()
        air_samples = []
        for _ in range(10):
            env.data.ctrl[:] = grip.apply(air_ctrl, CONTROL_DT)
            mujoco.mj_step(env.model, env.data, nstep=20)
            mujoco.mj_forward(env.model, env.data)
            air_samples.append(_measure(env, source_rungs))
        air_meas = air_samples[-1]
        result["stages"]["closed_in_air"] = {
            "ok": bool(not air_meas["grasp"][moving]),
            "measure": air_meas,
        }
        restore(env, saved)

        play(OPEN_REQUEST, dest, bounds[f"{side}_hand_traverse"][1])
        play(OPEN_REQUEST, dest, bounds[f"{side}_hand_approach"][1], approach=True)
        closed = play(CLOSE_REQUEST, dest, bounds[f"{side}_hand_close"][1])
        close_meas = closed[-1]
        capture_ok = bool(close_meas["grasp"][moving] and close_meas["loaded"][moving])
        result["stages"]["capture"] = {"ok": capture_ok, "measure": close_meas}

        grip.set_request(side, HOLD_REQUEST)
        loaded = []
        hold_ctrl = env.data.ctrl.copy()
        for _ in range(int(round(LOAD_S / CONTROL_DT))):
            env.data.ctrl[:] = grip.apply(hold_ctrl, CONTROL_DT)
            mujoco.mj_step(env.model, env.data, nstep=20)
            mujoco.mj_forward(env.model, env.data)
            loaded.append(_measure(env, dest))
        load_meas = loaded[-1]
        load_ok = bool(
            load_meas["grasp"][moving]
            and load_meas["loaded"][moving]
            and load_meas["loaded"][other]
            and not load_meas["ground"]
        )
        result["stages"]["load_transfer"] = {"ok": load_ok, "measure": load_meas}

        released = []
        grip.set_request(side, OPEN_REQUEST)
        release_ctrl = env.data.ctrl.copy()
        start_release = _finger_qpos(env.model, env.data, side)
        for _ in range(int(round(3.0 / CONTROL_DT))):
            env.data.ctrl[:] = grip.apply(release_ctrl, CONTROL_DT)
            mujoco.mj_step(env.model, env.data, nstep=20)
            mujoco.mj_forward(env.model, env.data)
            released.append(_measure(env, dest))
        release_meas = released[-1]
        release_ok = bool(
            measured_opening(start_release, np.asarray(release_meas["fingers"][side]))
            and not release_meas["grasp"][moving]
        )
        result["stages"]["release"] = {"ok": release_ok, "measure": release_meas}
        result["passed"] = all(stage["ok"] for stage in result["stages"].values())
        hands[side] = result

    report = {
        "preparation_residual": residual,
        "profiles": {
            side: {
                key: value
                for key, value in hand.items()
                if key not in {"close_traj", "open_traj", "approach_traj"}
            }
            for side, hand in profiles["hands"].items()
        },
        "hold": {"ok": bool(hold_ok), "measure": hold},
        "transfer_stance": stance,
        "hands": hands,
        "passed": bool(hold_ok and all(hand["passed"] for hand in hands.values())),
        "support_order": list(SUPPORTS),
        "welds": int(np.count_nonzero(env.model.eq_type == mujoco.mjtEq.mjEQ_WELD)),
        "joint_couplings": int(np.count_nonzero(env.model.eq_type == mujoco.mjtEq.mjEQ_JOINT)),
        "nq": int(env.model.nq),
        "nu": int(env.model.nu),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "grip_trial.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "hand_profiles.json").write_text(json.dumps(profiles, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commands", type=Path, default=DEFAULT_COMMANDS)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/g1_o6/grip_trial")
    args = parser.parse_args()
    report = run_trial(args.commands, args.out)
    summary = {
        "passed": report["passed"],
        "hold": report["hold"]["ok"],
        "hands": {
            side: {
                "passed": hand["passed"],
                "stages": {name: stage["ok"] for name, stage in hand["stages"].items()},
            }
            for side, hand in report["hands"].items()
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
