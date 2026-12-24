#!/usr/bin/env python3
"""Replay the archived G6 ascent from the published launch fixture.

Default to continuous physics through preparation and ascent. Use
--archive-launch only for diagnostic comparisons to the saved launch.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from scripts.g1_o6_ascent_native_record import DiagnosticGates
from scripts.g1_o6_ascent_physics import (
    load_stream,
    native_replay,
    terminal_stance,
    validate,
)
from teleopit.sim.g1_o6_support.ascent_launch import (
    DEFAULT_FIXTURE,
    fixture,
    load_launch_model,
)
from teleopit.sim.g1_o6_support.ladder_campaign import file_hash
from teleopit.sim.g1_o6_support.regrasp_balance import StanceServos
from teleopit.sim.g1_o6_support.regrasp_measure import SUPPORTS

ROOT = Path(__file__).resolve().parents[1]
COMMANDS = ROOT / "docs/g1_o6/one_rung_ascent/hand_loads/ascent_commands.npz"
ARCHIVE = ROOT / "docs/g1_o6/one_rung_ascent/hand_loads/ascent_verification.json"
# Documented ARM residual after the archived 7 s preparation. Not a relaxed
# success gate for the ascent itself.
PREP_QPOS_ATOL = 5e-5
PREP_QVEL_ATOL = 5e-3


def prepare_with_archive_launch(*, restore=True):
    source = fixture()
    model = load_launch_model()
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
    residual = {
        "qpos": float(np.max(np.abs(data.qpos - source["launch_qpos"]))),
        "qvel": float(np.max(np.abs(data.qvel - source["launch_qvel"]))),
        "ctrl": float(np.max(np.abs(data.ctrl - source["launch_ctrl"]))),
    }
    if restore:
        data.qpos[:] = source["launch_qpos"]
        data.qvel[:] = source["launch_qvel"]
        data.ctrl[:] = source["launch_ctrl"]
        mujoco.mj_forward(model, data)
    env = SimpleNamespace(model=model, data=data, support_targets={})
    return env, residual


def _mean_terminal_fz(traces, window=2000):
    fz = np.asarray(traces["fz"])
    if len(fz) < window:
        return None
    return fz[-window:].mean(axis=0).tolist()


def replay(commands: Path, out: Path, *, archive_launch=False) -> dict:
    commands = Path(commands)
    out = Path(out)
    env, residual = prepare_with_archive_launch(restore=archive_launch)
    initial_pelvis = env.data.qpos[:3].copy()
    initial_com = env.data.subtree_com[env.model.body("pelvis").id].copy()
    stream = load_stream(DEFAULT_FIXTURE, commands)
    # Validate command provenance against the archive and score host drift separately.
    reference = SimpleNamespace(model=env.model, data=SimpleNamespace(qpos=fixture()["launch_qpos"]))
    validate(stream, reference)
    launch_matches = bool(np.allclose(stream["qpos"][0], env.data.qpos, rtol=0, atol=1e-7))
    # TransferGates abort on a one-sample contact flicker. DiagnosticGates keep
    # the inner gate bookkeeping and continue so the full 59.52 s can be scored.
    gates = DiagnosticGates(env)
    traces, _ = native_replay(env, stream, None, gates)
    dt = env.model.opt.timestep
    n = len(traces["time"])
    terminal = None
    failure = None
    if n:
        pitch = (
            env.data.geom("left_ladder_rung_08").xpos
            - env.data.geom("left_ladder_rung_07").xpos
        )
        terminal, failure = terminal_stance(
            env, stream, traces, gates.gates, initial_pelvis, initial_com, pitch
        )
    archive = json.loads(ARCHIVE.read_text())
    measured_fz = _mean_terminal_fz(traces)
    archive_fz = archive["terminal"]["mean_fz_N"]
    command_qpos = stream["qpos"]
    replay_qpos = np.asarray(traces["qpos"])
    # Command rows are 20 ms apart; native samples are 1 ms and store the
    # pre-step state, matching native_replay.
    stride = int(round(0.02 / dt))
    aligned = replay_qpos[::stride][: len(command_qpos)]
    qpos_err = (
        float(np.max(np.abs(aligned - command_qpos[: len(aligned)])))
        if len(aligned)
        else None
    )
    result = {
        "launch_matches_reference": launch_matches,
        "transfer_gates_passed": bool(n and not gates.failed_samples and not failure
                                      and len(gates.gates.finished) == 4),
        "commands": str(commands),
        "command_sha256": file_hash(commands),
        "scene_sha256": str(fixture()["scene_sha256"]),
        "launch_fixture_sha256": file_hash(DEFAULT_FIXTURE),
        "preparation_residual": residual,
        "preparation_within_arm_band": residual["qpos"] <= PREP_QPOS_ATOL
        and residual["qvel"] <= PREP_QVEL_ATOL,
        "started_from": "archived_launch_qpos_qvel_ctrl" if archive_launch else "continuous_preparation",
        "samples": n,
        "duration_s": float(n * dt),
        "completed_transfers": list(gates.gates.finished),
        "transfer_events": gates.gates.events,
        "first_runner_failure": gates.first_failure,
        "failed_runner_samples": gates.failed_samples,
        "final_two_second_grasp_fraction": (
            None
            if n < 2000
            else float(np.mean(np.asarray(traces["grasp"])[-2000:].all(axis=1)))
        ),
        "replay_failure": failure,
        "terminal": terminal,
        "terminal_mean_fz_N": measured_fz,
        "archive_terminal_mean_fz_N": archive_fz,
        "terminal_fz_abs_err_N": (
            None
            if measured_fz is None
            else [abs(a - b) for a, b in zip(measured_fz, archive_fz)]
        ),
        "command_rate_qpos_absmax": qpos_err,
        "support_order": list(SUPPORTS),
        "archive_verdict": archive["verdict"],
        "archive_duration_s": archive["duration_s"],
    }
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "physics.npz", **traces)
    (out / "baseline.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commands", type=Path, default=COMMANDS)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/g1_o6/hand_load_ascent")
    parser.add_argument("--archive-launch", action="store_true")
    args = parser.parse_args()
    result = replay(args.commands, args.out, archive_launch=args.archive_launch)
    print(json.dumps({k: result[k] for k in (
        "transfer_gates_passed",
        "duration_s",
        "preparation_residual",
        "preparation_within_arm_band",
        "completed_transfers",
        "first_runner_failure",
        "failed_runner_samples",
        "final_two_second_grasp_fraction",
        "replay_failure",
        "terminal_mean_fz_N",
        "terminal_fz_abs_err_N",
        "command_rate_qpos_absmax",
    )}, indent=2))


if __name__ == "__main__":
    main()
