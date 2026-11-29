"""Replay the ten-second floating right-foot transfer from the recorded G6 launch."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.g1_o6_ascent_physics import (
    TransferGates,
    load_stream,
    native_replay,
    observe,
    prepare,
    validate,
)
from teleopit.sim.g1_o6_support.ascent_launch import DEFAULT_FIXTURE
from teleopit.sim.g1_o6_support.ladder_campaign import file_hash

FIXTURE = Path("docs/g1_o6/one_rung_ascent/right_foot_transfer/commands.npz")


def verify(commands):
    env, _ = prepare(None, DEFAULT_FIXTURE)
    stream = load_stream(DEFAULT_FIXTURE, commands)
    validate(stream, env)
    gates = TransferGates(env)
    traces, failure = native_replay(env, stream, None, gates)
    observed = observe(env, [7, 7, 2, 3])[0]
    confirmation = gates.confirmed_s
    if failure is None:
        failure = gates.enter_limb(2, observed)
    passed = failure is None and gates.finished == [3]
    result = {
        "transfer": "right_foot",
        "source_rung": 2,
        "destination_rung": 3,
        "verdict": "PASS" if passed else "FAIL",
        "first_failure": failure,
        "duration_s": len(traces["time"]) * env.model.opt.timestep,
        "native_step_s": env.model.opt.timestep,
        "control_step_s": float(stream["time"][1] - stream["time"][0]),
        "traverse_minimum_clearance_m": float(np.nanmin(traces["clearance_m"])),
        "destination_continuous_support_s": round(confirmation, 9),
        "maximum_anchored_slip_m_s": float(traces["slip"][:, :3].max()),
        "final_world_Fz_N": traces["fz"][-1].tolist(),
        "unintended_loaded_contact_steps": int(
            np.count_nonzero(traces["unintended_count"])
        ),
        "anchored_grasp_failure_steps": int(np.sum(~traces["grasp"].all(axis=1))),
        "verified_native_steps": len(traces["time"]),
        "command_sha256": file_hash(commands),
        "phase_start_s": {event["phase"]: event["time_s"] for event in gates.events},
    }
    return result, traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commands", type=Path, default=FIXTURE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result, traces = verify(args.commands)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "physics.npz", **traces)
    receipt = json.dumps(result, indent=2)
    (args.out / "transfer.json").write_text(receipt + "\n", encoding="utf-8")
    print(receipt)
    return int(result["verdict"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
