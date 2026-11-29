"""Record a complete physical diagnostic replay, retaining the first runner failure."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.g1_o6_ascent_physics import (
    DEFAULT_FIXTURE,
    TransferGates,
    load_stream,
    native_replay,
    prepare,
    validate,
)
from teleopit.sim.g1_o6_support.ladder_campaign import file_hash


class DiagnosticGates:
    """Preserve physical gate observations while collecting subsequent telemetry."""

    def __init__(self, env):
        self.gates = TransferGates(env)
        self.first_failure = None
        self.failed_samples = 0

    def check(self, env, phase, moving, support, obs, wrong, t):
        reason, gap = self.gates.check(env, phase, moving, support, obs, wrong, t)
        if reason:
            self.failed_samples += 1
            if self.first_failure is None:
                self.first_failure = {"time_s": t, "phase": phase, "reason": reason}
        return None, gap


def record(commands, out):
    commands, out = Path(commands), Path(out)
    stream = load_stream(DEFAULT_FIXTURE, commands)
    env, errors = prepare(None, DEFAULT_FIXTURE)
    validate(stream, env)
    gates = DiagnosticGates(env)
    traces, _ = native_replay(env, stream, None, gates)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "physics.npz", **traces)
    result = {
        "mode": "diagnostic_continuation",
        "command_sha256": file_hash(commands),
        "recording_sha256": file_hash(out / "physics.npz"),
        "launch_errors": errors,
        "samples": len(traces["time"]),
        "first_runner_failure": gates.first_failure,
        "failed_runner_samples": gates.failed_samples,
    }
    (out / "recording.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("commands", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(record(args.commands, args.out)))


if __name__ == "__main__":
    main()
