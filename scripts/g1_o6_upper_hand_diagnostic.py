"""Replay the independently seeded upper-feet hand experiment at native 1 ms resolution."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from scripts.g1_o6_ascent_native_record import DiagnosticGates
from scripts.g1_o6_ascent_physics import assigned_rungs, observe, prepare
from teleopit.sim.g1_o6_support.ascent_launch import DEFAULT_FIXTURE
from teleopit.sim.g1_o6_support.ascent_native_audit import (
    AssistanceAudit,
    ContactReader,
)
from teleopit.sim.g1_o6_support.ladder_campaign import file_hash
from teleopit.sim.g1_o6_support.regrasp_measure import SUPPORTS

DIAGNOSTIC = DEFAULT_FIXTURE.parent / "upper_hand_diagnostic" / "commands.npz"


def intervals(valid):
    """Half-open intervals of consecutive 1 ms observations."""
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2)]


def longest(valid):
    each = intervals(valid)
    if not each:
        return None
    a, b = max(each, key=lambda v: v[1] - v[0])
    return {
        "begin_s": a * 0.001,
        "end_s_exclusive": b * 0.001,
        "duration_s": (b - a) * 0.001,
    }


def first_fault(good, phase, indices):
    bad = np.flatnonzero(~good & indices)
    if not len(bad):
        return None
    i = int(bad[0])
    return {"time_s": i * 0.001, "phase": str(phase[i])}


def summarize(trial, stable, fz, digits, slip, wrong):
    n = len(stable)
    support = np.repeat(trial["support"], 20, axis=0)
    expected = np.maximum(0, support - np.array([7, 7, 2, 2]))
    actual = np.take_along_axis(stable, expected[:, :, None], axis=2)[:, :, 0]
    good = np.all(actual | (support == 0), axis=1) & ~wrong
    phase = np.repeat(trial["phase"], 20)
    planted = stable[:, 2:, 1].all(axis=1) & ~wrong
    final = stable[:, :, 1].all(axis=1) & ~wrong
    terminal = fz[-2000:, :, 1]
    return {
        "experiment": "independently initialized upper-feet controller diagnostic",
        "seed": "both feet on rung 3 and hands on rung 7, cross40_upper_20ms at reference time 6.0 s",
        "duration_s": n * 0.001,
        "support_order": list(SUPPORTS),
        "first_required_support_or_contact_failure": first_fault(
            good, phase, np.ones(n, dtype=bool)
        ),
        "first_failure_from_hand_release": first_fault(
            good, phase, phase != "upper_seed_settle"
        ),
        "every_required_anchor_valid": bool(good.all()),
        "samples_with_unintended_load": int(wrong.sum()),
        "phase_anchor_audit": {
            str(p): {
                "samples": int((phase == p).sum()),
                "valid_samples": int(good[phase == p].sum()),
            }
            for p in dict.fromkeys(phase)
        },
        "longest_RH8_with_both_feet3": longest(stable[:, 1, 1] & planted),
        "longest_LH7_RH8_with_both_feet3": longest(
            stable[:, 0, 0] & stable[:, 1, 1] & planted
        ),
        "longest_LH8_RH8_with_both_feet3": longest(final),
        "terminal_two_seconds": {
            "samples": len(terminal),
            "all_destination_supports_at_every_ms": bool(final[-2000:].all()),
            "fz_min_N": terminal.min(axis=0).tolist(),
            "fz_mean_N": terminal.mean(axis=0).tolist(),
            "fz_max_N": terminal.max(axis=0).tolist(),
            "fz_last_N": terminal[-1].tolist(),
            "slip_max_m_s": slip[-2000:, :, 1].max(axis=0).tolist(),
            "minimum_digit_normal_N": digits[-2000:, :, 1].min(axis=0).tolist(),
        },
    }


class FinalHandAudit:
    """Apply the production gate to each native sample from left-hand release."""

    def __init__(self):
        self.runner = None
        self.start_ms = None
        self.gaps = []

    def enter(self, env, phase, support, index):
        self.phase = str(phase)
        self.moving = 0 if self.phase.startswith("left_hand_") else -1
        if self.runner is None and self.moving == 0:
            self.runner = DiagnosticGates(env)
            self.start_ms = index * 20
        self.support = support
        self.rungs = assigned_rungs(support, self.moving, self.phase.split("_")[-1])

    def sample(self, env, t):
        if self.runner is None:
            return
        obs, wrong, _ = observe(env, self.rungs)
        _, gap = self.runner.check(
            env, self.phase, self.moving, self.support, obs, wrong, t
        )
        if np.isfinite(gap):
            self.gaps.append(gap)

    def result(self, measures):
        previous = slice(self.start_ms - 500, self.start_ms)
        mixed = measures["stable"][previous, np.arange(4), [0, 1, 1, 1]]
        valid = mixed.all(axis=1) & ~measures["wrong"][previous]
        return {
            "from_s": self.start_ms * 0.001,
            "preceding_mixed_stance_valid_samples_out_of_500": int(valid.sum()),
            "invalid_native_samples": self.runner.failed_samples,
            "first_failure": self.runner.first_failure,
            "completed": self.runner.gates.finished == [0],
            "minimum_traverse_clearance_m": float(min(self.gaps)),
            "phase_events": self.runner.gates.events,
        }


def initialize_upper(trial):
    env, _ = prepare(None, DEFAULT_FIXTURE)
    model = env.model
    addr = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    preload = env.data.ctrl - env.data.qpos[addr]
    env.data = mujoco.MjData(model)
    env.data.qpos[:] = trial["recorded_qpos"][0]
    env.data.ctrl[:] = env.data.qpos[addr] + preload
    mujoco.mj_forward(model, env.data)
    return env


def measurements(trial, controls, monitor):
    env = initialize_upper(trial)
    model, data = env.model, env.data
    contact = ContactReader(model)
    assist = AssistanceAudit(model)
    stable, fz, digits, slip, wrong = [], [], [], [], []
    error = 0.0
    for i, (command, reference) in enumerate(
        zip(controls, trial["recorded_qpos"], strict=True)
    ):
        if monitor:
            monitor.enter(env, trial["phase"][i], trial["support"][i], i)
        else:
            error = max(error, float(np.max(abs(data.qpos - reference))))
        data.ctrl[:] = command
        for j in range(20):
            assist.step(data)
            if monitor:
                monitor.sample(env, (i * 20 + j) * 0.001)
            measured = contact.read(data)
            stable.append(measured["stable"])
            fz.append(measured["force"][:, :, 2])
            digits.append(measured["digit_force"])
            slip.append(measured["slip"])
            wrong.append(bool(measured["wrong"]))
        mujoco.mj_forward(model, data)
    measures = {
        k: np.array(v)
        for k, v in zip(
            ("stable", "fz", "digits", "slip", "wrong"),
            (stable, fz, digits, slip, wrong),
            strict=True,
        )
    }
    return measures, assist.result(), error


def replay(path, out, last_hand_commands=None):
    with np.load(path, allow_pickle=False) as f:
        trial = dict(f)
    controls = trial["ctrl"]
    monitor = None
    if last_hand_commands:
        with np.load(last_hand_commands, allow_pickle=False) as f:
            controls = f["ctrl"]
        monitor = FinalHandAudit()
    measures, assistance, error = measurements(trial, controls, monitor)
    result = summarize(trial, **measures)
    if monitor:
        result["last_hand_transfer"] = monitor.result(measures)
        result["elevated_seed_fixture_sha256"] = file_hash(path)
    assistance["method"] = (
        "The audit covers the interval from the independent upper-feet initialization. "
        "External force arrays were sampled before and after each native step and active "
        "equality rows checked against the ten compiled O6 digit couplings."
    )
    result.update(
        commands_sha256=file_hash(last_hand_commands or path),
        launch_fixture_sha256=file_hash(DEFAULT_FIXTURE),
        max_recorded_qpos_error=None if monitor else error,
        assistance=assistance,
    )
    out.mkdir(exist_ok=True, parents=True)
    (out / "receipt.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    np.savez_compressed(
        out / "measurements.npz",
        time=np.arange(len(measures["stable"])) * 0.001,
        **measures,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commands", type=Path, default=DIAGNOSTIC)
    parser.add_argument(
        "--last-hand-commands",
        type=Path,
        help="Replay an alternate command array against the same elevated seed and phase schedule.",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = replay(args.commands, args.out, args.last_hand_commands)
    print(json.dumps(result["terminal_two_seconds"], indent=2))


if __name__ == "__main__":
    main()
