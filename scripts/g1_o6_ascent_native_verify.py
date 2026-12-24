"""Verify a recorded G6 physical ascent by independently integrating its controls."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import mujoco
import numpy as np

from scripts.g1_o6_ascent_physics import CONTROL_DT, LimbGap
from teleopit.sim.g1_o6.holding import COMMAND_RATE_RAD_S
from teleopit.sim.g1_o6_support.ascent_launch import (
    DEFAULT_FIXTURE,
    fixture,
    load_launch_model,
)
from teleopit.sim.g1_o6_support.ascent_native_audit import (
    DT,
    END,
    START,
    AssistanceAudit,
    ContactReader,
)
from teleopit.sim.g1_o6_support.guards import CRITERIA, measured_opening
from teleopit.sim.g1_o6_support.ladder_campaign import file_hash
from teleopit.sim.g1_o6_support.pose_contacts import FINGERS, LOADED_N
from teleopit.sim.g1_o6_support.regrasp_balance import StanceServos
from teleopit.sim.g1_o6_support.regrasp_measure import SUPPORTS, pelvis_angle


def load_recording(run):
    with np.load(run / "physics.npz", allow_pickle=False) as source:
        a = dict(source)
    n = len(a["time"])
    shapes = {
        "time": (),
        "qpos": (58,),
        "qvel": (57,),
        "ctrl": (41,),
        "moving": (),
        "phase": (),
        "support": (4,),
        "fz": (4,),
        "grasp": (2,),
        "slip": (4,),
        "measured_rung": (4,),
    }
    for key, shape in shapes.items():
        if a[key].shape != (n, *shape):
            raise ValueError(f"Invalid native trace shape for {key}")
        if key != "phase" and not np.isfinite(a[key]).all():
            raise ValueError(f"Nonfinite {key}")
    validate_native_clock(a, n)
    return a


def validate_native_clock(a, n):
    if not n or not np.allclose(a["time"], np.arange(n) * DT, rtol=0, atol=1e-9):
        raise ValueError(
            "Native state and measurements must share a contiguous 1 ms clock"
        )
    if not np.isin(a["moving"], [-1, 0, 1, 2, 3]).all():
        raise ValueError("Unknown moving limb")
    if "native_forward_after" in a and (
        a["native_forward_after"].shape != (n,)
        or a["native_forward_after"].dtype != bool
    ):
        raise ValueError(
            "native_forward_after must contain one boolean per native interval"
        )


def prepare():
    source = fixture()
    model = load_launch_model()
    d = mujoco.MjData(model)
    d.qpos[:], d.qvel[:], d.ctrl[:] = (
        source["initial_" + key] for key in ("qpos", "qvel", "ctrl")
    )
    mujoco.mj_forward(model, d)
    audit = AssistanceAudit(model)
    ids = source["stance_ids"]
    servos = StanceServos(
        model, ids, d.actuator_length[ids], d.ctrl[ids], source["gain_ratio"]
    )
    for ctrl in source["preparation_ctrl"]:
        servos.target(d.time)
        d.ctrl[:] = ctrl
        for _ in range(20):
            audit.step(d)
        mujoco.mj_forward(model, d)
    errors = {
        key: float(np.max(abs(getattr(d, key) - source["launch_" + key])))
        for key in ("qpos", "qvel", "ctrl")
    }
    return model, d, audit, errors


class Verdict:
    def __init__(self, clock):
        self.clock = clock
        self.failures = {}

    def fail(self, code, i, limb, **detail):
        time = (
            float(self.clock[i]) if i < len(self.clock) else float(self.clock[-1] + DT)
        )
        if code not in self.failures or time < self.failures[code]["time_s"]:
            self.failures[code] = {
                "check": code,
                "time_s": time,
                "frame": int(i),
                "limb": limb,
                **detail,
            }

    def first(self):
        return min(self.failures.values(), key=lambda row: row["time_s"], default=None)


def swing_gap(gaps, model, data, moving, touched):
    if moving < 0:
        return np.nan
    if touched[moving].any():
        # A native contact precludes a positive release certificate.
        return 0.0
    if moving not in gaps:
        gaps[moving] = LimbGap(model, moving)
    return gaps[moving].minimum(data)


def target_slew(times, targets, preceding, names):
    delta = np.diff(targets, axis=0, prepend=np.asarray(preceding)[None, :])
    rates = np.abs(delta) / CONTROL_DT

    def measured(index):
        i, j = map(int, index)
        return {
            "target_index": i,
            "time_s": float(times[i]),
            "motor_index": j,
            "motor": names[j],
            "delta_rad": float(delta[i, j]),
            "rate_rad_s": float(rates[i, j]),
        }

    peak = np.unravel_index(np.argmax(rates), rates.shape)
    # The limit is inclusive. Allow only roundoff at saturated 20 ms steps.
    over = np.argwhere(rates > COMMAND_RATE_RAD_S + 1e-10)
    return {
        "limit_rad_s": COMMAND_RATE_RAD_S,
        "target_interval_s": CONTROL_DT,
        "tested_target_motor_transitions": int(rates.size),
        "peak": measured(peak),
        "over_limit_motor_transitions": len(over),
        "first_violation": measured(over[0]) if len(over) else None,
    }


def check_native_commands(trace, launch_ctrl, names, verdict):
    steps = round(CONTROL_DT / DT)
    targets = trace["ctrl"]
    summary = target_slew(trace["time"][::steps], targets[::steps], launch_ctrl, names)
    first = summary["first_violation"]
    if first:
        verdict.fail(
            "command_slew",
            first["target_index"] * steps,
            first["motor"],
            motor_index=first["motor_index"],
            delta_rad=first["delta_rad"],
            rate_rad_s=first["rate_rad_s"],
            limit_rad_s=COMMAND_RATE_RAD_S,
        )
    changed = targets[1:] != targets[:-1]
    changed[steps - 1 :: steps] = False
    offclock = np.argwhere(changed)
    summary["offclock_motor_changes"] = len(offclock)
    if len(offclock):
        before, j = map(int, offclock[0])
        verdict.fail(
            "offclock_control_change",
            before + 1,
            names[j],
            motor_index=j,
            delta_rad=float(targets[before + 1, j] - targets[before, j]),
        )
    summary["passed"] = first is None and not len(offclock)
    return summary


def command_audit(trace, launch_ctrl, model, verdict):
    names = [model.actuator(k).name for k in range(model.nu)]
    ascent = check_native_commands(trace, launch_ctrl, names, verdict)
    source = fixture()
    prep = source["preparation_ctrl"]
    times = (np.arange(len(prep)) - len(prep)) * CONTROL_DT
    preparation = target_slew(times, prep, source["initial_ctrl"], names)
    bad = preparation["first_violation"]
    if bad:
        verdict.fail(
            "preparation_command_slew",
            0,
            bad["motor"],
            preparation_time_s=bad["time_s"],
            rate_rad_s=bad["rate_rad_s"],
        )
    return {
        "passed": ascent["passed"] and bad is None,
        "preparation": preparation,
        "ascent": ascent,
    }


def compare_observation(a, i, obs, stage, moving, verdict):
    rung = (a["support"][i] == END).astype(int)
    if moving >= 0 and not a["support"][i, moving]:
        rung[moving] = int(stage in ("land", "load", "approach", "close", "hold"))
    selected = np.arange(4), rung
    for k in np.flatnonzero(obs["peaks"][np.arange(4), 1 - rung] >= 1.0):
        verdict.fail(
            "unintended_rung", i, SUPPORTS[k], rung=int(START[k] + 1 - rung[k])
        )
    fz_error = float(np.max(abs(obs["force"][selected][:, 2] - a["fz"][i])))
    measured_rung = np.where(obs["loaded"][selected], START + rung, 0)
    if fz_error > 1e-4:
        verdict.fail("recorded_support_force_mismatch", i, "robot", error_N=fz_error)
    if not np.array_equal(measured_rung, a["measured_rung"][i]):
        verdict.fail(
            "recorded_rung_mismatch", i, "robot", recomputed=measured_rung.tolist()
        )
    observed_grasp = obs["grasp"][np.arange(2), rung[:2]]
    for k in np.flatnonzero(observed_grasp != a["grasp"][i]):
        verdict.fail(
            "recorded_grasp_mismatch",
            i,
            SUPPORTS[k],
            recomputed=bool(observed_grasp[k]),
        )
    if not np.allclose(obs["slip"][selected], a["slip"][i], rtol=0, atol=1e-7):
        verdict.fail("recorded_slip_mismatch", i, "robot")
    if obs["wrong"]:
        verdict.fail("unintended_loaded_contact", i, "robot", geoms=obs["wrong"][0])
    return fz_error


def replay(a, model, data, audit, verdict):
    reader = ContactReader(model)
    pelvis = model.body("pelvis").id
    saved = {}
    gaps = {}
    max_q = max_v = 0.0
    max_fz = 0.0
    for i, t in enumerate(a["time"]):
        data.ctrl[:] = a["ctrl"][i]
        qerr = float(np.max(abs(data.qpos - a["qpos"][i])))
        verr = float(np.max(abs(data.qvel - a["qvel"][i])))
        max_q, max_v = max(max_q, qerr), max(max_v, verr)
        if qerr > 1e-7 or verr > 1e-5:
            verdict.fail(
                "recorded_state_mismatch",
                i,
                "robot",
                qpos_absmax=qerr,
                qvel_absmax=verr,
            )
        audit.step(data)
        obs = reader.read(data)
        stage = str(a["phase"][i]).split("_")[-1]
        moving = int(a["moving"][i])
        gap = swing_gap(gaps, model, data, moving, obs["touched"])
        fz_error = compare_observation(a, i, obs, stage, moving, verdict)
        max_fz = max(max_fz, fz_error)
        for key in (
            "force",
            "loaded",
            "touched",
            "stable",
            "slip",
            "grasp",
            "ordered",
            "digit_force",
            "peaks",
            "encoders",
        ):
            saved.setdefault(key, []).append(obs[key])
        saved.setdefault("com", []).append(data.subtree_com[pelvis].copy())
        saved.setdefault("gap", []).append(gap)
        saved.setdefault("qpos_error", []).append(qerr)
        saved.setdefault("qvel_error", []).append(verr)
        forward = (
            a["native_forward_after"][i]
            if "native_forward_after" in a
            else (i + 1) % 20 == 0
        )
        if forward:
            mujoco.mj_forward(model, data)
    return {k: np.asarray(v) for k, v in saved.items()}, {
        "qpos_absmax": max_q,
        "qvel_absmax": max_v,
        "fz_absmax_N": max_fz,
    }


def intervals(values):
    edges = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1, len(values)]
    return pairwise(edges)


def check_anchors(a, m, v, lo, hi, moving, rungs):
    anchored = True
    for k, limb in enumerate(SUPPORTS):
        if k == moving:
            continue
        side = int(rungs[k] - START[k])
        expected = a["support"][lo:hi, k] == rungs[k]
        bad = np.flatnonzero(~(m["stable"][lo:hi, k, side] & expected))
        if len(bad):
            anchored = False
            i = lo + int(bad[0])
            detail = {
                "assigned_rung": int(rungs[k]),
                "fz_N": float(m["force"][i, k, side, 2]),
                "slip_m_s": float(m["slip"][i, k, side]),
                "planned_rung": int(a["support"][i, k]),
            }
            if k < 2:
                detail["missing_ordered_digits"] = [
                    digit
                    for j, digit in enumerate(FINGERS)
                    if not m["ordered"][i, k, side, j]
                ]
                detail["finger_loads_N"] = m["digit_force"][i, k, side].tolist()
            v.fail("anchored_support", i, limb, **detail)
        anchored &= not np.any(m["peaks"][lo:hi, k, 1 - side] >= 1.0)
    return anchored


def first_index(mask, lo):
    hit = np.flatnonzero(mask)
    return lo + int(hit[0]) if len(hit) else None


def sample_value(values, index):
    return float(values[index]) if index is not None else None


def departure(m, v, lo, hi, k, phases, source_fz, unloaded):
    limb = SUPPORTS[k]
    lifted = first_index(np.isin(phases, ("retreat", "lift")), lo)
    if lifted is not None and not unloaded[lifted - lo]:
        v.fail(
            "source_load_at_departure",
            lifted,
            limb,
            fz_N=float(source_fz[lifted - lo]),
            initial_fz_N=float(source_fz[0]),
        )
    open_ok = (
        np.ones(hi - lo, bool)
        if k >= 2
        else measured_opening(m["encoders"][0, k], m["encoders"][lo:hi, k])
    )
    if lifted is None:
        departure_ok = False
    else:
        departure_ok = unloaded[lifted - lo] and open_ok[lifted - lo]
        if not open_ok[lifted - lo]:
            v.fail("closed_digits_at_retreat", lifted, limb)
    clear_i, bad = clearance(m, v, lo, hi, k, phases, open_ok)
    return open_ok, clear_i, bool(departure_ok and bad is None)


def clearance(m, v, lo, hi, k, phases, open_ok):
    clear = (
        (m["gap"][lo:hi] >= CRITERIA.clearance_m)
        & ~m["touched"][lo:hi, k].any(axis=1)
        & open_ok
    )
    bad = first_index((phases == "traverse") & ~clear, lo)
    if bad is not None:
        v.fail("swing_clearance", bad, SUPPORTS[k], clearance_m=float(m["gap"][bad]))
    return first_index(clear, lo), bad


def destination_persistence(m, lo, hi, k, clear_i):
    settled = m["stable"][lo:hi, k, 1] & ~m["touched"][lo:hi, k, 0]
    if clear_i is None:
        settled[:] = False
    else:
        settled[: clear_i - lo + 1] = False
    confirm = None
    run = 0
    for j, hit in enumerate(settled):
        run = run + 1 if hit else 0
        if run >= round(CRITERIA.persistence_s / DT) and confirm is None:
            confirm = lo + j
    return confirm, run


def transfer(a, m, v, lo, hi, k):
    limb = SUPPORTS[k]
    phases = np.array([s.split("_")[-1] for s in a["phase"][lo:hi]])
    source_fz = m["force"][lo:hi, k, 0, 2]
    unloaded = abs(source_fz) <= max(
        LOADED_N, (1 - CRITERIA.unload_reduction) * abs(source_fz[0])
    )
    open_ok, clear_i, departure_ok = departure(
        m, v, lo, hi, k, phases, source_fz, unloaded
    )
    touchdown = first_index(m["loaded"][lo:hi, k, 1], lo)
    confirm, run = destination_persistence(m, lo, hi, k, clear_i)
    events = {
        "unloaded": first_index(unloaded, lo),
        "source_contact_lost": first_index(~m["touched"][lo:hi, k, 0], lo),
        "cleared": clear_i,
        "first_destination_load": touchdown,
        "destination_confirmed": confirm,
    }
    if k < 2:
        events["digits_opened"] = first_index(open_ok, lo)
    finished = departure_ok and confirmed_transfer(events, run)
    if not finished and hi < len(a["time"]):
        v.fail("incomplete_transfer", hi, limb)
    traverse_gap = m["gap"][lo:hi][phases == "traverse"]
    return {
        "limb": limb,
        "source_rung": int(START[k]),
        "destination_rung": int(END[k]),
        "complete": bool(finished),
        "started_s": float(a["time"][lo]),
        "initial_source_fz_N": float(source_fz[0]),
        "minimum_traverse_clearance_m": float(traverse_gap.min())
        if traverse_gap.size
        else None,
        "destination_fz_at_confirmation_N": sample_value(
            m["force"][:, k, 1, 2], confirm
        ),
        "events_s": {name: sample_value(a["time"], i) for name, i in events.items()},
        "final_continuous_destination_s": run * DT,
    }


def confirmed_transfer(events, run):
    if any(value is None for value in events.values()) or run < round(
        CRITERIA.persistence_s / DT
    ):
        return False
    return (
        events["unloaded"]
        <= events["cleared"]
        < events["first_destination_load"]
        <= events["destination_confirmed"]
    )


def transfer_evidence(a, m, v):
    rungs = START.copy()
    entries = []
    for lo, hi in intervals(a["moving"]):
        moving = int(a["moving"][lo])
        anchored = check_anchors(a, m, v, lo, hi, moving, rungs)
        if moving >= 0:
            if rungs[moving] != START[moving]:
                v.fail("repeated_transfer", lo, SUPPORTS[moving])
            entry = transfer(a, m, v, lo, hi, moving)
            entry["all_three_anchors_persisted"] = anchored
            entry["complete"] &= anchored
            entries.append(entry)
            if entry["complete"]:
                rungs[moving] = END[moving]
    return entries, rungs


def terminal_measurements(a, m, baseline, pitch, w):
    side = 0 if baseline else 1
    fz = m["force"][-w:, :, side, 2]
    stable = m["stable"][-w:, :, side]
    first = np.flatnonzero(a["phase"] != a["phase"][0])
    initial_n = min(int(first[0]) if len(first) else len(a["time"]), round(0.5 / DT))
    dp = a["qpos"][-w:, :3].mean(axis=0) - a["qpos"][:initial_n, :3].mean(axis=0)
    dc = m["com"][-w:].mean(axis=0) - m["com"][:initial_n].mean(axis=0)
    delta = np.zeros(3) if baseline else pitch
    orientation = float(
        np.rad2deg(np.max(pelvis_angle(a["qpos"][-w:, 3:7], a["qpos"][0, 3:7])))
    )
    endpoint = {
        "initial_mean_window_samples": initial_n,
        "mean_fz_N": fz.mean(axis=0).tolist(),
        "minimum_fz_N": fz.min(axis=0).tolist(),
        "loaded_stable_fraction": stable.mean(axis=0).tolist(),
        "mean_force_world_N": m["force"][-w:, :, side].mean(axis=0).tolist(),
        "pelvis_error_xyz_m": (dp - delta).tolist(),
        "com_error_xyz_m": (dc - delta).tolist(),
        "max_pelvis_angle_deg": orientation,
        "terminal_qvel": a["qvel"][-1].tolist(),
        "window_interval_s": [float(a["time"][-w]), float(a["time"][-1] + DT)],
    }
    return endpoint, stable, dp - delta, dc - delta, orientation


def last_two_seconds(a, m):
    """Measured loads at both candidate rungs, including an unfinished ascent."""
    w = round(2 / DT)
    if len(a["time"]) < w:
        return None
    forces = m["force"][-w:, :, :, 2]
    return {
        "window_interval_s": [float(a["time"][-w]), float(a["time"][-1] + DT)],
        "mean_fz_N": forces.sum(axis=2).mean(axis=0).tolist(),
        "mean_fz_by_source_destination_N": forces.mean(axis=0).tolist(),
        "stable_fraction_by_source_destination": m["stable"][-w:].mean(axis=0).tolist(),
    }


def terminal(a, m, v, baseline, entries, pitch):
    n = len(a["time"])
    w = round(2 / DT)
    available = n >= w and (baseline or np.all(a["phase"][-w:] == "final_hold"))
    endpoint = {"available": bool(available), "window_samples": w if available else 0}
    if not available:
        v.fail("missing_two_second_terminal_window", n, "robot")
        return endpoint
    stats, stable, dp, dc, orientation = terminal_measurements(a, m, baseline, pitch, w)
    endpoint.update(stats)
    evaluate_terminal(v, n, baseline, entries, stable, dp, dc, orientation)
    return endpoint


def evaluate_terminal(v, n, baseline, entries, stable, dp, dc, orientation):
    if not stable.all():
        v.fail("terminal_support", n, "robot")
    if max(np.linalg.norm(dp), np.linalg.norm(dc)) > 0.02 or orientation > 5:
        v.fail("terminal_pose", n, "pelvis")
    if not baseline and {x["limb"] for x in entries if x["complete"]} != set(SUPPORTS):
        v.fail("missing_four_transfers", n, "robot")


def check_execution(a, m, v, baseline, entries, assistance, errors):
    if any(
        errors[k] > atol for k, atol in (("qpos", 1e-7), ("qvel", 1e-5), ("ctrl", 1e-8))
    ):
        v.fail("initial_state", 0, "robot", errors=errors)
    if not assistance["passed"]:
        step = assistance["first_bad_step"]
        prep_steps = assistance["steps"] - len(a["time"])
        v.fail(
            "external_assistance", max(0, (step or 0) - prep_steps), "robot", step=step
        )
    if baseline and (entries or not np.all(a["phase"] == "baseline_hold")):
        v.fail("wrong_baseline_schedule", 0, "robot")
    for k in np.flatnonzero(~m["stable"][0, :, 0]):
        v.fail("initial_four_supports", 0, SUPPORTS[k])


def verify(run, out, baseline=False):
    run = Path(run)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    a = load_recording(run)
    v = Verdict(a["time"])
    model, d, audit, errors = prepare()
    slew = command_audit(a, d.ctrl.copy(), model, v)
    prep_steps = len(audit.rows)
    pitch = d.geom("left_ladder_rung_08").xpos - d.geom("left_ladder_rung_07").xpos
    m, state_error = replay(a, model, d, audit, v)
    assistance = audit.result()
    entries, end = transfer_evidence(a, m, v)
    check_execution(a, m, v, baseline, entries, assistance, errors)
    final = terminal(a, m, v, baseline, entries, pitch)
    final["postintegration_qvel"] = d.qvel.tolist()
    # Preserve native signed forces on both rungs independently of planner assignments.
    np.savez_compressed(out / "native_measurements.npz", time=a["time"], **m)
    np.savez_compressed(
        out / "assistance.npz",
        columns=audit.columns,
        relative_time_s=(np.arange(len(audit.rows)) - prep_steps) * DT,
        values=np.asarray(audit.rows),
    )
    result = {
        "verdict": "FAIL" if v.failures else "PASS",
        "mode": "baseline_hold" if baseline else "ascent",
        "recording_sha256": file_hash(run / "physics.npz"),
        "launch_fixture_sha256": file_hash(DEFAULT_FIXTURE),
        "scene_sha256": str(fixture()["scene_sha256"]),
        "assistance_sha256": file_hash(out / "assistance.npz"),
        "measurements_sha256": file_hash(out / "native_measurements.npz"),
        "support_order": list(SUPPORTS),
        "source_rungs": START.tolist(),
        "target_rungs": END.tolist(),
        "samples": len(a["time"]),
        "duration_s": float(len(a["time"]) * DT),
        "preparation_steps": prep_steps,
        "initial_state_errors": errors,
        "initial_stable": m["stable"][0, :, 0].tolist(),
        "initial_digit_normal_N": m["digit_force"][0, :, 0].tolist(),
        "initial_fz_N": m["force"][0, :, 0, 2].tolist(),
        "terminal": final,
        "last_two_seconds_observed": last_two_seconds(a, m),
        "transfers": entries,
        "completed_support_rungs": end.tolist(),
        "zero_assistance": assistance,
        "control_slew": slew,
        "max_replay_disagreement": state_error,
        "matches_recorded_state": state_error["qpos_absmax"] <= 1e-7
        and state_error["qvel_absmax"] <= 1e-5,
        "first_failure": v.first(),
        "violations": v.failures,
    }
    (out / "verification.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--baseline", action="store_true")
    args = p.parse_args()
    r = verify(args.run, args.out, args.baseline)
    print(json.dumps({"verdict": r["verdict"], "first_failure": r["first_failure"]}))
    return int(r["verdict"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
