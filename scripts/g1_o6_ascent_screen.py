"""Screen every commanded G6 pose for collision, gravity equilibrium and contact load transfer."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import mujoco
import numpy as np

from scripts.g1_o6_ascent_check import load_scene
from teleopit.sim.g1_o6.diagnostics import region
from teleopit.sim.g1_o6_support.ascent_feet import (
    LIMBS,
    TESTED_HAND_LOWER_N,
    TESTED_HAND_UPWARD_N,
    StaticSupport,
)
from teleopit.sim.g1_o6_support.ladder_campaign import file_hash
from teleopit.sim.g1_o6_support.pose_contacts import GROUPS, LOADED_N

PATCH_GROUPS = (*GROUPS, "sole")
# Last 1 ms native reaction before the 7.00 s launch in free_left_1/release.
LAUNCH_FOOT_FZ_N = (161.70024229, 164.36662994)
MARGINS = (
    "torque_margin_fraction",
    "com_lateral_foreaft_halfwidth_m",
    "friction_margin_N",
)


def load_ramps(arrays, static, data):
    """Continuously unload to touch threshold and accept load on the new tread.

    Get each four-contact endpoint's reaction from its unconstrained static
    witness. Between the endpoint and 0.05 N prescribe a minimum-jerk Fz ramp.
    """
    ramps = {}
    for phase in dict.fromkeys(arrays["phase"]):
        if not phase.endswith(("_foot_shift", "_foot_load")):
            continue
        frames = np.flatnonzero(arrays["phase"] == phase)
        landing = phase.endswith("_load")
        endpoint = frames[-1] if landing else frames[0]
        limb = int(arrays["moving"][endpoint])
        data.qpos[:] = arrays["qpos"][endpoint]
        witness = static.evaluate(data, arrays["support"][endpoint])
        if "force_world_N" not in witness:
            continue
        endpoint_fz = max(LOADED_N, witness["force_world_N"][limb][2])
        if not landing and np.array_equal(arrays["support"][endpoint], [7, 7, 2, 2]):
            endpoint_fz = LAUNCH_FOOT_FZ_N[limb - 2]
        progress = np.linspace(0.0, 1.0, len(frames))
        blend = progress**3 * (10.0 + progress * (6.0 * progress - 15.0))
        load_fraction = blend if landing else 1.0 - blend
        for i, fz in zip(frames, LOADED_N + (endpoint_fz - LOADED_N) * load_fraction):
            bounds = [(None, None), (None, None)]
            bounds[limb - 2] = (float(fz), float(fz))
            ramps[i] = (bounds, fz)
    return ramps


def allowed_rungs(arrays, i, rung):
    support = arrays["support"][i]
    allowed = {}
    for k, limb in enumerate(LIMBS):
        ids = (
            [support[k]]
            if support[k]
            else (arrays["source_rung"][i, k], arrays["destination_rung"][i, k])
        )
        allowed[limb] = [rung[j] for j in ids]
    return allowed


def collision(data, model, regions, allowed):
    worst = 0.0
    pair = []
    for c in data.contact:
        g, h = c.geom
        if regions[g] != "environment":
            g, h = h, g
        if regions[g] == "environment" and g in allowed.get(regions[h], ()):
            continue
        if -c.dist > worst:
            worst = float(-c.dist)
            pair = [model.geom(g).name, model.geom(h).name]
    return worst, pair


def extrema(row, result, time, support):
    if not result["feasible"]:
        row["force_failures"] += 1
        row.setdefault(
            "first_force_failure",
            {"t": time, "receipt": result, "support_rungs": support.tolist()},
        )
    margins = row.setdefault("minimum", {})
    for key in MARGINS:
        value = result.get(key)
        if value is not None and (key not in margins or value < margins[key]["value"]):
            margins[key] = {
                "value": value,
                "time_s": time,
                "limiting_joint": result["limiting_joint"],
            }
    excess = result.get("minimum_required_hand_excess_N")
    if excess is not None and excess > row.get("max_required_hand_excess_N", -1.0):
        row.update(max_required_hand_excess_N=excess, hand_excess_at_s=time)
    torque_margin = result.get("torque_margin_fraction", np.inf)
    if torque_margin < row.get("min_torque_margin", np.inf):
        row.update(
            min_torque_margin=torque_margin,
            force_at_s=time,
            force_receipt=result,
        )


def record_force(log, patches, force, static, i, time, phase, support, target):
    samples = {
        "index": i,
        "time": time,
        "phase": phase,
        "feasible": force["feasible"],
        "support_rungs": support,
        "com_world_m": static.data.body("pelvis").subtree_com.copy(),
        "prescribed_swing_foot_fz_N": target,
        "limiting_joint": force.get("limiting_joint", ""),
        "force_world_N": force.get("force_world_N", np.full((4, 3), np.nan)),
        "actuator_torque_Nm": force.get(
            "actuator_torque_Nm", np.full(static.model.nu, np.nan)
        ),
    }
    for name in (
        *MARGINS,
        "force_residual_N",
        "moment_residual_Nm",
        "minimum_required_hand_excess_N",
    ):
        value = force.get(name)
        samples[name] = value if value is not None else np.nan
    for name, value in samples.items():
        log[name].append(value)
    for limb, group, *patch in force["patch_records"]:
        patches.append((int(i), LIMBS.index(limb), PATCH_GROUPS.index(group), *patch))


def write_trace(folder, receipt, log, patches):
    failures = sum(p["force_failures"] for p in receipt["phases"].values())
    receipt.update(
        static_feasible=not failures,
        failed_samples=failures,
        signed_tested_hand_fz_N=np.c_[
            TESTED_HAND_LOWER_N, TESTED_HAND_UPWARD_N
        ].tolist(),
        force_sign="World force on robot. Missing witnesses have NaN trace values.",
        corridor="Axis-aligned horizontal gravity line square at fixed patches and articulated gravity loads.",
        ramp=(
            "Minimum-jerk signed foot Fz between the four-support endpoint and 0.05 N. "
            "The initial shift starts at the archived prelaunch reaction. Later endpoints "
            "use their unconstrained static witnesses."
        ),
        trace="support_trace.npz",
    )
    np.savez_compressed(
        folder / "support_trace.npz",
        **log,
        patch_samples=np.asarray(patches).reshape(-1, 10),
        patch_columns=(
            "index",
            "limb",
            "group",
            "x_m",
            "y_m",
            "z_m",
            "nx",
            "ny",
            "nz",
            "mu",
        ),
        groups=PATCH_GROUPS,
        limbs=LIMBS,
    )


def evaluate(folder, stride=1, with_forces=True):
    if stride < 1:
        raise ValueError("stride must be positive")
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    model = load_scene(manifest, folder)
    data = mujoco.MjData(model)
    with np.load(folder / "trajectory.npz") as archive:
        arrays = dict(archive)
    regions = [region(model, body) for body in model.geom_bodyid]
    rung = {i: model.geom(f"left_ladder_rung_{i:02d}").id for i in (2, 3, 7, 8)}
    static = StaticSupport(model)
    ramps = load_ramps(arrays, static, data) if with_forces else {}
    log = defaultdict(list)
    patches, phases = [], {}
    indices = np.unique(
        np.r_[np.arange(0, len(arrays["time"]), stride), len(arrays["time"]) - 1]
    )
    for i in indices:
        time = float(arrays["time"][i])
        phase = str(arrays["phase"][i])
        support = arrays["support"][i]
        row = phases.setdefault(
            phase,
            {
                "first_time_s": time,
                "samples": 0,
                "bad_depth_m": 0.0,
                "contact_pair": [],
                "at_s": time,
                "force_failures": 0,
            },
        )
        row["samples"] += 1
        row["last_time_s"] = time
        data.qpos[:] = arrays["qpos"][i]
        if with_forces:
            bounds, target = ramps.get(i, (None, np.nan))
            force = static.evaluate(
                data, support, foot_load_bounds_N=bounds, com_corridor=True
            )
            active = static.data
            extrema(row, force, time, support)
            record_force(log, patches, force, static, i, time, phase, support, target)
        else:
            mujoco.mj_forward(model, data)
            active = data
        depth, pair = collision(active, model, regions, allowed_rungs(arrays, i, rung))
        if depth > row["bad_depth_m"]:
            row.update(bad_depth_m=depth, contact_pair=pair, at_s=time)
    worst = max(phases.values(), key=lambda phase: phase["bad_depth_m"])
    receipt = {
        "stride": stride,
        "samples": len(indices),
        "trajectory_sha256": file_hash(folder / "trajectory.npz"),
        "scene_sha256": manifest["scene_sha256"],
        "phases": phases,
        "worst": worst,
    }
    if with_forces:
        write_trace(folder, receipt, log, patches)
    (folder / "screen.json").write_text(
        json.dumps(receipt, indent=2, default=lambda v: np.asarray(v).tolist()) + "\n"
    )
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="+")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--geometry-only", action="store_true")
    args = parser.parse_args()
    for folder in args.folder:
        report = evaluate(folder, args.stride, not args.geometry_only)
        print(
            folder,
            "samples",
            report["samples"],
            "force failures",
            report.get("failed_samples"),
            "deepest forbidden contact (m)",
            report["worst"]["bad_depth_m"],
            flush=True,
        )
