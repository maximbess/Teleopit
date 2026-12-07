"""Measure hand, wrist and attachment loads from a command-only floating G1/O6 replay."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from scripts.g1_o6_ascent_physics import (
    CONTROL_DT,
    DEFAULT_FIXTURE,
    load_stream,
    prepare,
    validate,
)
from teleopit.sim.g1_o6_support.ladder_campaign import file_hash
from teleopit.sim.g1_o6_support.pose_contacts import FINGERS, LOADED_N, contact_group

SIDES = ("left", "right")
SEGMENTS = ("distal", "proximal_or_metacarpal")


def check_boundary(qpos, qvel, stream, tick):
    """The last archived row is a checkpoint, not an additional command."""
    for key, actual in (("qpos", qpos), ("qvel", qvel)):
        expected = stream[key][tick]
        if not np.isfinite(actual).all() or not np.array_equal(actual, expected):
            raise ValueError(
                f"{key} differs from the measured replay at boundary {tick}"
            )


def finger_geometry(model):
    links, geometry = [], {}
    sites = [model.site(i).name for i in range(model.nsite)]
    for body in range(model.nbody):
        name = model.body(body).name
        side, _, _ = name.partition("_o6_")
        digit = contact_group(name)
        if side not in SIDES or digit not in FINGERS:
            continue
        tip = next(
            i
            for i, s in enumerate(sites)
            if s
            and s.startswith(side + "_o6_")
            and s.endswith("_" + digit + "_distal_tip")
        )
        start = model.body_geomadr[body]
        geoms = range(start, start + model.body_geomnum[body])
        for g in geoms:
            geometry[g] = (len(links), tip)
        links.append(
            (
                name,
                SIDES.index(side),
                FINGERS.index(digit),
                int(not name.endswith("_distal")),
            )
        )
    return links, geometry


def contact_pairs(model, groups, little_links):
    """Map external contact pairs to their finger link and world-frame force sign."""
    pelvis = model.body("pelvis").id
    surfaces = np.flatnonzero(model.body_rootid[model.geom_bodyid] != pelvis)
    pairs = {}
    for surface in surfaces:
        rung = (model.geom(surface).name or "").startswith("left_ladder_rung_")
        for geom, (link, tip) in groups.items():
            little = link in little_links
            if rung or little:
                pairs[surface, geom] = link, tip, 1, rung, little
                pairs[geom, surface] = link, tip, -1, rung, little
    return pairs


def measure_contacts(model, data, pairs, sample, little_force, wrench):
    normal, vector, nearest, farthest = sample
    for i, contact in enumerate(data.contact):
        pair = pairs.get(tuple(contact.geom))
        if pair is None:
            continue
        link, tip, sign, rung, little = pair
        mujoco.mj_contactForce(model, data, i, wrench)
        world_force = sign * contact.frame.reshape(3, 3).T @ wrench[:3]
        if little:
            little_force += world_force
        if not rung:
            continue
        normal[link] += wrench[0]
        vector[link] += world_force
        if wrench[0] >= LOADED_N:
            distance = np.linalg.norm(contact.pos - data.site_xpos[tip])
            nearest[link] = min(nearest[link], distance)
            farthest[link] = max(farthest[link], distance)


def replay(env, stream):
    model, data = env.model, env.data
    validate(stream, env)
    if (
        stream["qvel"].shape != (len(stream["time"]), model.nv)
        or not np.isfinite(stream["qvel"]).all()
    ):
        raise ValueError(
            "qvel boundaries must have finite values and the native velocity dimension"
        )
    if not all(np.isfinite(stream[k]).all() for k in ("time", "support", "grip")):
        raise ValueError("nonfinite command archive")
    dt = float(model.opt.timestep)
    steps = round(CONTROL_DT / dt)
    if not np.isclose(steps * dt, CONTROL_DT, rtol=0, atol=1e-14):
        raise ValueError("control duration must be an integer number of native steps")
    ticks = len(stream["time"]) - 1
    count = ticks * steps
    links, groups = finger_geometry(model)
    left_little = {
        i for i, row in enumerate(links) if row[1:3] == (0, FINGERS.index("pinky"))
    }
    pairs = contact_pairs(model, groups, left_little)
    joints = np.flatnonzero(model.jnt_limited)
    positions, velocities = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    sensors = [
        [data.sensor(side + "_" + kind).data for kind in ("force", "torque")]
        for side in SIDES
    ]
    trace = dict(
        time=np.arange(count) * dt,
        link_normal_N=np.zeros((count, len(links))),
        link_force_world_N=np.zeros((count, len(links), 3)),
        left_little_external_force_N=np.zeros((count, 3)),
        tip_distance_min_m=np.full((count, len(links)), np.inf),
        tip_distance_max_m=np.zeros((count, len(links))),
        mount_wrench=np.empty((count, 2, 2, 3)),
        q=np.empty((count, len(joints))),
        qvel=np.empty((count, len(joints))),
        torque=np.empty((count, model.nu)),
        joint_names=np.array([model.joint(j).name for j in joints]),
        angle_range=model.jnt_range[joints].copy(),
        drive_names=np.array([model.actuator(i).name for i in range(model.nu)]),
        drive_range=model.actuator_forcerange.copy(),
        link_names=np.array([row[0] for row in links]),
        link_indices=np.array([row[1:] for row in links]),
    )
    wrench = np.empty(6)
    contact_fields = (
        "link_normal_N",
        "link_force_world_N",
        "tip_distance_min_m",
        "tip_distance_max_m",
    )
    for tick in range(ticks):
        check_boundary(data.qpos, data.qvel, stream, tick)
        data.ctrl[:] = stream["ctrl"][tick]
        for sub in range(steps):
            i = tick * steps + sub
            trace["q"][i] = data.qpos[positions]
            trace["qvel"][i] = data.qvel[velocities]
            mujoco.mj_step(model, data)
            trace["torque"][i] = data.actuator_force
            trace["mount_wrench"][i] = sensors
            measure_contacts(
                model,
                data,
                pairs,
                [trace[k][i] for k in contact_fields],
                trace["left_little_external_force_N"][i],
                wrench,
            )
        mujoco.mj_forward(model, data)
    check_boundary(data.qpos, data.qvel, stream, ticks)
    return trace, dt


def peak(values, dt):
    i = int(np.argmax(values))
    return {"value": float(values[i]), "at_s": float(i * dt)}


def grouped_loads(trace):
    shape = (len(trace["time"]), 2, len(FINGERS), 2)
    normal = np.zeros(shape)
    force = np.zeros((*shape, 3))
    near = np.full(shape, np.inf)
    far = np.zeros(shape)
    for j, (side, digit, seg) in enumerate(trace["link_indices"]):
        dest = np.s_[:, side, digit, seg]
        normal[dest] += trace["link_normal_N"][:, j]
        force[dest] += trace["link_force_world_N"][:, j]
        near[dest] = np.minimum(near[dest], trace["tip_distance_min_m"][:, j])
        far[dest] = np.maximum(far[dest], trace["tip_distance_max_m"][:, j])
    return normal, force, near, far


def summarize_hand(normal, force, mount, nearest, farthest, dt, terminal_samples):
    result = {}
    for digit, name in enumerate(FINGERS):
        summed = normal[:, digit].sum(axis=1)
        i = summed.argmax()
        lo, hi = nearest[i, digit].min(), farthest[i, digit].max()
        net = force[:, digit].sum(axis=1)
        result[name] = dict(
            max_normal_N=peak(summed, dt),
            distal_and_proximal_normal_N_at_peak=normal[i, digit].tolist(),
            tip_distance_range_mm_at_peak=[float(1000 * lo), float(1000 * hi)]
            if np.isfinite(lo)
            else None,
            distal_peak_normal_N=peak(normal[:, digit, 0], dt),
            proximal_peak_normal_N=peak(normal[:, digit, 1], dt),
            distal_peak_resultant_N=peak(
                np.linalg.norm(force[:, digit, 0], axis=1), dt
            ),
            proximal_peak_resultant_N=peak(
                np.linalg.norm(force[:, digit, 1], axis=1), dt
            ),
            resultant_all_segments_N=peak(np.linalg.norm(net, axis=1), dt),
        )
    window = slice(-terminal_samples, None)
    terminal = {}
    for j, key in enumerate(("mount_force_N", "mount_moment_Nm")):
        v = mount[:, j]
        magnitude = np.linalg.norm(v, axis=1)
        result[key] = dict(
            **peak(magnitude, dt), vector_mount_axes=v[magnitude.argmax()].tolist()
        )
        terminal["mean_mount_" + ("force_norm_N" if j == 0 else "moment_norm_Nm")] = (
            float(magnitude[window].mean())
        )
    summed = normal.sum(axis=(1, 2))
    net = np.linalg.norm(force.sum(axis=(1, 2)), axis=1)
    result["sum_digit_normals_N"] = peak(summed, dt)
    result["digit_contact_resultant_norm_N"] = peak(net, dt)
    result["terminal"] = dict(
        **terminal,
        mean_sum_digit_normals_N=float(summed[window].mean()),
        mean_digit_contact_resultant_norm_N=float(net[window].mean()),
    )
    return result


def joint_measures(trace, stream, dt):
    angles, drives = {}, {}
    for j, name in enumerate(trace["joint_names"]):
        q = np.rad2deg(trace["q"][:, j])
        lo, hi = np.rad2deg(trace["angle_range"][j])
        under = np.maximum(lo - q, 0)
        over = np.maximum(q - hi, 0)
        angles[str(name)] = dict(
            min_deg=float(q.min()),
            max_deg=float(q.max()),
            bounds_deg=[lo, hi],
            undertravel_deg=peak(under, dt),
            overtravel_deg=peak(over, dt),
            outside_time_s=float((np.maximum(under, over) > 1e-8).sum() * dt),
            peak_actual_speed_rad_s=peak(abs(trace["qvel"][:, j]), dt),
        )
    for j, name in enumerate(trace["drive_names"]):
        v = trace["torque"][:, j]
        lo, hi = trace["drive_range"][j]
        near = np.minimum(v - lo, hi - v) <= 1e-8
        changes = abs(np.diff(stream["ctrl"][:-1, j]))
        drives[str(name)] = dict(
            peak_abs_Nm=peak(abs(v), dt),
            limits_Nm=[lo, hi],
            time_at_limit_s=float(near.sum() * dt),
            peak_target_speed_rad_s=float(changes.max(initial=0.0) / CONTROL_DT),
        )
    return angles, drives


def finger_limits(left_hand, angles):
    """Check the whole little finger's external reaction and the three right thumb axes."""
    digit = left_hand["pinky"]
    pinky = digit.get("resultant_all_external_N", digit["resultant_all_segments_N"])
    excursions = (
        {"joint": name, "direction": end, **angles[name][end]}
        for name in (
            "right_o6_rh_thumb_cmc_pitch",
            "right_o6_rh_thumb_cmc_yaw",
            "right_o6_rh_thumb_ip",
        )
        for end in ("undertravel_deg", "overtravel_deg")
    )
    thumb = max(excursions, key=lambda event: event["value"])
    below_force_limit = pinky["value"] < 25.0
    in_range = thumb["value"] <= 1e-8  # Same degree tolerance as outside_time_s.
    return {
        "passed": below_force_limit and in_range,
        "left_pinky_below_25_N": below_force_limit,
        "left_pinky_peak_resultant_N": pinky,
        "right_thumb_in_range": in_range,
        "right_thumb_peak_excursion_deg": thumb,
    }


def audit(commands, out, *, trace=False):
    """Publish measurements only after every archived position and velocity matches."""
    commands, out = Path(commands), Path(out)
    stream = load_stream(DEFAULT_FIXTURE, commands)
    env, launch_error = prepare(None, DEFAULT_FIXTURE)
    a, dt = replay(env, stream)
    window = min(len(a["time"]), round(2 / dt))
    normal, force, near, far = grouped_loads(a)
    hands = {
        side: summarize_hand(
            normal[:, i],
            force[:, i],
            a["mount_wrench"][:, i],
            near[:, i],
            far[:, i],
            dt,
            window,
        )
        for i, side in enumerate(SIDES)
    }
    hands["left"]["pinky"]["resultant_all_external_N"] = peak(
        np.linalg.norm(a["left_little_external_force_N"], axis=1), dt
    )
    links = {
        str(name): dict(
            normal_N=peak(a["link_normal_N"][:, i], dt),
            resultant_N=peak(np.linalg.norm(a["link_force_world_N"][:, i], axis=1), dt),
        )
        for i, name in enumerate(a["link_names"])
    }
    angles, drives = joint_measures(a, stream, dt)
    result = dict(
        source=commands.name,
        command_sha256=file_hash(commands),
        native_dt_s=dt,
        native_samples=len(a["time"]),
        terminal_window_s=window * dt,
        verified_boundaries=len(stream["time"]),
        launch_position_error=launch_error,
        hands=hands,
        links=links,
        angles=angles,
        drives=drives,
        finger_limits=finger_limits(hands["left"], angles),
        method=(
            "Digit loads sum rung contacts by physical collision link. The additional "
            "left little-finger limit includes every external contact surface. All "
            "resultants include friction. Wrist sensors measure parent-on-hand wrench "
            "at the mount. Terminal means use the last two seconds or the full duration "
            "for shorter archives."
        ),
    )
    out.mkdir(exist_ok=True, parents=True)
    (out / "load_audit.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )
    if trace:
        np.savez_compressed(
            out / "load_trace.npz",
            **a,
            normal=normal,
            segments=np.array(SEGMENTS),
            digits=np.array(FINGERS),
            sides=np.array(SIDES),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("commands", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--require-finger-limits",
        action="store_true",
        help="Exit unsuccessfully if the right thumb exceeds its travel or the left little finger reaches 25 N.",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Save the native observations with link identifiers and joint names",
    )
    args = parser.parse_args()
    r = audit(args.commands, args.out, trace=args.trace)
    print(
        f"Measured {r['native_samples']} native samples and matched {r['verified_boundaries']} boundaries."
    )
    if args.require_finger_limits:
        print(json.dumps(r["finger_limits"], indent=2))
        if not r["finger_limits"]["passed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
