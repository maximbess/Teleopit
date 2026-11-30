"""Reintegrate three lower launches and instrument the same native grasp interval."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path

from sensitivity import (
    BOUNDARY,
    DEFAULT_FIXTURE,
    RING,
    SOURCE,
    execute,
    mujoco,
    np,
    prepare,
    seed,
)
from teleopit.sim.g1_o6_support.ascent_native_audit import ContactReader
from teleopit.sim.g1_o6_support.pose_contacts import FINGERS, LOADED_N
from teleopit.sim.o6_grasp.diagnostics import point_velocity

OUT = Path(__file__).resolve().parent
DIGIT_NAMES = ("thumb", "index", "middle", "ring", "pinky")


def record(source_name, amplitude, name):
    command_path = SOURCE / source_name / "commands.npz"
    archive = dict(np.load(command_path))
    env, launch_error = prepare(None, DEFAULT_FIXTURE)
    seed(env, archive)
    m = env.model
    reader = ContactReader(m)
    sides, rungs = [0, 1, 3], [0, 0, 1]
    rung = m.geom("left_ladder_rung_07").id
    actuators = reader.hand_digits[0]
    sites = [m.site("left_o6_lh_" + digit + "_distal_tip").id for digit in DIGIT_NAMES]
    by_geom = {
        g: FINGERS.index(reader.groups[g])
        for g in range(m.ngeom)
        if reader.hand_side[g] == 0 and reader.groups[g] in FINGERS
    }
    wrench = np.empty(6)
    rows = defaultdict(list)

    def measure(ms, d, nominal, requested):
        obs = reader.read(d)
        normal_n = np.zeros(5)
        normal_vector = np.zeros((5, 3))
        peak = np.zeros(5)
        counts = np.zeros(5, dtype=int)
        contact_position = np.zeros((5, 3))
        contact_speed = np.zeros((5, 3))
        for ci, c in enumerate(d.contact):
            a, b = int(c.geom1), int(c.geom2)
            if rung not in (a, b):
                continue
            g = a if b == rung else b
            if g not in by_geom:
                continue
            j = by_geom[g]
            mujoco.mj_contactForce(m, d, ci, wrench)
            normal_load = wrench[0]
            peak[j] = max(peak[j], normal_load)
            counts[j] += 1
            if normal_load < LOADED_N:
                continue
            normal_n[j] += normal_load
            direction = c.frame[:3] if b == g else -c.frame[:3]
            normal_vector[j] += normal_load * direction
            contact_position[j] += normal_load * c.pos
            contact_speed[j] += normal_load * point_velocity(
                m, d, c.pos, m.geom_bodyid[g]
            )
        denominator = np.where(normal_n > 0, normal_n, np.nan)[:, None]
        orientation = d.geom_xmat[rung].reshape(3, 3)
        tip = (d.site_xpos[sites] - d.geom_xpos[rung]) @ orientation
        ring = m.actuator(RING).id
        request = nominal[actuators].copy()
        request[actuators.index(ring)] = requested
        torque = d.actuator_force[actuators].copy()
        limits = m.actuator_forcerange[actuators]
        record = dict(
            time_s=ms / 1000.0,
            digit_load_N=normal_n,
            digit_peak_contact_N=peak,
            contact_count=counts,
            contact_normal_world=normal_vector / denominator,
            contact_position_world_m=contact_position / denominator,
            contact_velocity_world_m_s=contact_speed / denominator,
            pad_tip_in_rung_m=tip,
            nominal_target_rad=nominal[actuators].copy(),
            request_target_rad=request,
            executed_target_rad=d.ctrl[actuators].copy(),
            encoder_rad=d.actuator_length[actuators].copy(),
            torque_Nm=torque,
            torque_margin_Nm=np.minimum(torque - limits[:, 0], limits[:, 1] - torque),
            anchor_slip_m_s=obs["slip"][sides, rungs],
            anchor_valid=obs["stable"][sides, rungs],
            anchor_signed_Fz_N=obs["force"][sides, rungs, 2],
            unexpected_pair_count=len(obs["wrong"]),
            ordered_left=obs["ordered"][0, 0],
            right_digit_force_N=obs["digit_force"][1, 0],
            ext_force_max=max(abs(d.qfrc_applied).max(), abs(d.xfrc_applied).max()),
        )
        for k, v in record.items():
            rows[k].append(v)

    execute(m, env.data, archive, amplitude, measure)
    traces = {k: np.array(v) for k, v in rows.items()}
    bad = np.flatnonzero(
        ~traces["anchor_valid"].all(axis=1) | (traces["unexpected_pair_count"] > 0)
    )
    failed = int(bad[0])
    np.savez_compressed(
        OUT / (name + ".npz"),
        **traces,
        actuator_names=[m.actuator(i).name for i in actuators],
        digit_names=DIGIT_NAMES,
        anchors=["left_hand_7", "right_hand_7", "right_foot_3"],
    )
    return dict(
        parent_sha256=hashlib.sha256(command_path.read_bytes()).hexdigest(),
        launch_error_qpos=launch_error,
        seed_exact=True,
        failure={
            k: np.where(
                np.isfinite(traces[k][failed]), traces[k][failed], None
            ).tolist()
            for k in (
                "time_s",
                "digit_load_N",
                "digit_peak_contact_N",
                "contact_count",
                "ordered_left",
                "pad_tip_in_rung_m",
                "contact_normal_world",
                "anchor_slip_m_s",
                "anchor_signed_Fz_N",
                "anchor_valid",
                "torque_margin_Nm",
                "request_target_rad",
                "executed_target_rad",
                "encoder_rad",
                "right_digit_force_N",
                "unexpected_pair_count",
            )
        },
        first_slip_ms=(
            int(slip[0]) + BOUNDARY * 20
            if len(
                slip := np.flatnonzero((traces["anchor_slip_m_s"] >= 0.02).any(axis=1))
            )
            else None
        ),
        external_force_max=float(traces["ext_force_max"].max()),
        max_delta_rad=float(
            abs(traces["executed_target_rad"] - traces["nominal_target_rad"]).max()
        ),
    )


if __name__ == "__main__":
    results = {}
    for source, amplitude, key in (
        ("whole_body", 0.0, "nominal"),
        ("whole_body", 0.02, "ring"),
        ("advance", 0.0, "advance"),
    ):
        results[key] = record(source, amplitude, key)
        print(
            key,
            results[key]["failure"]["time_s"],
            results[key]["failure"]["digit_load_N"],
            flush=True,
        )
    (OUT / "comparison.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
