"""Render native G6 physics samples with synchronized hand views and support loads."""

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from scripts.g1_o6_liftoff_timeline import SoleGeometry
from scripts.view.view_one_rung_ascent import camera, camera_groups
from teleopit.sim.g1_o6_support.ascent_launch import load_launch_model
from teleopit.sim.g1_o6_support.ascent_native_audit import END, START
from teleopit.sim.g1_o6_support.guards import CRITERIA
from teleopit.sim.g1_o6_support.ladder_campaign import file_hash
from teleopit.sim.g1_o6_support.pose_contacts import LOADED_N
from teleopit.sim.g1_o6_support.regrasp_measure import SUPPORTS

SIZE = 400


def native_inputs(run, receipt):
    r = json.loads(receipt.read_bytes())
    if not r["matches_recorded_state"]:
        raise ValueError(
            "The recording does not match the independently integrated native states"
        )
    path = run / "physics.npz"
    measurements = receipt.with_name("native_measurements.npz")
    if (
        file_hash(path) != r["recording_sha256"]
        or file_hash(measurements) != r["measurements_sha256"]
    ):
        raise ValueError("Native trace and verification hashes disagree")
    with np.load(path, allow_pickle=False) as a:
        trace = {k: a[k] for k in ("time", "phase", "qpos")}
    with np.load(measurements, allow_pickle=False) as a:
        if not np.array_equal(trace["time"], a["time"]):
            raise ValueError("Measurement clock mismatch")
        trace.update({k: a[k] for k in ("force", "loaded", "stable", "touched", "gap")})
    return r, trace


class Cameras:
    def __init__(self, m, foot_detail=False):
        self.groups = camera_groups(m)
        self.foot_detail = foot_detail
        self.cameras = [
            camera(2.7, 55, -6),
            camera(0.36, 38, -5),
            camera(0.36, -38, -5),
        ]
        self.options = mujoco.MjvOption()
        self.options.geomgroup[[3, 5]] = 0
        if foot_detail:
            self.groups[2] = self.groups[0]
            self.cameras[2] = camera(0.83, -67, -9)
        self.options.sitegroup[:] = 0
        self.digits = [
            [
                m.body(f"{s}_o6_{short}_{g}_distal").id
                for g in ("thumb", "index", "middle", "ring", "pinky")
            ]
            for s, short in (("left", "lh"), ("right", "rh"))
        ]

    def render(self, m, d, renderer):
        self.cameras[0].lookat[:] = d.body("pelvis").xpos + [0.12, 0.0, 0.08]
        for cam, hand in zip(self.cameras[1:], self.digits):
            cam.lookat[:] = np.mean(d.xpos[hand], axis=0)
        if self.foot_detail:
            foot = d.site("left_foot").xpos
            tread = d.geom("left_ladder_rung_03").xpos
            self.cameras[2].lookat[:] = (foot + tread) * 0.5
            self.cameras[2].lookat[1] = foot[1]
        pictures = []
        for cam, groups in zip(self.cameras, self.groups):
            m.geom_group[:] = groups
            renderer.update_scene(d, camera=cam, scene_option=self.options)
            pictures.append(renderer.render().copy())
        return np.concatenate(pictures, axis=1)


def finger_caption(run, recording_sha256, audit):
    """Only show full-run peaks from the commands used for this recording."""
    recording = json.loads((run / "recording.json").read_bytes())
    report = json.loads(audit.read_bytes())
    if (
        recording["recording_sha256"] != recording_sha256
        or recording["command_sha256"] != report["command_sha256"]
    ):
        raise ValueError("The hand-load audit comes from a different run")
    limits = report["finger_limits"]
    force = limits["left_pinky_peak_resultant_N"]["value"]
    excursion = limits["right_thumb_peak_excursion_deg"]["value"]
    return (
        f"Full-run peaks    Left little finger {force:.3f} N"
        f"    Right thumb overtravel {excursion:.3f}°"
    )


def panel(pixels, trace, i, receipt, foot_detail=False, finger_label=""):
    image = Image.new("RGB", (3 * SIZE, 480), "#16242b")
    image.paste(Image.fromarray(pixels), (0, 24))
    d = ImageDraw.Draw(image)
    for k, title in enumerate(
        (
            "Native physics",
            "Left O6 and ladder",
            "Left foot and tread 3" if foot_detail else "Right O6 and ladder",
        )
    ):
        d.text((k * SIZE + 9, 5), title, fill="white")
    t = trace["time"][i]
    phase = trace["phase"][i]
    d.text((9, 428), f"{t:.3f} s   {phase}", fill="white")
    labels = ("LH", "RH", "LF", "RF")
    for k, label in enumerate(labels):
        rungs = np.array([START[k], END[k]])[trace["loaded"][i, k]]
        rung = "/".join(str(x) for x in rungs) or "air"
        fz = trace["force"][i, k, :, 2].sum()
        state = (
            ("grasp" if k < 2 else "plant")
            if trace["stable"][i, k].any()
            else "unconfirmed"
        )
        d.text(
            (k * 300 + 9, 451),
            f"{label}  {rung}    Fz {fz:+.2f} N    {state}",
            fill="#dbedf1",
        )
    detail, color = verdict_label(receipt, t)
    d.text((610, 428), detail, fill=color)
    d.text((9, 466), unfinished_shift_label(trace, i, receipt), fill="#edc09d")
    if finger_label:
        d.text((610, 466), finger_label, fill="white")
    return np.asarray(image)


def unfinished_shift_label(trace, i, receipt):
    for row in receipt["transfers"]:
        limb = row["limb"]
        phase = trace["phase"][i]
        if row["complete"] or phase not in (
            limb + "_shift",
            limb + "_lift",
            limb + "_traverse",
        ):
            continue
        k = SUPPORTS.index(limb)
        force = trace["force"][i, k, 0, 2]
        name = limb.replace("_", " ").capitalize()
        touching = trace["touched"][i, k, 0]
        if phase == limb + "_shift":
            return source_load_label(row, name, force, touching)
        if touching:
            return f"{name} still touches rung {row['source_rung']} at {force:.1f} N."
        return f"{name} has left rung {row['source_rung']}. Certified clearance at least {1000 * trace['gap'][i]:.1f} mm."
    return ""


def source_load_label(row, name, force, touching):
    rung = row["source_rung"]
    threshold = max(
        LOADED_N, (1 - CRITERIA.unload_reduction) * abs(row["initial_source_fz_N"])
    )
    if not touching:
        return f"{name} has no contact with rung {rung}. Source load {force:.1f} N."
    if abs(force) <= threshold:
        return f"{name} still touches rung {rung} at {force:.1f} N, below the {threshold:.1f} N unload threshold."
    return f"{name} carries {force:.1f} N on rung {rung}. Unload threshold {threshold:.1f} N."


def verdict_label(receipt, t):
    fault = receipt["first_failure"]
    if fault and fault["check"] == "missing_two_second_terminal_window":
        confirmed = sum(
            row["complete"] and row["events_s"]["destination_confirmed"] <= t
            for row in receipt["transfers"]
        )
        return f"INCOMPLETE ASCENT    {confirmed}/4 transfers confirmed", "#edc09d"
    if fault:
        missing = ", ".join(fault.get("missing_ordered_digits", ()))
        reason = (
            f"lost {missing} contact" if missing else fault["check"].replace("_", " ")
        )
        detail = f"FAIL at {fault['time_s']:.3f} s   {fault['limb'].replace('_', ' ')}   {reason}"
        color = "#ff937d" if t + 1e-9 >= fault["time_s"] else "#edc09d"
    else:
        detail = receipt["verdict"] + "   " + receipt["mode"]
        color = "#a9e8bc"
    return detail, color


def frame_scenery(model, data, trace, i, sole):
    data.qpos[:] = trace["qpos"][i]
    mujoco.mj_kinematics(model, data)
    # Rendering uses inertial-frame positions from mj_comPos.
    mujoco.mj_comPos(model, data)
    mujoco.mj_camlight(model, data)
    if sole and trace["phase"][i] in ("left_foot_lift", "left_foot_traverse"):
        distances, _ = sole.clearance(data)
        trace["gap"][i] = distances[0]


def render(
    run,
    verification,
    out,
    fps=15,
    wide_clearance=False,
    *,
    foot_detail=False,
    hand_load_audit=None,
):
    run, verification, out = map(Path, (run, verification, out))
    if fps <= 0:
        raise ValueError("Frame rate must be positive")
    r, a = native_inputs(run, verification)
    finger_label = (
        finger_caption(run, r["recording_sha256"], Path(hand_load_audit))
        if hand_load_audit
        else ""
    )
    clock = a["time"]
    model = load_launch_model()
    data = mujoco.MjData(model)
    sole = SoleGeometry(model) if wide_clearance else None
    cams = Cameras(model, foot_detail)
    # Select native presolver states on the 1 ms clock. The exact final observation
    # is always shown, including failures between video frame times.
    times = np.r_[np.arange(clock[0], clock[-1] - 1e-10, 1 / fps), clock[-1]]
    frames = np.searchsorted(clock, times + 1e-10, side="right") - 1
    with (
        mujoco.Renderer(model, height=SIZE, width=SIZE) as renderer,
        imageio.get_writer(str(out), fps=fps, quality=8) as writer,
    ):
        for i in frames:
            frame_scenery(model, data, a, i, sole)
            writer.append_data(
                panel(
                    cams.render(model, data, renderer),
                    a,
                    i,
                    r,
                    foot_detail,
                    finger_label,
                )
            )
    meta = {
        "recording_sha256": r["recording_sha256"],
        "video_sha256": file_hash(out),
        "verification_sha256": file_hash(verification),
        "mode": r["mode"],
        "failure": r["first_failure"],
        "fps": fps,
        "views": [
            "whole_body",
            "left_hand",
            "left_foot_and_tread_3" if foot_detail else "right_hand",
        ],
        "frames": len(frames),
        "native_frames": frames.tolist(),
        "final_native_sample": int(frames[-1]),
        "final_native_time_s": float(clock[-1]),
        "final_fz_N": a["force"][-1, :, :, 2].sum(axis=1).tolist(),
        "wide_left_sole_query_bound_m": sole.query_bound_m if sole else None,
        "method": "Original recorded native qpos; signed force from independent contact solver replay. Each view shows the same native sample.",
    }
    if hand_load_audit:
        meta["hand_load_audit_sha256"] = file_hash(hand_load_audit)
        meta["finger_caption"] = finger_label
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--verification", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fps", type=float, default=15)
    p.add_argument(
        "--hand-load-audit",
        type=Path,
        help="Show the measured full-run finger force and thumb excursion.",
    )
    p.add_argument(
        "--foot-detail",
        action="store_true",
        help="Show the moving left sole and tread 3 in the third synchronized camera.",
    )
    p.add_argument(
        "--wide-clearance",
        action="store_true",
        help="Measure displayed left-sole clearances with a 500 mm query bound.",
    )
    args = p.parse_args()
    print(
        render(
            args.run,
            args.verification,
            args.out,
            args.fps,
            args.wide_clearance,
            foot_detail=args.foot_detail,
            hand_load_audit=args.hand_load_audit,
        )["video_sha256"]
    )


if __name__ == "__main__":
    main()
