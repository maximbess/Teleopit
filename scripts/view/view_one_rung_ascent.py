"""Render the exported reference as synchronized whole-body and O6 close-up views."""

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from scripts.g1_o6_ascent_check import Motion, read_run
from teleopit.sim.g1_o6_support.ladder_campaign import file_hash


def native_clip(run):
    recording = json.loads((run / "ascent_recording.json").read_bytes())
    verification = json.loads((run / "ascent_verification.json").read_bytes())
    path = run / "ascent_commands.npz"
    if (
        file_hash(path) != recording["command_sha256"]
        or recording["recording_sha256"] != verification["recording_sha256"]
        or not verification["matches_recorded_state"]
    ):
        raise ValueError("The ascent archive and its native replay receipts disagree.")
    with np.load(path, allow_pickle=False) as archive:
        return archive["time"], archive["phase"], archive["qpos"]


def camera(distance, azimuth, elevation):
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    return cam


def camera_groups(model):
    """Keep ladder geometry in each close-up while hiding links outside its wrist."""
    full = model.geom_group.copy()
    pelvis = model.body("pelvis").id
    groups = [full]
    for side in ("left", "right"):
        detail = full.copy()
        for g, body in enumerate(model.geom_bodyid):
            if model.body_rootid[body] == pelvis and not model.body(
                body
            ).name.startswith((side + "_o6_", side + "_wrist_")):
                detail[g] = 5
        groups.append(detail)
    return groups


def annotated_frame(tiles, size, arrays, i, t):
    image = Image.fromarray(np.concatenate(tiles, axis=1))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 3 * size, 24), fill="#102027")
    draw.rectangle((0, size - 26, 3 * size, size), fill="#102027")
    titles = ("Whole body", "Left O6 and ladder", "Right O6 and ladder")
    rungs = arrays["support"][i]
    for k, title in enumerate(titles):
        draw.text((size * k + 8, 5), title, fill="white")
    draw.text(
        (8, size - 20),
        f"Kinematic reference   {t:.3f} s   {arrays['phase'][i]}",
        fill="white",
    )
    for k in range(2):
        rung = str(rungs[k]) if rungs[k] else "free"
        draw.text(
            (size * (k + 1) + 8, size - 20),
            f"Planned support: {rung}    Grip request: {arrays['grip'][i, k]:+.2f}",
            fill="white",
        )
    return np.asarray(image)


def render(run, output, fps=15):
    if fps <= 0:
        raise ValueError("FPS must be positive")
    model, arrays, _ = read_run(Path(run))
    motion = Motion(model, arrays)
    data = mujoco.MjData(model)
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    options.geomgroup[5] = 0
    options.sitegroup[:] = 0
    groups = camera_groups(model)
    cameras = [camera(2.7, 55, -6), camera(0.36, 38, -5), camera(0.36, -38, -5)]
    tips = [
        [
            model.body(f"{side}_o6_{short}_{finger}_distal").id
            for finger in ("thumb", "index", "middle", "ring", "pinky")
        ]
        for side, short in (("left", "lh"), ("right", "rh"))
    ]
    size = 400
    times = np.arange(motion.clock[0], motion.clock[-1] - 1e-9, 1 / fps)
    with (
        mujoco.Renderer(model, height=size, width=size) as renderer,
        imageio.get_writer(str(output), fps=fps, quality=8) as writer,
    ):
        for t in np.r_[times, motion.clock[-1]]:
            i, data.qpos[:] = motion.sample(t)
            mujoco.mj_forward(model, data)
            cameras[0].lookat[:] = data.body("pelvis").xpos + [0.12, 0.0, 0.08]
            for cam, hand in zip(cameras[1:], tips):
                cam.lookat[:] = np.mean(data.xpos[hand], axis=0)
            tiles = []
            for cam, group in zip(cameras, groups):
                model.geom_group[:] = group
                renderer.update_scene(data, camera=cam, scene_option=options)
                tiles.append(renderer.render().copy())
            writer.append_data(annotated_frame(tiles, size, arrays, i, t))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fps", type=float, default=15)
    parser.add_argument(
        "--viser", action="store_true", help="Loop the recorded native ascent in Viser."
    )
    parser.add_argument("--port", type=int, default=8012)
    args = parser.parse_args()
    if args.viser:
        from scripts.view.view_rung7_regrasp import show
        from teleopit.sim.g1_o6_support.ascent_launch import load_launch_model

        show(load_launch_model(), None, *native_clip(args.run), args.port)
        return
    print(render(args.run, args.output or args.run / "replay.mp4", args.fps))


if __name__ == "__main__":
    main()
