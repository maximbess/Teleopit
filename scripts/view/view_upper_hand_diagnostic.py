"""Render the independently initialized upper hand trial with its audited contacts."""

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.g1_o6_ascent_physics import prepare
from scripts.g1_o6_upper_hand_diagnostic import DIAGNOSTIC
from scripts.view.view_native_ascent import SIZE, Cameras
from teleopit.sim.g1_o6_support.ascent_launch import DEFAULT_FIXTURE, load_launch_model
from teleopit.sim.g1_o6_support.ladder_campaign import file_hash

FPS = 25


def frame(pixels, phase, t, measurements, sample, receipt):
    image = Image.new("RGB", (3 * SIZE, 560), "#102127")
    image.paste(Image.fromarray(pixels), (0, 74))
    draw = ImageDraw.Draw(image)
    head = ImageFont.load_default(size=22)
    body = ImageFont.load_default(size=15)
    draw.text((12, 5), "Upper hand-transfer diagnostic", font=head, fill="#f2f4f4")
    draw.text(
        (12, 33),
        "Elevated initialization with both feet on rung 3",
        font=body,
        fill="#b9cbd0",
    )
    for k, name in enumerate(
        ("Native floating simulation", "Left O6 hand", "Right O6 hand")
    ):
        draw.text((k * SIZE + 12, 53), name, font=body, fill="#d4edf0")
    draw.text(
        (12, 478),
        f"{t:06.3f} s    {phase.replace('_', ' ').capitalize()}",
        font=body,
        fill="#f2f4f4",
    )
    if t >= 1.807:
        draw.text(
            (434, 478),
            "Left source grasp lost at 1.807 s during right-hand release",
            font=body,
            fill="#ffb6a6",
        )
    stable = measurements["stable"][sample]
    force = measurements["fz"][sample].sum(axis=1)
    for k, (name, origin) in enumerate(
        zip(("LH", "RH", "LF", "RF"), (7, 7, 2, 2), strict=True)
    ):
        rungs = origin + np.flatnonzero(stable[k])
        label = f"rung {rungs[0]}" if len(rungs) else "unconfirmed"
        draw.text(
            (k * 300 + 12, 506),
            f"{name}   {label}    {force[k]:+.2f} N",
            font=body,
            fill="#d5ebdd" if len(rungs) else "#ffd9a3",
        )
    if t >= 31.813:
        mean = receipt["terminal_two_seconds"]["fz_mean_N"]
        message = "Final 2 s mean upward force     " + "     ".join(
            f"{s} {f:.2f} N"
            for s, f in zip(("LH", "RH", "LF", "RF"), mean, strict=True)
        )
    else:
        message = "RH transfers from rung 7 to 8 first, followed by LH. Forces are signed upward."
    draw.text((12, 535), message, font=body, fill="#bdcbd0")
    return np.asarray(image)


def render(measurements, out):
    path = DIAGNOSTIC
    receipt = json.loads(path.with_name("receipt.json").read_text())
    if file_hash(path) != receipt["commands_sha256"]:
        raise ValueError("upper diagnostic commands differ from the receipt")
    with np.load(path, allow_pickle=False) as source:
        trial = dict(source)
    with np.load(measurements, allow_pickle=False) as source:
        measured = {k: source[k] for k in ("fz", "stable")}
    if len(measured["stable"]) != len(trial["ctrl"]) * 20:
        raise ValueError("upper diagnostic measurements have a different duration")
    np.testing.assert_allclose(
        measured["fz"][-1, :, 1],
        receipt["terminal_two_seconds"]["fz_last_N"],
        atol=1e-9,
    )
    env, _ = prepare(None, DEFAULT_FIXTURE)
    model = env.model
    addr = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    preload = env.data.ctrl - env.data.qpos[addr]
    data = mujoco.MjData(model)
    data.qpos[:] = trial["recorded_qpos"][0]
    data.ctrl[:] = data.qpos[addr] + preload
    mujoco.mj_forward(model, data)
    visual = load_launch_model()
    view = mujoco.MjData(visual)
    cameras = Cameras(visual)
    last = len(trial["ctrl"]) - 1
    out.parent.mkdir(exist_ok=True, parents=True)
    with (
        mujoco.Renderer(visual, height=SIZE, width=SIZE) as renderer,
        imageio.get_writer(
            out, fps=FPS, codec="libx264", quality=7, macro_block_size=16
        ) as writer,
    ):
        for k, command in enumerate(trial["ctrl"]):
            np.testing.assert_allclose(
                data.qpos, trial["recorded_qpos"][k], atol=1e-8, rtol=0
            )
            data.ctrl[:] = command
            if k == last:
                mujoco.mj_step(model, data, nstep=19)
            if (k % 2 == 0 and k != last - 1) or k == last:
                sample = k * 20 + (19 if k == last else 0)
                view.qpos[:] = data.qpos
                mujoco.mj_forward(visual, view)
                pixels = cameras.render(visual, view, renderer)
                writer.append_data(
                    frame(
                        pixels,
                        str(trial["phase"][k]),
                        sample * 0.001,
                        measured,
                        sample,
                        receipt,
                    )
                )
            mujoco.mj_step(model, data, nstep=1 if k == last else 20)
            mujoco.mj_forward(model, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    render(args.measurements, args.out)


if __name__ == "__main__":
    main()
