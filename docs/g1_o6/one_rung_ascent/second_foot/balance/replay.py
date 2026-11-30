"""Replay the three-support balance controls from the original G6 lower launch."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import mujoco
import numpy as np

from scripts.g1_o6_ascent_physics import DEFAULT_FIXTURE, LimbGap, prepare
from teleopit.sim.g1_o6_support.ascent_native_audit import ContactReader
from teleopit.sim.g1_o6_support.ladder_campaign import file_hash
from teleopit.sim.g1_o6_support.pose_contacts import FINGERS

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "left_foot_liftoff/whole_body/commands.npz"
CONFIG = json.loads((HERE / "config.json").read_text())
SITES = ["right_foot", "left_foot"] + [
    f"{side}_{digit}_distal_tip"
    for side in ("left_o6_lh", "right_o6")
    for digit in FINGERS
]


def make_controls(stream, actuators, variant):
    time = np.arange(1010) * 0.02
    baseline = np.repeat(stream["continuation_ctrl"][None], len(time), axis=0)
    baseline[: len(stream["ctrl"]) - 1] = stream["ctrl"][:-1]
    start = variant["start_s"]
    x = np.clip((time - start) / variant["rise_s"], 0, 1)
    requested = baseline.copy()
    requested[:, actuators] += np.outer(x**2 * (3 - 2 * x), variant["offset_rad"])
    actual = baseline.copy()
    for tick in range(round(start / 0.02) + 1, len(time)):
        previous = actual[tick - 1, actuators]
        actual[tick, actuators] = previous + np.clip(
            requested[tick, actuators] - previous, -0.02, 0.02
        )
    if np.max(abs(np.diff(actual, axis=0))) > 0.0200000001:
        raise ValueError("Full servo command slew exceeded 1 rad/s")
    return time, baseline, requested, actual


class HandContactReader(ContactReader):
    """Keep the normal component of each loaded digit reaction in world axes."""

    def read(self, data):
        self.normal_reactions = np.zeros((2, len(FINGERS), 3))
        return super().read(data)

    def add_loaded(self, patches, data, contact, a, b, limb, rung, sign, wrench):
        super().add_loaded(patches, data, contact, a, b, limb, rung, sign, wrench)
        digit = self.groups[b]
        if limb < 2 and rung == 0 and digit in FINGERS:
            normal = sign * contact.frame[:3]
            self.normal_reactions[limb, FINGERS.index(digit)] += wrench[0] * normal


class Measurements:
    def __init__(self, model, ids):
        self.model = model
        self.ids = ids
        self.reader = HandContactReader(model)
        self.gap = LimbGap(model, 2)
        self.pelvis = model.body("pelvis").id
        self.sites = [model.site(name).id for name in SITES]
        self.limits = model.actuator_forcerange[ids]

    def read(self, data, time, request):
        mujoco.mj_subtreeVel(self.model, data)
        obs = self.reader.read(data)
        force = data.actuator_force[self.ids].copy()
        return dict(
            time_s=time,
            com_m=data.subtree_com[self.pelvis].copy(),
            com_velocity_m_s=data.subtree_linvel[self.pelvis].copy(),
            site_world_m=data.site_xpos[self.sites].copy(),
            right_foot_orientation_world=data.site_xmat[self.sites[0]].copy(),
            signed_world_reaction_N=obs["force"].sum(axis=1),
            slip_m_s=obs["slip"].max(axis=1),
            digit_normal_N=obs["digit_force"][:, 0],
            digit_loaded_world_normal_reaction_N=self.reader.normal_reactions,
            anchored_stable=obs["stable"][[0, 1, 3], [0, 0, 1]],
            unintended_loaded_count=len(obs["wrong"]),
            swing_clearance_m=self.gap.minimum(data) if time >= 17.94 else np.nan,
            source_or_destination_contact=obs["touched"][2],
            requested_roll_ctrl_rad=request,
            executed_roll_ctrl_rad=data.ctrl[self.ids].copy(),
            actual_roll_torque_Nm=force,
            roll_torque_margin_Nm=np.minimum(
                force - self.limits[:, 0], self.limits[:, 1] - force
            ),
        )


def compare_boundary(data, stream, tick):
    qp = np.max(abs(data.qpos - stream["qpos"][tick]))
    qv = np.max(abs(data.qvel - stream["qvel"][tick]))
    if qp > 1e-7 or qv > 1e-5:
        raise ValueError(
            f"Unchanged command boundary {tick} disagrees with parent: {qp}, {qv}"
        )


def record(label, out):
    variant = CONFIG["variants"][label]
    if file_hash(SOURCE) != CONFIG["parent_command_sha256"]:
        raise ValueError("Parent command SHA-256 differs")
    env, _ = prepare(None, DEFAULT_FIXTURE)
    model, data = env.model, env.data
    ids = [model.actuator(name).id for name in CONFIG["actuators"]]
    measure = Measurements(model, ids)
    with np.load(SOURCE) as archive:
        stream = dict(archive)
    time, baseline, request, executed = make_controls(stream, ids, variant)
    if "delta_file" in variant:
        np.savez_compressed(
            out / variant["delta_file"], time=time, delta=executed - baseline
        )
    clock = min(17.6, variant["start_s"])
    rows = defaultdict(list)
    for tick in range(990):
        if tick <= round(variant["start_s"] / 0.02):
            compare_boundary(data, stream, tick)
        data.ctrl[:] = executed[tick]
        if tick < round(clock / 0.02):
            mujoco.mj_step(model, data, nstep=20)
        else:
            for sub in range(20):
                mujoco.mj_step(model, data)
                t = round(tick * 0.02 + sub * 0.001, 3)
                for key, value in measure.read(data, t, request[tick, ids]).items():
                    rows[key].append(value)
        mujoco.mj_forward(model, data)
    np.savez_compressed(
        out / f"{label}.npz",
        **rows,
        site_order=SITES,
        roll_actuator_order=CONFIG["actuators"],
        digit_order=FINGERS,
        reaction_order=["left_hand", "right_hand", "left_foot", "right_foot"],
        anchor_order=["left_hand", "right_hand", "right_foot"],
    )
    print(label, file_hash(out / f"{label}.npz"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "variants", nargs="*", help="Defaults to all named variants"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for label in args.variants or CONFIG["variants"]:
        record(label, args.out)
