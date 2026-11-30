"""Compare second-foot target sequences at a shared, verified floating G6 state."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import mujoco
import numpy as np

from scripts.g1_o6_ascent_physics import DEFAULT_FIXTURE, LimbGap, prepare
from teleopit.sim.g1_o6.holding import COMMAND_RATE_RAD_S
from teleopit.sim.g1_o6.posture import world_vertices
from teleopit.sim.g1_o6_support.ascent_native_audit import ContactReader
from teleopit.sim.g1_o6_support.pose_contacts import FINGERS

DT = 0.02
PARENT = Path("docs/g1_o6/one_rung_ascent/left_foot_liftoff/whole_body/commands.npz")


def nominal(parent, count):
    """Append the saved next target and hold it beyond the last measured boundary."""
    rows = parent["ctrl"][:-1]
    tail = np.repeat(
        parent["continuation_ctrl"][None, :], max(0, count - len(rows)), axis=0
    )
    return np.concatenate([rows[:count], tail])


def compose(base, corrections, preceding):
    """Apply additive interventions before the native servo slew constraint."""
    requested = base.copy()
    for delta in corrections:
        requested += delta
    applied = np.empty_like(requested)
    limit = DT * COMMAND_RATE_RAD_S
    for i, row in enumerate(requested):
        applied[i] = np.where(
            np.abs(row - preceding) <= limit + 1e-14,
            row,
            np.clip(row, preceding - limit, preceding + limit),
        )
        preceding = applied[i]
    return applied


class FootInterval:
    """Actual collision-mesh extents in the destination tread frame."""

    def __init__(self, model, data, ids):
        self.body = model.body("left_ankle_roll_link").id
        self.rung = model.geom("left_ladder_rung_03").id
        self.half = model.geom_size[self.rung]
        vertices = [world_vertices(model, data, g) for g in sorted(ids)]
        points = (np.concatenate(vertices) - data.xpos[self.body]) @ data.xmat[
            self.body
        ].reshape(3, 3)
        self.points = points
        # The distal and proximal thirds follow the foot through yaw and pitch.
        begin, end = points[:, 0].min(), points[:, 0].max()
        self.toe = points[:, 0] >= end - (end - begin) / 3
        self.heel = points[:, 0] <= begin + (end - begin) / 3

    def read(self, d):
        world = self.points @ d.xmat[self.body].reshape(3, 3).T + d.xpos[self.body]
        xyz = (world - d.geom_xpos[self.rung]) @ d.geom_xmat[self.rung].reshape(3, 3)
        lo, hi = xyz.min(axis=0), xyz.max(axis=0)
        overlap = np.minimum(hi[:2], self.half[:2]) - np.maximum(lo[:2], -self.half[:2])
        relative_z = xyz[:, 2] - self.half[2]
        return [
            *overlap,
            relative_z.min(),
            relative_z[self.toe].min(),
            relative_z[self.heel].min(),
        ]


def fault(obs, phase, gap):
    for limb, k, rung in (
        ("left_hand", 0, 0),
        ("right_hand", 1, 0),
        ("right_foot", 3, 1),
    ):
        if not obs["stable"][k, rung]:
            return limb
    if obs["wrong"] or obs["peaks"][[0, 1, 3], [1, 1, 0]].max() >= 1:
        return "unintended_contact"
    if phase.endswith("traverse") and (gap < 0.005 or obs["touched"][2].any()):
        return "swing_clearance"
    return None


class NativeBranch:
    def __init__(self, parent, start):
        self.env, _ = prepare(None, DEFAULT_FIXTURE)
        self.model, self.checkpoint = self.env.model, self.env.data
        self.start = start
        self.prefix = parent["ctrl"][:start].copy()
        for command in self.prefix:
            self.checkpoint.ctrl[:] = command
            mujoco.mj_step(self.model, self.checkpoint, nstep=20)
            mujoco.mj_forward(self.model, self.checkpoint)
        np.testing.assert_array_equal(self.checkpoint.qpos, parent["qpos"][start])
        np.testing.assert_array_equal(self.checkpoint.qvel, parent["qvel"][start])
        self.reader = ContactReader(self.model)
        self.gap = LimbGap(self.model, 2)
        self.sole = FootInterval(self.model, self.checkpoint, self.gap.hand)
        self.pelvis = self.model.body("pelvis").id

    def sample(self, d, obs, t, gap):
        mujoco.mj_subtreeVel(self.model, d)
        overlap, lane, lowest, toe, heel = self.sole.read(d)
        return {
            "time_s": t,
            "fore_aft_overlap_m": overlap,
            "lateral_overlap_m": lane,
            "sole_height_above_top_m": lowest,
            "toe_height_above_top_m": toe,
            "heel_height_above_top_m": heel,
            "clearance_capped_30mm_m": gap,
            "sole_xyz_m": d.site("left_foot").xpos.copy(),
            "com_xyz_m": d.subtree_com[self.pelvis].copy(),
            "com_velocity_m_s": d.subtree_linvel[self.pelvis].copy(),
            "vertical_force_N": obs["force"][:, :, 2].sum(axis=1),
            "digit_force_N": obs["digit_force"][:, 0].copy(),
            "slip_m_s": obs["slip"].max(axis=1),
            "upper_left_foot_loaded": obs["stable"][2, 1],
            "source_left_foot_touched": obs["touched"][2, 0],
        }

    def validate(self, ctrl, phase):
        if ctrl.shape != (len(phase), self.model.nu) or len(phase) <= self.start:
            raise ValueError("At least one complete intervention interval is required")
        stages = ("left_foot_traverse", "left_foot_land", "left_foot_load")
        if not np.isin(phase[self.start :], stages).all():
            raise ValueError("This comparison requires a left-foot traverse or landing")
        change = np.diff(
            ctrl[self.start :], axis=0, prepend=self.checkpoint.ctrl[None, :]
        )
        if (
            not np.isfinite(ctrl).all()
            or np.max(abs(change)) > DT * COMMAND_RATE_RAD_S + 1e-12
        ):
            raise ValueError("Nonfinite target or native servo slew limit exceeded")
        np.testing.assert_array_equal(ctrl[: self.start], self.prefix)

    def trial(self, ctrl, phase):
        self.validate(ctrl, phase)
        d = mujoco.MjData(self.model)
        mujoco.mj_copyData(d, self.model, self.checkpoint)
        rows = defaultdict(list)
        failure = None
        for tick in range(self.start, len(ctrl)):
            d.ctrl[:] = ctrl[tick]
            for sub in range(20):
                t = round(tick * DT + sub * 0.001, 6)
                mujoco.mj_step(self.model, d)
                obs = self.reader.read(d)
                gap = self.gap.minimum(d)
                sample = self.sample(d, obs, t, gap)
                for key, value in sample.items():
                    rows[key].append(value)
                lost = fault(obs, phase[tick], gap)
                if lost:
                    failure = {
                        "time_s": t,
                        "first_gate": lost,
                        "unintended": obs["wrong"],
                        "missing_left_digits": [
                            name
                            for name, ok in zip(FINGERS, obs["ordered"][0, 0])
                            if not ok
                        ],
                        "missing_right_digits": [
                            name
                            for name, ok in zip(FINGERS, obs["ordered"][1, 0])
                            if not ok
                        ],
                    }
                    break
            if failure:
                break
            mujoco.mj_forward(self.model, d)
        trace = {key: np.asarray(values) for key, values in rows.items()}
        valid = len(trace["time_s"]) - int(failure is not None)
        trace["last_valid_index"] = valid - 1
        return summarize(trace, valid, failure), trace


def summarize(trace, valid, failure):
    if not valid:
        return {"first_failure": failure, "last_valid": None}
    i = valid - 1
    above = trace["sole_height_above_top_m"][:valid] >= 0.005
    overlap = trace["fore_aft_overlap_m"][:valid] > 0
    loaded = (
        trace["upper_left_foot_loaded"][:valid]
        & ~trace["source_left_foot_touched"][:valid]
    )
    edges = np.flatnonzero(np.diff(np.r_[False, loaded, False]))
    longest = int(max(edges[1::2] - edges[::2], default=0))
    values = {
        k: np.asarray(v[i]).tolist()
        for k, v in trace.items()
        if k != "last_valid_index"
    }
    return {
        "first_failure": failure,
        "last_valid": values,
        "above_front_edge": bool(above.any()),
        "overlap_with_clear_sole": bool((above & overlap).any()),
        "destination_contact": bool(loaded.any()),
        "max_consecutive_loaded_top_s": longest * 0.001,
        "minimum_loaded_digit_at_last_sample_N": float(trace["digit_force_N"][i].min()),
        "max_planted_foot_slip_m_s": float(trace["slip_m_s"][:valid, 3].max()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "matrix",
        type=Path,
        help="NPZ containing names, start_tick, ctrl_NAME and phase_NAME",
    )
    p.add_argument("--parent", type=Path, default=PARENT)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (
        np.load(args.matrix, allow_pickle=False) as trials,
        np.load(args.parent) as parent,
    ):
        stage = NativeBranch(parent, int(trials["start_tick"]))
        for name in trials["names"]:
            result, trace = stage.trial(trials["ctrl_" + name], trials["phase_" + name])
            np.savez_compressed(args.out / (name + ".npz"), **trace)
            (args.out / (name + ".json")).write_text(
                json.dumps(result, indent=2) + "\n"
            )
            print(name, result["first_failure"], flush=True)


if __name__ == "__main__":
    main()
