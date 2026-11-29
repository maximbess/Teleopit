"""Export synchronized loads, sole motion and clearances from an audited native replay."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from scripts.g1_o6_ascent_native_verify import load_recording
from scripts.g1_o6_ascent_physics import LimbGap
from teleopit.sim.g1_o6.posture import geom_clearance
from teleopit.sim.g1_o6_support.ascent_launch import load_launch_model
from teleopit.sim.g1_o6_support.ladder_campaign import file_hash


class SoleGeometry:
    """Eligible left-sole counterparts, ladder-only counterparts and source rung."""

    query_bound_m = 0.5

    def __init__(self, model):
        self.model = model
        self.pairs = LimbGap(model, 2)
        self.source = model.geom("left_ladder_rung_02").id
        self.groups = np.array(
            [
                np.ones(len(self.pairs.b), dtype=bool),
                ["ladder" in model.geom(int(b)).name for b in self.pairs.b],
                self.pairs.b == self.source,
            ]
        )

    def source_contacts(self, data):
        count = 0
        for contact in data.contact:
            a, b = map(int, contact.geom)
            count += (a == self.source and b in self.pairs.hand) or (
                b == self.source and a in self.pairs.hand
            )
        return count

    def lower_bounds(self, data):
        model = self.model
        rotation = data.geom_xmat.reshape(-1, 3, 3)
        centers = data.geom_xpos + np.einsum(
            "gij,gj->gi", rotation, model.geom_aabb[:, :3]
        )
        extent = np.einsum("gij,gj->gi", np.abs(rotation), model.geom_aabb[:, 3:])
        a, b = self.pairs.a, self.pairs.b
        lower = (abs(centers[a] - centers[b]) - extent[a] - extent[b]).max(axis=1)
        lower[model.geom_type[b] == mujoco.mjtGeom.mjGEOM_PLANE] = -np.inf
        return lower

    def clearance(self, data):
        # The wider query preserves clearances above 100 mm during traverse.
        best = np.full(3, self.query_bound_m)
        nearest = [("", "")] * 3
        lower = self.lower_bounds(data)
        for k in np.argsort(lower):
            if lower[k] >= best.max():
                break
            needed = self.groups[:, k] & (lower[k] < best)
            if not needed.any():
                continue
            a, b = int(self.pairs.a[k]), int(self.pairs.b[k])
            try:
                distance, _ = geom_clearance(
                    self.model, data, a, b, max_distance=self.query_bound_m
                )
            except ValueError:
                distance = 0.0
            improved = needed & (distance < best)
            best[improved] = distance
            for group in np.flatnonzero(improved):
                nearest[group] = (self.model.geom(a).name, self.model.geom(b).name)
        return best, nearest


def control_clock(indices):
    # The acquisition clock comprises 20 ms commands with 1 ms substeps.
    block, substep = np.divmod(indices, 20)
    return block * 0.02 + substep * 0.001


def measure_sole(trace):
    moving = np.flatnonzero(trace["moving"] == 2)
    lift = np.isin(trace["phase"], ("left_foot_lift", "left_foot_traverse"))
    if not lift.any():
        raise ValueError("The recording contains no left-foot lift or traverse")
    model = load_launch_model()
    data = mujoco.MjData(model)
    sole = SoleGeometry(model)
    counts, gaps, pairs, locations = [], [], [], []
    for i in moving:
        # The pose was measured during simulation and matched by independent
        # reintegration. Only geometry is reconstructed at this stage.
        data.qpos[:] = trace["qpos"][i]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_collision(model, data)
        counts.append(sole.source_contacts(data))
        if lift[i]:
            distances, nearest = sole.clearance(data)
            gaps.append(distances)
            pairs.append(nearest)
            locations.append(
                [
                    data.site("left_foot").xpos.copy(),
                    data.site("right_foot").xpos.copy(),
                    data.body("pelvis").xpos.copy(),
                ]
            )
    positions = np.asarray(locations)
    gap = np.asarray(gaps)
    return {
        "left_shift_time_s": control_clock(moving),
        "left_source_contact_count": np.asarray(counts),
        "lift_time_s": control_clock(np.flatnonzero(lift)),
        "lift_left_sole_world_xyz_m": positions[:, 0],
        "lift_right_sole_world_xyz_m": positions[:, 1],
        "lift_pelvis_world_xyz_m": positions[:, 2],
        "lift_minimum_eligible_clearance_m": gap[:, 0],
        "lift_minimum_ladder_clearance_m": gap[:, 1],
        "lift_source_rung_clearance_m": gap[:, 2],
        "lift_nearest_geom_pairs": np.asarray(pairs),
    }


def verified_inputs(run, verification, video):
    receipt = json.loads(verification.read_bytes())
    frames = json.loads(video.with_suffix(".json").read_bytes())
    measurements = verification.with_name("native_measurements.npz")
    expected = [
        (run / "physics.npz", receipt["recording_sha256"]),
        (measurements, receipt["measurements_sha256"]),
        (verification, frames["verification_sha256"]),
        (video, frames["video_sha256"]),
    ]
    if (
        not receipt["matches_recorded_state"]
        or frames["recording_sha256"] != receipt["recording_sha256"]
    ):
        raise ValueError("Video and independently checked native recording disagree")
    if any(file_hash(path) != digest for path, digest in expected):
        raise ValueError("Native timeline input hash mismatch")
    return receipt, frames, measurements


def export(run, verification, video, output):
    receipt, frames, metrics = verified_inputs(run, verification, video)
    trace = load_recording(run)
    geometry = measure_sole(trace)
    with np.load(metrics, allow_pickle=False) as m:
        if not np.array_equal(m["time"], trace["time"]):
            raise ValueError("Independent support and trajectory clocks disagree")
        expected = m["touched"][trace["moving"] == 2, 2, 0]
        if not np.array_equal(geometry["left_source_contact_count"] > 0, expected):
            raise ValueError(
                "Reconstructed contact counts disagree with native contacts"
            )
        forces = m["force"][:, :, :, 2].sum(axis=2)
        gap = m["gap"]
    np.savez_compressed(
        output,
        time_s=trace["time"],
        phase=trace["phase"],
        moving=trace["moving"],
        support_order=np.array(receipt["support_order"]),
        planned_rung=trace["support"],
        measured_rung=trace["measured_rung"],
        world_fz_N=forces,
        grasp=trace["grasp"],
        slip_m_s=trace["slip"],
        moving_minimum_clearance_capped_30mm_m=gap,
        **geometry,
        video_native_sample=np.asarray(frames["native_frames"]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--verification", required=True, type=Path)
    p.add_argument("--video", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    export(args.run, args.verification, args.video, args.out)
    print(file_hash(args.out))


if __name__ == "__main__":
    main()
