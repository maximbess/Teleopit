"""Rebuild the two left-foot scratch IK corridors at the archived 18.820 s boundary."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from teleopit.sim.g1_o6_support.ascent import DT
from teleopit.sim.g1_o6_support.ascent_launch import DEFAULT_FIXTURE, load_launch_model
from teleopit.sim.g1_o6_support.ascent_toe_landing import ToeLanding
from teleopit.sim.g1_o6_support.ladder_campaign import file_hash

ARCHIVE = DEFAULT_FIXTURE.parent / "left_foot_liftoff" / "whole_body" / "commands.npz"
START = 941
# Tread-frame site waypoints in metres (XYZ relative to leading edge/centre/top)
# and intrinsic pitch/yaw in degrees. Terminal yaw turns the knee past rung 4.
DESCENT = (
    (-0.004026, 0.145, 0.05895, 20, 75),
    (0.005974, 0.145, 0.02795, 9, 80),
    (0.005974, 0.145, 0.01155, 7, 80),
)
ROUTES = {
    "lift_first": (
        (-0.149026, 0.14, -0.13205, 10, 70),
        (-0.139026, 0.145, 0.05895, 29, 74),
        *DESCENT,
    ),
    "lift_advance": (
        (-0.135026, 0.138, -0.11605, 1, 8),
        (-0.122026, 0.14, -0.08305, 10, 65),
        (-0.104026, 0.145, -0.01005, 23, 75),
        (-0.054026, 0.145, 0.05095, 25, 76),
        *DESCENT,
    ),
}


class SwingIK:
    def __init__(self, model, qpos):
        self.model = model
        self.data = mujoco.MjData(model)
        self.data.qpos[:] = qpos
        self.motors = ToeLanding.leg_actuators(model, "left")
        joints = model.actuator_trnid[self.motors, 0]
        self.addr, self.dofs = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
        self.bounds = model.jnt_range[joints].T
        self.site = model.site("left_foot").id
        self.joints0 = qpos[self.addr].copy()
        self.jac = np.zeros((6, model.nv))
        mujoco.mj_kinematics(model, self.data)
        tread = model.geom("left_ladder_rung_03")
        self.frame = self.data.geom_xmat[tread.id].reshape(3, 3).copy()
        self.origin = self.data.geom_xpos[tread.id] + self.frame @ [
            -tread.size[0],
            0,
            tread.size[2],
        ]

    def pose(self, joints):
        self.data.qpos[self.addr] = joints
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def waypoint(self, point):
        target = self.origin + self.frame @ point[:3]
        pitch, yaw = point[3:]
        attitude = Rotation.from_matrix(self.frame) * Rotation.from_euler(
            "ZYX", [yaw, pitch, 0], degrees=True
        )

        def residual(joints):
            self.pose(joints)
            attitude_now = Rotation.from_matrix(
                self.data.site_xmat[self.site].reshape(3, 3)
            )
            return np.r_[
                self.data.site_xpos[self.site] - target,
                0.2 * (attitude_now * attitude.inv()).as_rotvec(),
            ]

        def jacobian(joints):
            self.pose(joints)
            mujoco.mj_jacSite(
                self.model, self.data, self.jac[:3], self.jac[3:], self.site
            )
            return np.r_[self.jac[:3, self.dofs], 0.2 * self.jac[3:, self.dofs]]

        fit = least_squares(
            residual, self.joints0, jac=jacobian, bounds=self.bounds, gtol=1e-13
        )
        if np.linalg.norm(fit.fun) > 1e-7:
            raise ValueError(f"Unreached IK waypoint {point}: {fit.fun}")
        return fit.x


def commands(source, ik, route):
    knots = [ik.joints0, *(ik.waypoint(point) for point in route)]
    poses, stages, stops = [knots[0]], [], []
    for k, (start, end) in enumerate(zip(knots, knots[1:])):
        # Quintic peak slope 1.875. Leave 10% headroom beneath the motor rate.
        ticks = max(int(np.ceil(1.875 * max(abs(end - start)) / (0.9 * DT))), 22)
        u = np.arange(1, ticks + 1) / ticks
        blend = u**3 * (10 + u * (6 * u - 15))
        poses.extend(start + blend[:, None] * (end - start))
        stages.extend(["land" if k == len(route) - 1 else "traverse"] * ticks)
        stops.append(len(poses) - 1)
    poses = np.array(poses)
    time = source["time"][START] + np.arange(len(poses)) * DT
    ctrl = np.array(
        [
            source["ctrl"][k]
            if k < len(source["time"]) - 1
            else source["continuation_ctrl"]
            for k in range(START, START + len(poses))
        ]
    )
    preload = source["ctrl"][START - 1, ik.motors] - ik.joints0
    ctrl[:, ik.motors] = np.clip(poses + preload, *ik.bounds)
    previous = source["ctrl"][START - 1]
    if np.max(abs(np.diff(ctrl, axis=0, prepend=previous[None, :]))) > DT + 1e-12:
        raise ValueError("Exceeded the 1 rad/s command rate")
    qpos = np.tile(source["qpos"][START], (len(time), 1))
    qpos[:, ik.addr] = poses
    return dict(
        time=time,
        ctrl=ctrl,
        qpos=qpos,
        stage=np.array([*stages, "land"]),
        waypoint_index=np.array(stops),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(ARCHIVE) as archive:
        source = dict(archive)
    ik = SwingIK(load_launch_model(), source["qpos"][START])
    receipt = {
        "parent": "e65749bc941c23b1d69f6154e821f20d4a12ff18",
        "source_sha256": file_hash(ARCHIVE),
        "start_index": START,
        "routes": {},
    }
    for name, route in ROUTES.items():
        path = args.out / (name + ".npz")
        np.savez_compressed(path, **commands(source, ik, route))
        receipt["routes"][name] = file_hash(path)
    (args.out / "commands.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
