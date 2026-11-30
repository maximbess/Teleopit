"""Run early left-leg-only feedback in the live tread frame from the measured native prefix."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation

from scripts.g1_o6_second_foot_matrix import DT, NativeBranch, fault, nominal, summarize
from scripts.g1_o6_second_foot_routes import ARCHIVE, ROUTES
from teleopit.sim.g1_o6_support.ascent_toe_landing import ToeLanding
from teleopit.sim.g1_o6_support.ladder_campaign import file_hash

START = 897


class LiveSwing:
    def __init__(self, model, d):
        self.model = model
        self.site = model.site("left_foot").id
        self.ids = ToeLanding.leg_actuators(model, "left")
        joints = model.actuator_trnid[self.ids, 0]
        self.addr, self.dofs = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
        self.bounds = model.jnt_range[joints].T
        tread = model.geom("left_ladder_rung_03")
        self.frame = d.geom_xmat[tread.id].reshape(3, 3).copy()
        self.origin = d.geom_xpos[tread.id] + self.frame @ [
            -tread.size[0],
            0,
            tread.size[2],
        ]
        self.rotation = Rotation.from_matrix(d.site_xmat[self.site].reshape(3, 3))
        self.jac = np.zeros((6, model.nv))
        self.update_jacobian(d)
        twist0 = self.jac @ d.qvel
        first = (d.site_xpos[self.site] - self.origin) @ self.frame
        # Use the early backward velocity to retract below the leading edge;
        # then join the verified lift-and-advance corridor.
        goals = [
            (-0.130026, 0.108, -0.19205, 2, -8),
            (-0.134026, 0.125, -0.15105, 2, -3),
            *ROUTES["lift_advance"],
        ]
        times = [0.0, 0.48, 0.90, 1.56, 3.80, 4.64, 5.36, 5.80, 6.24, 6.68]
        points = np.array([first, *(p[:3] for p in goals)])
        velocities = np.zeros_like(points)
        velocities[0] = twist0[:3] @ self.frame
        self.position = CubicHermiteSpline(times, points, velocities)
        rotvec = [np.zeros(3)]
        for _, _, _, pitch, yaw in goals:
            goal = Rotation.from_matrix(self.frame) * Rotation.from_euler(
                "ZYX", [yaw, pitch, 0], degrees=True
            )
            rotvec.append((goal * self.rotation.inv()).as_rotvec())
        rates = np.zeros_like(rotvec)
        rates[0] = twist0[3:]
        self.orientation = CubicHermiteSpline(times, rotvec, rates)
        self.initial_world_twist = twist0
        self.end_time = times[-1]

    def update_jacobian(self, d):
        mujoco.mj_jacSite(self.model, d, self.jac[:3], self.jac[3:], self.site)

    def target(self, t):
        relative = min(t, self.end_time)
        p = self.origin + self.frame @ self.position(relative)
        v = self.frame @ self.position(relative, 1)
        r = Rotation.from_rotvec(self.orientation(relative)) * self.rotation
        # World angular velocity from the relative orientation over a small time interval.
        h = 1e-5
        next_rotation = (
            Rotation.from_rotvec(self.orientation(min(relative + h, self.end_time)))
            * self.rotation
        )
        w = (
            (next_rotation * r.inv()).as_rotvec() / h
            if t
            else self.initial_world_twist[3:]
        )
        return p, r, np.r_[v, w]

    def command(self, d, t, baseline, archived_q, gain):
        self.update_jacobian(d)
        pos, rot, vel = self.target(t)
        current = Rotation.from_matrix(d.site_xmat[self.site].reshape(3, 3))
        error = np.r_[pos - d.site_xpos[self.site], (rot * current.inv()).as_rotvec()]
        twist_error = vel - self.jac @ d.qvel
        # The six leg columns control corrections. The velocity residual also
        # sees actual floating-base motion through all columns.
        weights = np.array([1, 1, 1, 0.16, 0.16, 0.16])
        correction = np.linalg.lstsq(
            weights[:, None] * self.jac[:, self.dofs],
            weights * (error + 0.065 * twist_error),
            rcond=0.02,
        )[0]
        preload = baseline[self.ids] - archived_q[self.addr]
        request = d.qpos[self.addr] + preload + gain * correction
        cmd = baseline.copy()
        bounded = np.clip(request, *self.bounds)
        cmd[self.ids] = np.clip(bounded, d.ctrl[self.ids] - DT, d.ctrl[self.ids] + DT)
        return cmd, pos, error, twist_error


def run(branch, parent, out, gain):
    model = branch.model
    d = mujoco.MjData(model)
    mujoco.mj_copyData(d, model, branch.checkpoint)
    swing = LiveSwing(model, d)
    duration = swing.end_time + 2
    n = START + round(duration / DT)
    ctrl = nominal(parent, n)
    rows, details = [], []
    first = None
    for tick in range(START, n):
        t = (tick - START) * DT
        cmd, goal, error, twist_error = swing.command(
            d, t, ctrl[tick], parent["qpos"][min(tick, len(parent["qpos"]) - 1)], gain
        )
        ctrl[tick] = cmd
        d.ctrl[:] = cmd
        details.append((tick, goal, error, twist_error))
        phase = "left_foot_land" if t >= 6.24 else "left_foot_traverse"
        for sub in range(20):
            mujoco.mj_step(model, d)
            obs = branch.reader.read(d)
            gap = branch.gap.minimum(d)
            clock = round(tick * DT + sub * 0.001, 6)
            rows.append(branch.sample(d, obs, clock, gap))
            lost = fault(obs, phase, gap)
            if lost:
                from teleopit.sim.g1_o6_support.pose_contacts import FINGERS

                first = {
                    "time_s": clock,
                    "first_gate": lost,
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
                    "unintended": obs["wrong"],
                }
                break
        if first:
            break
        mujoco.mj_forward(model, d)
    trace = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    valid = len(rows) - int(first is not None)
    trace["last_valid_index"] = valid - 1
    outcome = summarize(trace, valid, first)
    actual_command_count = len(details)
    suffix = ctrl[START : START + actual_command_count]
    np.savez_compressed(
        out / "commands.npz",
        time=(np.arange(actual_command_count) + START) * DT,
        ctrl=suffix,
        goal_xyz=np.array([r[1] for r in details]),
        pose_error=np.array([r[2] for r in details]),
        twist_error=np.array([r[3] for r in details]),
    )
    np.savez_compressed(out / "native.npz", **trace)
    outcome.update(
        start_s=START * DT,
        first_tick_world_twist=swing.initial_world_twist.tolist(),
        first_tick_twist_error=details[0][3].tolist(),
        first_tick_pose_error=details[0][2].tolist(),
        initial_command_max_delta_from_baseline_rad=np.max(
            abs(suffix[0] - parent["ctrl"][START])
        ),
        peak_command_slew_rad_s=np.max(
            abs(np.diff(np.vstack([parent["ctrl"][START - 1], suffix]), axis=0))
        )
        / DT,
        command_sha256=file_hash(out / "commands.npz"),
        parent_command_sha256=file_hash(ARCHIVE),
        gain=gain,
    )
    (out / "outcome.json").write_text(json.dumps(outcome, indent=2) + "\n")
    print(first, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gain", type=float, default=0.7)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(ARCHIVE) as a:
        par = dict(a)
    run(NativeBranch(par, START), par, args.out, args.gain)
