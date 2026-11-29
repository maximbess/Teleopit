"""Continuous whole-body reference on the measured G6 ladder, world metres and radians."""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import lsq_linear

from .ascent_launch import measured_launch as launch
from .regrasp import SOURCE
from .regrasp_measure import SUPPORTS

__all__ = [
    "ARCHIVE",
    "DT",
    "INITIAL",
    "SCENE",
    "SITES",
    "SUPPORTS",
    "THRESHOLDS",
    "WholeBody",
    "launch",
    "schedule",
    "smooth",
    "velocities",
]

ARCHIVE = Path("outputs/g1_o6/rung7_redistribution_verified")
SCENE = SOURCE / "scene.mjb"
INITIAL = (7, 7, 2, 2)
SITES = ("left_o6_wrist_mount", "right_o6_wrist_mount", "left_foot", "right_foot")
DT = 0.02
THRESHOLDS = {
    "terminal_position_m": 0.020,
    "terminal_orientation_deg": 5.0,
    "clearance_m": 0.005,
    "joint_excess_rad": 0.02,
    "terminal_hold_s": 2.0,
    "command_rate_rad_s": 1.0,
    "joint_speed_rad_s": 3.0,
    "joint_acceleration_rad_s2": 20.0,
}
HAND = (
    ("release", 3.0),
    ("retreat", 2.0),
    ("traverse", 3.0),
    ("approach", 2.0),
    ("close", 3.0),
    ("hold", 1.0),
)
FOOT = (("shift", 2.0), ("lift", 2.0), ("traverse", 3.0), ("land", 2.0), ("load", 2.0))


@dataclass(frozen=True)
class Phase:
    limb: int
    stage: str
    duration: float
    rungs: tuple

    @property
    def name(self):
        return self.stage if self.limb < 0 else f"{SUPPORTS[self.limb]}_{self.stage}"

    @property
    def grip(self):
        requests = np.zeros(2)
        if self.limb in (0, 1):
            requests[self.limb] = {"hold": 0.0, "close": 1.0}.get(self.stage, -1.0)
        return requests


def schedule(order):
    rungs = list(INITIAL)
    phases = [Phase(-1, "initial_hold", 0.5, INITIAL)]
    for limb in order:
        for stage, duration in HAND if limb < 2 else FOOT:
            rungs[limb] = {
                "shift": INITIAL[limb],
                "load": INITIAL[limb] + 1,
                "hold": INITIAL[limb] + 1,
            }.get(stage, 0)
            phases.append(Phase(limb, stage, duration, tuple(rungs)))
    if len(order) == 4:
        phases.append(Phase(-1, "final_hold", 2.0, tuple(rungs)))
    return phases


def velocities(model, poses, dt):
    tangent = np.empty((len(poses) - 1, model.nv))
    for i, v in enumerate(tangent):
        mujoco.mj_differentiatePos(model, v, dt, poses[i], poses[i + 1])
    return np.vstack((tangent[0], (tangent[:-1] + tangent[1:]) / 2, tangent[-1]))


def smooth(u):
    return u * u * u * (10 + u * (-15 + 6 * u))


class WholeBody:
    """Use the floating root and body joints as one chain with four six-axis endpoints."""

    def __init__(self, model, start):
        self.model, self.data = model, mujoco.MjData(model)
        self.start = start.copy()
        self.data.qpos[:] = start
        self.sites = [model.site(n).id for n in SITES]
        self.joints = np.array(
            [j for j in range(1, model.njnt) if "_o6_" not in model.joint(j).name]
        )
        self.addr = model.jnt_qposadr[self.joints]
        self.dof = np.r_[np.arange(6), model.jnt_dofadr[self.joints]]
        self.weights = np.r_[
            [1.0, 1.4, 1.0, 0.35, 0.35, 0.55], np.full(len(self.joints), 0.065)
        ]
        self.delta = np.zeros(model.nv)
        self.jac = np.zeros((6, model.nv))
        self.fk()

    def fk(self):
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def task(self, targets):
        rows, errors = [], []
        for site, (pos, rot) in zip(self.sites, targets, strict=True):
            mujoco.mj_jacSite(self.model, self.data, self.jac[:3], self.jac[3:], site)
            current = self.data.site_xmat[site].reshape(3, 3)
            angle = np.cross(current.T, rot.T).sum(axis=0) / 2
            rows.append(self.jac[:, self.dof].copy())
            errors.extend((*(pos - self.data.site_xpos[site]), *angle))
        return np.vstack(rows), np.array(errors)

    def solve(self, targets, preferred, iterations=16):
        model, d = self.model, self.data
        limits = model.jnt_range[self.joints]
        for _ in range(iterations):
            self.fk()
            jac, err = self.task(targets)
            mujoco.mj_differentiatePos(model, self.delta, 1.0, d.qpos, preferred)
            move = self.constrained_step(jac, err, self.delta[self.dof], limits)
            self.delta.fill(0)
            self.delta[self.dof] = move * min(1.0, 0.12 / max(1e-12, abs(move).max()))
            mujoco.mj_integratePos(model, d.qpos, self.delta, 1.0)
            d.qpos[self.addr] = np.clip(d.qpos[self.addr], *limits.T)
            if abs(move).max() < 2e-6:
                break
        self.fk()
        return self.task(targets)[1].reshape(4, 6)

    def enforce_joint_ranges(self, pose):
        """Retain the four site transforms while removing spline overshoot at joint stops."""
        data = self.data
        data.qpos[:] = pose
        self.fk()
        targets = [
            (data.site_xpos[j].copy(), data.site_xmat[j].reshape(3, 3).copy())
            for j in self.sites
        ]
        limits = self.model.jnt_range[self.joints]
        data.qpos[self.addr] = np.clip(data.qpos[self.addr], *limits.T)
        for _ in range(8):
            self.fk()
            jac, err = self.task(targets)
            if abs(err).max() < 2e-9:
                break
            current = data.qpos[self.addr]
            lo = np.r_[np.full(6, -0.15), limits[:, 0] - current]
            hi = np.r_[np.full(6, 0.15), limits[:, 1] - current]
            matrix = np.vstack((jac, 0.0002 * np.eye(len(self.dof))))
            result = lsq_linear(
                matrix, np.r_[err, np.zeros(len(self.dof))], bounds=(lo, hi), tol=1e-12
            )
            self.delta.fill(0)
            self.delta[self.dof] = result.x
            mujoco.mj_integratePos(self.model, data.qpos, self.delta, 1.0)
        return data.qpos.copy()

    def constrained_step(self, jac, err, posture, bounds):
        active = np.ones(len(self.dof), dtype=bool)
        angles = self.data.qpos[self.addr]
        move = np.zeros(len(active))
        for _ in range(6):
            a = jac[:, active]
            pinv = np.linalg.solve(a @ a.T + 1e-7 * np.eye(len(a)), a).T
            null = np.eye(a.shape[1]) - pinv @ a
            weights = self.weights[active]
            weighted = weights[:, None] * null
            primary = pinv @ err
            secondary = np.linalg.solve(
                weighted.T @ weighted + 0.002 * np.eye(len(weights)),
                weighted.T @ (weights * (posture[active] - primary)),
            )
            move[:] = 0.0
            move[active] = primary + null @ secondary
            stop = ((angles <= bounds[:, 0] + 1e-7) & (move[6:] < 0)) | (
                (angles >= bounds[:, 1] - 1e-7) & (move[6:] > 0)
            )
            if not np.any(stop):
                break
            active[6:] &= ~stop
        return move
