"""Rung-relative G6 wrist and digit references from a measured floating grip."""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .pose_contacts import FINGERS
from .regrasp_trial import ANGLE_TOL_RAD, CRITERIA, POSITION_TOL_M


@dataclass(frozen=True)
class HandTarget:
    """World mount transform, measured digit posture, and six native servo targets."""

    position: np.ndarray
    rotation: np.ndarray
    digit_qpos: np.ndarray
    digit_ctrl: np.ndarray
    grip_request: float
    support_rung: int

    @property
    def intended_groups(self):
        return FINGERS if self.support_rung else ()


@dataclass
class HandTransfer:
    side: str
    source: int
    destination: int
    qpos_ids: np.ndarray
    actuator_ids: np.ndarray
    anchors: dict
    open_qpos: np.ndarray
    open_ctrl: np.ndarray
    retreat_m: float

    position_tolerance_m = POSITION_TOL_M
    angle_tolerance_rad = ANGLE_TOL_RAD
    release_clearance_m = 0.005
    confirmation_s = CRITERIA.persistence_s

    @classmethod
    def from_archive(
        cls,
        model,
        launch_qpos,
        launch_ctrl,
        archive_root,
        side,
        source=7,
        destination=8,
    ):
        if side not in ("left", "right") or source != 7 or destination not in (7, 8):
            raise ValueError(
                "G6 requires left/right and a transfer from rung 7 to 7 or 8"
            )
        prefix = side + "_o6_"
        joints = [
            i for i in range(model.njnt) if model.joint(i).name.startswith(prefix)
        ]
        ids = model.jnt_qposadr[joints]
        actuators = np.flatnonzero(np.isin(model.actuator_trnid[:, 0], joints))
        if len(ids) != 11 or len(actuators) != 6:
            raise ValueError("the O6 hand requires six driven and five coupled joints")

        path = Path(archive_root) / f"free_{side}_1/release/commands.npz"
        with np.load(path, allow_pickle=False) as trace:
            i = np.flatnonzero(trace["phase"] == "clear1")[-1]
            open_qpos = np.clip(trace["qpos"][i, ids], *model.jnt_range[joints].T)
            open_ctrl = trace["ctrl"][i, actuators]

        # Project the unloaded posture onto the compiled mimic equations. The
        # loaded anchor retains the small measured deflection at the exact launch.
        for joint, driver, polynomial in zip(
            model.eq_obj1id, model.eq_obj2id, model.eq_data, strict=True
        ):
            if joint in joints and driver in joints:
                value = (
                    open_qpos[joints.index(driver)]
                    - model.qpos0[model.jnt_qposadr[driver]]
                )
                open_qpos[joints.index(joint)] = model.qpos0[
                    model.jnt_qposadr[joint]
                ] + np.polynomial.polynomial.polyval(value, polynomial[:5])

        data = mujoco.MjData(model)
        data.qpos[:] = launch_qpos
        mujoco.mj_kinematics(model, data)
        wrist = data.site(prefix + "wrist_mount")
        origin = data.geom(f"left_ladder_rung_{source:02d}")
        axes = origin.xmat.reshape(3, 3)
        local = axes.T @ (wrist.xpos - origin.xpos)
        orientation = axes.T @ wrist.xmat.reshape(3, 3)
        anchors = {}
        for rung in {source, destination}:
            geom = data.geom(f"left_ladder_rung_{rung:02d}")
            frame = geom.xmat.reshape(3, 3)
            anchors[rung] = HandTarget(
                geom.xpos + frame @ local,
                frame @ orientation,
                launch_qpos[ids].copy(),
                launch_ctrl[actuators].copy(),
                0.0,
                rung,
            )
        # For the adjacent sweep the open fingers must pass the tread's leading
        # edge. A same-rung retreat needs only the measured 20 mm retraction.
        retreat = 0.055 if destination != source else CRITERIA.retraction_m
        return cls(
            side,
            source,
            destination,
            ids,
            actuators,
            anchors,
            open_qpos,
            open_ctrl,
            retreat,
        )

    def at_rung(self, rung):
        return self.anchors[rung]

    def sample(self, stage, u):
        """Interpolate one stage, stopping with zero velocity and acceleration."""
        if not 0 <= u <= 1:
            raise ValueError("stage progress must be in [0, 1]")
        source, dest = self.at_rung(self.source), self.at_rung(self.destination)
        f = u**3 * (10.0 + u * (-15.0 + 6.0 * u))
        if stage == "hold":
            return dest
        start, end, closure, request = {
            "release": (source.position, source.position, 1.0 - f, -1.0),
            "retreat": (
                source.position,
                source.position - [self.retreat_m, 0, 0],
                0.0,
                -1.0,
            ),
            "traverse": (
                source.position - [self.retreat_m, 0, 0],
                dest.position - [self.retreat_m, 0, 0],
                0.0,
                -1.0,
            ),
            "approach": (
                dest.position - [self.retreat_m, 0, 0],
                dest.position,
                0.0,
                -1.0,
            ),
            "close": (dest.position, dest.position, f, 1.0),
        }[stage]
        return HandTarget(
            (1 - f) * start + f * end,
            source.rotation,
            (1 - closure) * self.open_qpos + closure * source.digit_qpos,
            (1 - closure) * self.open_ctrl + closure * source.digit_ctrl,
            request,
            0,
        )
