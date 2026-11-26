"""MuJoCo pose check: joint limits, contacts, grab range, and a PD hold."""

from __future__ import annotations

import re
from dataclasses import dataclass

import mujoco
import numpy as np

from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_ARTICULATION
from mjlab.utils.spec import create_position_actuator

from train_mimic.tasks.tracking.config.env import _get_g1_ladder_training_spec
from train_mimic.tasks.tracking.config.g1_collision import ROBOT_CONAFFINITY
from train_mimic.tasks.tracking.config.ladder_init import (
    LADDER_INITIAL_JOINT_POS,
    LADDER_INITIAL_ROOT_POS,
    LADDER_INITIAL_ROOT_ROT,
)
from train_mimic.tasks.tracking.pose_bank.pose import AbsolutePose, expand_joint_patterns

_HANDS = ("left", "right")
_RUNG_KEYS = ("left_hand", "right_hand", "left_foot", "right_foot")


@dataclass
class LadderSim:
    model: mujoco.MjModel
    joint_names: list[str]
    qpos_adr: dict[str, int]
    ranges: dict[str, tuple[float, float] | None]
    seed_joints: dict[str, float]
    seed_root_pos: tuple[float, float, float]
    seed_root_rot: tuple[float, float, float, float]
    timestep: float
    attach_distance: float
    penetration_m: float

    @classmethod
    def load(
        cls,
        *,
        timestep: float = 0.005,
        attach_distance: float = 0.14,
        penetration_m: float = 0.01,
    ) -> LadderSim:
        spec = _get_g1_ladder_training_spec()
        joint_names = _add_position_actuators(spec)
        _add_floor(spec)
        if hasattr(spec, "option"):
            spec.option.timestep = timestep
            implicit = getattr(mujoco.mjtIntegrator, "mjINT_IMPLICITFAST", None)
            if implicit is not None:
                spec.option.integrator = implicit
        model = spec.compile()
        model.opt.timestep = timestep
        _check_actuators(model, joint_names)
        qpos_adr = {}
        ranges: dict[str, tuple[float, float] | None] = {}
        for name in joint_names:
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint_id < 0:
                raise RuntimeError(f"compiled model is missing joint {name}")
            qpos_adr[name] = int(model.jnt_qposadr[joint_id])
            if int(model.jnt_limited[joint_id]):
                low, high = model.jnt_range[joint_id]
                ranges[name] = (float(low), float(high))
            else:
                ranges[name] = None
        seed = expand_joint_patterns(joint_names, LADDER_INITIAL_JOINT_POS)
        return cls(
            model=model,
            joint_names=joint_names,
            qpos_adr=qpos_adr,
            ranges=ranges,
            seed_joints=seed,
            seed_root_pos=LADDER_INITIAL_ROOT_POS,
            seed_root_rot=LADDER_INITIAL_ROOT_ROT,
            timestep=timestep,
            attach_distance=attach_distance,
            penetration_m=penetration_m,
        )

    def spawn_penetrations(self, pose: AbsolutePose) -> list[dict]:
        """Geom overlap at the written pose, before the hold pushes the body out."""

        data = mujoco.MjData(self.model)
        self._write_pose(data, pose.joint_pos, pose.root_pos, pose.root_rot)
        mujoco.mj_forward(self.model, data)
        return _geom_ladder_penetrations(self.model, data, self.penetration_m)

    def settle(self, pose: AbsolutePose, *, hold_s: float) -> tuple[mujoco.MjData, dict]:
        data = mujoco.MjData(self.model)
        self._write_pose(data, pose.joint_pos, pose.root_pos, pose.root_rot)
        mujoco.mj_forward(self.model, data)
        self._latch(data, pose.latched)
        steps = max(1, int(round(hold_s / self.timestep)))
        finite = True
        for _ in range(steps):
            self._set_ctrl(data, pose.joint_pos)
            mujoco.mj_step(self.model, data)
            if not np.isfinite(data.qpos).all():
                finite = False
                break
        report = self._report(data, pose, finite=finite)
        return data, report

    def _write_pose(
        self,
        data: mujoco.MjData,
        joints: dict[str, float],
        root_pos: tuple[float, float, float],
        root_rot: tuple[float, float, float, float],
    ) -> None:
        mujoco.mj_resetData(self.model, data)
        data.qpos[:3] = root_pos
        data.qpos[3:7] = root_rot
        for name, value in joints.items():
            data.qpos[self.qpos_adr[name]] = value
        data.qvel[:] = 0.0

    def _set_ctrl(self, data: mujoco.MjData, joints: dict[str, float]) -> None:
        for index, name in enumerate(self.joint_names):
            data.ctrl[index] = joints[name]

    def _latch(self, data: mujoco.MjData, latched: tuple[bool, bool]) -> None:
        for hand, closed in zip(_HANDS, latched, strict=True):
            eq_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_EQUALITY, f"{hand}_grip_weld"
            )
            if not closed:
                data.eq_active[eq_id] = 0
                continue
            site_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_SITE, f"{hand}_grip_site"
            )
            body_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, f"{hand}_grip_anchor_body"
            )
            mocap_id = int(self.model.body_mocapid[body_id])
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, np.ascontiguousarray(data.site_xmat[site_id]))
            data.mocap_pos[mocap_id] = data.site_xpos[site_id]
            data.mocap_quat[mocap_id] = quat
            data.eq_active[eq_id] = 1
        mujoco.mj_forward(self.model, data)

    def _report(self, data: mujoco.MjData, pose: AbsolutePose, *, finite: bool) -> dict:
        limits = []
        for name, value in pose.requested_joints.items():
            span = self.ranges.get(name)
            if span is None:
                continue
            if value < span[0] - 1.0e-4 or value > span[1] + 1.0e-4:
                limits.append(
                    {"joint": name, "value": value, "min": span[0], "max": span[1]}
                )
        floor = (not finite) or float(data.qpos[2]) < 0.5 or _floor_contact(self.model, data)
        penetrations = [] if not finite else _ladder_penetrations(
            self.model, data, self.penetration_m
        )
        grabs = [] if not finite else _grab_failures(
            self.model, data, pose, self.attach_distance
        )
        settled = {
            name: float(data.qpos[self.qpos_adr[name]]) for name in self.joint_names
        }
        ok = finite and not limits and not floor and not penetrations and not grabs
        return {
            "ok": ok,
            "finite": finite,
            "joint_limits": limits,
            "floor_contact": bool(floor),
            "penetrations": penetrations,
            "grab_range": grabs,
            "root_pos": [float(value) for value in data.qpos[:3]],
            "settled_joints": settled,
            "latched": [bool(pose.latched[0]), bool(pose.latched[1])],
            "rungs": {key: int(pose.rungs[key]) for key in _RUNG_KEYS},
        }


def _add_position_actuators(spec: mujoco.MjSpec) -> list[str]:
    patterns = []
    for actuator in G1_ARTICULATION.actuators:
        for pattern in actuator.target_names_expr:
            patterns.append((re.compile(pattern), actuator))
    names: list[str] = []
    for joint in spec.joints:
        name = joint.name
        if not name or int(joint.type) == int(mujoco.mjtJoint.mjJNT_FREE):
            continue
        short = name.rsplit("/", 1)[-1]
        match = None
        for regex, actuator in patterns:
            if regex.fullmatch(short):
                match = actuator
                break
        if match is None:
            raise RuntimeError(f"no G1 position actuator matches joint {name}")
        create_position_actuator(
            spec,
            name,
            stiffness=float(match.stiffness),
            damping=float(match.damping),
            effort_limit=None if match.effort_limit is None else float(match.effort_limit),
            armature=None if match.armature is None else float(match.armature),
        )
        names.append(name)
    if len(names) != 29:
        raise RuntimeError(f"expected 29 hinge joints, found {len(names)}: {names}")
    return names


def _add_floor(spec: mujoco.MjSpec) -> None:
    # Robot geoms listen for bit 0. A plane that advertises bit 0 is the ground.
    spec.worldbody.add_geom(
        name="terrain",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=(0.0, 0.0, 0.05),
        pos=(0.0, 0.0, 0.0),
        contype=1,
        conaffinity=int(ROBOT_CONAFFINITY) & 1,
        rgba=(0.18, 0.22, 0.26, 1.0),
    )


def _check_actuators(model: mujoco.MjModel, joint_names: list[str]) -> None:
    if int(model.nu) != len(joint_names):
        raise RuntimeError(
            f"actuator count {int(model.nu)} does not match {len(joint_names)} joints"
        )
    for index, name in enumerate(joint_names):
        actuator = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, index)
        if actuator != name:
            raise RuntimeError(f"actuator {index} is {actuator!r}, expected {name!r}")


def _floor_contact(model: mujoco.MjModel, data: mujoco.MjData) -> bool:
    for index in range(int(data.ncon)):
        contact = data.contact[index]
        names = (
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom1)),
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom2)),
        )
        if "terrain" in names or "floor" in names:
            return True
    return False


def _geom_ladder_penetrations(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    depth_limit: float,
) -> list[dict]:
    """Signed-distance overlap of every robot geom with the ladder.

    Contact lists miss visual meshes (they have no collision bits) and only
    exist after the solver runs. The spawn pose is the written qpos.
    """

    robot = []
    ladder = []
    for geom_id in range(int(model.ngeom)):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        if "ladder" in name:
            ladder.append(geom_id)
        elif name not in ("terrain", "floor"):
            robot.append(geom_id)
    found = []
    fromto = np.zeros(6)
    for robot_id in robot:
        for ladder_id in ladder:
            dist = float(mujoco.mj_geomDistance(
                model, data, robot_id, ladder_id, 0.0, fromto
            ))
            depth = -dist
            if depth <= depth_limit:
                continue
            found.append({
                "geoms": [_geom_label(model, robot_id), _geom_label(model, ladder_id)],
                "depth": depth,
            })
    found.sort(key=lambda item: item["depth"], reverse=True)
    return found


def _geom_label(model: mujoco.MjModel, geom_id: int) -> str:
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
    if name:
        return name
    body_id = int(model.geom_bodyid[geom_id])
    body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or "body"
    return f"{body}_visual_{geom_id}"


def _ladder_penetrations(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    depth_limit: float,
) -> list[dict]:
    found = []
    for index in range(int(data.ncon)):
        contact = data.contact[index]
        depth = -float(contact.dist)
        if depth <= depth_limit:
            continue
        names = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom1)) or "",
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom2)) or "",
        ]
        if not any("ladder" in name for name in names):
            continue
        found.append({"geoms": names, "depth": depth})
    return found


def _grab_failures(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    pose: AbsolutePose,
    attach_distance: float,
) -> list[dict]:
    failures = []
    for hand, closed in zip(_HANDS, pose.latched, strict=True):
        if not closed:
            continue
        rung = pose.rungs[f"{hand}_hand"]
        site_name = f"{hand}_grip_site"
        hand_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        distance = None
        if 0 <= rung <= 13:
            rung_name = f"left_ladder_rung_{rung + 1:02d}_grip"
            rung_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, rung_name)
            if hand_id >= 0 and rung_id >= 0:
                distance = _point_to_capsule(
                    data.site_xpos[hand_id],
                    data.site_xpos[rung_id],
                    data.site_xmat[rung_id],
                    float(model.site_size[rung_id, 1]),
                )
        if distance is None or distance > attach_distance:
            failures.append(
                {
                    "hand": hand,
                    "rung": rung,
                    "distance": None if distance is None else float(distance),
                    "limit": attach_distance,
                }
            )
    return failures


def _point_to_capsule(
    point: np.ndarray,
    center: np.ndarray,
    xmat: np.ndarray,
    half_length: float,
) -> float:
    axis = np.asarray(xmat, dtype=np.float64).reshape(3, 3)[:, 2]
    start = np.asarray(center, dtype=np.float64) - axis * half_length
    end = np.asarray(center, dtype=np.float64) + axis * half_length
    span = end - start
    length_sq = float(np.dot(span, span))
    if length_sq <= 1.0e-12:
        closest = start
    else:
        weight = float(np.dot(np.asarray(point) - start, span) / length_sq)
        weight = min(max(weight, 0.0), 1.0)
        closest = start + weight * span
    return float(np.linalg.norm(np.asarray(point) - closest))
