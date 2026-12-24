"""Fit G6 reset poses from legacy intent with Jacobian IK and physical holds."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import mujoco
import numpy as np

from teleopit.sim.g1_o6_support.hand_profiles import SIDES
from teleopit.sim.o6_hand import ACTIVE_NAMES
from train_mimic.tasks.tracking.pose_bank.g6_continue import LivePose, intent_reasons, try_continuation
from train_mimic.tasks.tracking.pose_bank.g6_validate import (
    BODY_JOINTS,
    body_ctrl_from_qpos,
    body_joint_qpos,
    hold_pose,
    load_g6,
    named_qpos,
    named_qvel,
    restore_and_hold,
    rung_center,
    set_fingers,
    write_named_qpos,
)
from train_mimic.tasks.tracking.pose_bank.pose import pitch_from_quat, quat_from_pitch

ROOT = Path(__file__).resolve().parents[4]
INVENTORY = ROOT / "plans/o6_pose_inventory.csv"
BANK = ROOT / "train_mimic/tasks/tracking/config/ladder_poses"
OUT = ROOT / "outputs/g6_poses"
PALM_DX = -0.062
PALM_DZ = 0.014
PALM_Y = 0.152
FOOT_DX = 0.008
FOOT_DZ = 0.021
FOOT_Y = 0.120
LAUNCH_SUPPORTS = (7, 7, 2, 2)
REPRESENTATIVE = (
    "ladder_init.py",
    "arms_crossed_rung8_feet4.json",
    "arms_uncrossed_left_hand_rung9_right_hand_free_between_8_and_9_both_feet_rung4.json",
    "arms_uncrossed_both_hands_rung8_left_foot_rung4_right_foot_lifted_toward_rung5.json",
    "arms_uncrossed_both_hands_free_beside_hips_torso_leaned_in_both_feet_rung5.json",
)


def csv_rung_to_g6(value: int) -> int:
    value = int(value)
    return -1 if value < 0 else value + 1


def load_inventory() -> list[dict]:
    with INVENTORY.open() as handle:
        return list(csv.DictReader(handle))


def intent_modes(row: dict) -> dict:
    name = row["intent"]
    rungs = tuple(
        csv_rung_to_g6(row[key])
        for key in (
            "g6_candidate_left_hand",
            "g6_candidate_right_hand",
            "g6_candidate_left_foot",
            "g6_candidate_right_foot",
        )
    )
    crossed = "crossed" in name and "uncrossed" not in name
    one_side = "one_side_cross" in name
    return {
        "source": row["source"],
        "intent": name,
        "rungs_1based": rungs,
        "latched": (rungs[0] > 0, rungs[1] > 0),
        "crossed": crossed or one_side,
        "hands_free": rungs[0] < 0 and rungs[1] < 0,
        "lifted_foot": rungs[2] < 0 or rungs[3] < 0,
    }


class G6Fitter:
    def __init__(self) -> None:
        self.env, self.residual, self.profiles = load_g6()
        self.model = self.env.model
        self.data = self.env.data
        self.launch_qpos = self.data.qpos.copy()
        self.launch_ctrl = self.data.ctrl.copy()
        self.preload = self.launch_ctrl[:29] - body_joint_qpos(self.model, self.data)
        self.launch_root = (
            tuple(float(v) for v in self.data.qpos[:3]),
            tuple(float(v) for v in self.data.qpos[3:7]),
        )
        self.seed_pitch = pitch_from_quat(self.launch_root[1])
        self.qpos_of = {
            name: int(self.model.joint(name).qposadr[0]) for name in BODY_JOINTS
        }
        self.dof_of = {
            name: int(self.model.joint(name).dofadr[0]) for name in BODY_JOINTS
        }
        self.ranges = {}
        for name in BODY_JOINTS:
            joint = self.model.joint(name)
            if int(joint.limited[0]):
                low, high = joint.range
                self.ranges[name] = (float(low), float(high))
            else:
                self.ranges[name] = None
        self.launch_joints = {
            name: float(self.launch_qpos[self.qpos_of[name]]) for name in BODY_JOINTS
        }

    def reset_launch(self) -> None:
        self.data.qpos[:] = self.launch_qpos
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = self.launch_ctrl
        mujoco.mj_forward(self.model, self.data)

    def arm_joints(self, side: str) -> list[str]:
        return [
            f"{side}_shoulder_pitch_joint",
            f"{side}_shoulder_roll_joint",
            f"{side}_shoulder_yaw_joint",
            f"{side}_elbow_joint",
            f"{side}_wrist_roll_joint",
            f"{side}_wrist_pitch_joint",
            f"{side}_wrist_yaw_joint",
        ]

    def leg_joints(self, side: str) -> list[str]:
        return [
            f"{side}_hip_pitch_joint",
            f"{side}_hip_roll_joint",
            f"{side}_hip_yaw_joint",
            f"{side}_knee_joint",
            f"{side}_ankle_pitch_joint",
            f"{side}_ankle_roll_joint",
        ]

    def site(self, name: str) -> np.ndarray:
        return np.array(self.data.site(name).xpos, dtype=float)

    def palm_target(self, rung: int, side: str, *, crossed: bool, free: bool, bias) -> np.ndarray:
        y = PALM_Y if side == "left" else -PALM_Y
        if crossed:
            y = -y
        if free:
            if rung > 0:
                center = rung_center(self.model, self.data, rung)
            else:
                center = rung_center(self.model, self.data, 4)
            return center + np.array([-0.16 + bias.get("x", 0.0), y, 0.12 + bias.get("z", 0.0)])
        center = rung_center(self.model, self.data, rung)
        return center + np.array([PALM_DX + bias.get("x", 0.0), y, PALM_DZ + bias.get("z", 0.0)])

    def foot_target(self, rung: int, side: str, *, lifted: bool, bias) -> np.ndarray:
        y = FOOT_Y if side == "left" else -FOOT_Y
        if lifted:
            base = rung if rung > 0 else 3
            low = rung_center(self.model, self.data, max(1, base))
            high = rung_center(self.model, self.data, min(8, max(1, base) + 1))
            mid = 0.5 * (low + high)
            return mid + np.array([-0.08 + bias.get("x", 0.0), y, bias.get("z", 0.0)])
        center = rung_center(self.model, self.data, rung)
        return center + np.array([FOOT_DX + bias.get("x", 0.0), y, FOOT_DZ + bias.get("z", 0.0)])

    def ik(
        self,
        targets: list[tuple[str, np.ndarray]],
        joints: list[str],
        steps: int = 220,
        root_axes: tuple[int, ...] = (),
    ) -> float:
        cols = [self.dof_of[name] for name in joints]
        qadr = [self.qpos_of[name] for name in joints]
        worst = 1.0
        for _ in range(steps):
            mujoco.mj_forward(self.model, self.data)
            rows = []
            errs = []
            worst = 0.0
            for site_name, target in targets:
                err = np.asarray(target, dtype=float) - self.site(site_name)
                worst = max(worst, float(np.linalg.norm(err)))
                jacp = np.zeros((3, self.model.nv))
                site_id = self.model.site(site_name).id
                mujoco.mj_jacSite(self.model, self.data, jacp, None, site_id)
                for axis in range(3):
                    row = np.empty(len(cols) + len(root_axes))
                    row[: len(cols)] = jacp[axis, cols]
                    for extra, dof in enumerate(root_axes):
                        row[len(cols) + extra] = jacp[axis, dof]
                    rows.append(row)
                    errs.append(err[axis])
            if worst < 0.012 or not rows:
                break
            jac = np.vstack(rows)
            error = np.asarray(errs)
            n = jac.shape[1]
            damping = 0.08
            left = jac.T @ jac + (damping ** 2) * np.eye(n)
            step = np.linalg.solve(left, jac.T @ error)
            peak = float(np.max(np.abs(step))) if len(step) else 0.0
            if peak > 0.08:
                step *= 0.08 / peak
            for index, name in enumerate(joints):
                updated = float(self.data.qpos[qadr[index]] + step[index])
                span = self.ranges[name]
                if span is not None:
                    updated = min(max(updated, span[0]), span[1])
                self.data.qpos[qadr[index]] = updated
            for extra, dof in enumerate(root_axes):
                self.data.qpos[dof] += float(step[len(cols) + extra])
        mujoco.mj_forward(self.model, self.data)
        return worst

    def place(self, spec: dict) -> tuple[dict[str, np.ndarray], float]:
        self.reset_launch()
        rungs = spec["rungs_1based"]
        if tuple(rungs) == LAUNCH_SUPPORTS and not spec.get("crossed") and not spec.get("hands_free"):
            targets = {
                "left_o6_palm_frame": self.site("left_o6_palm_frame").copy(),
                "right_o6_palm_frame": self.site("right_o6_palm_frame").copy(),
                "left_foot": self.site("left_foot").copy(),
                "right_foot": self.site("right_foot").copy(),
            }
            return targets, 0.0
        planted_feet = [rung for rung in rungs[2:] if rung > 0]
        if planted_feet:
            shift = np.mean(
                [
                    rung_center(self.model, self.data, rung)
                    - rung_center(self.model, self.data, LAUNCH_SUPPORTS[2])
                    for rung in planted_feet
                ],
                axis=0,
            )
            self.data.qpos[0] += shift[0] + spec.get("root_x_extra", 0.0)
            self.data.qpos[2] += shift[2] + spec.get("root_z_extra", 0.0)
        else:
            self.data.qpos[0] += spec.get("root_x_extra", 0.0)
            self.data.qpos[2] += spec.get("root_z_extra", 0.0)
        self.data.qpos[1] += spec.get("root_y", 0.0)
        pitch = self.seed_pitch + float(spec.get("pitch_extra", 0.0))
        if spec.get("hands_free"):
            pitch += 0.22
        self.data.qpos[3:7] = quat_from_pitch(pitch)
        if spec.get("crossed"):
            self.data.qpos[self.qpos_of["left_shoulder_roll_joint"]] *= -1.0
            self.data.qpos[self.qpos_of["right_shoulder_roll_joint"]] *= -1.0
        mujoco.mj_forward(self.model, self.data)
        targets = {}
        biases = spec.setdefault("bias", {})
        for side, rung in (("left", rungs[0]), ("right", rungs[1])):
            free = rung < 0 or spec.get("hands_free")
            palm_rung = rung
            if free:
                palm_rung = (max(planted_feet) + 2) if planted_feet else 4
            targets[f"{side}_o6_palm_frame"] = self.palm_target(
                palm_rung,
                side,
                crossed=bool(spec.get("crossed")),
                free=free,
                bias=biases.get(side, {}),
            )
        for side, rung in (("left", rungs[2]), ("right", rungs[3])):
            targets[f"{side}_foot"] = self.foot_target(
                rung if rung > 0 else (planted_feet[0] if planted_feet else 3),
                side,
                lifted=rung < 0,
                bias=biases.get(f"{side}_foot", {}),
            )
        leg_joints = []
        arm_joints = []
        for side in ("left", "right"):
            leg_joints.extend(self.leg_joints(side))
            arm_joints.extend(self.arm_joints(side))
        foot_targets = [(name, targets[name]) for name in ("left_foot", "right_foot")]
        palm_targets = [
            (name, targets[name])
            for name in ("left_o6_palm_frame", "right_o6_palm_frame")
        ]
        worst_feet = self.ik(foot_targets, leg_joints, root_axes=(0, 2))
        worst_hands = self.ik(palm_targets, arm_joints + ["waist_pitch_joint"])
        worst_feet = self.ik(foot_targets, leg_joints)
        # Keep the verified launch wrist orientation so the palms face the rung.
        for side in ("left", "right"):
            for axis in ("roll", "pitch", "yaw"):
                name = f"{side}_wrist_{axis}_joint"
                self.data.qpos[self.qpos_of[name]] = self.launch_joints[name]
        mujoco.mj_forward(self.model, self.data)
        reach = [
            name
            for side in ("left", "right")
            for name in self.arm_joints(side)
            if "wrist" not in name
        ]
        worst_hands = self.ik(palm_targets, reach + ["waist_pitch_joint"])
        worst_feet = self.ik(foot_targets, leg_joints)
        worst = max(worst_feet, worst_hands)
        return targets, worst


def _digit_joint(side: str, name: str) -> str:
    prefix = "lh" if side == "left" else "rh"
    return f"{side}_o6_{name.replace('rh_', prefix + '_', 1)}"


def snapshot_from_fitter(fitter: G6Fitter, spec: dict) -> dict:
    launch_like = tuple(spec["rungs_1based"]) == LAUNCH_SUPPORTS and not spec.get("crossed")
    if launch_like:
        ctrl = fitter.launch_ctrl.copy()
        return {
            "name": spec["intent"],
            "source": spec["source"],
            "root_pos": [float(v) for v in fitter.launch_qpos[:3]],
            "root_rot": [float(v) for v in fitter.launch_qpos[3:7]],
            "joint_pos": {
                fitter.model.joint(i).name: float(fitter.launch_qpos[int(fitter.model.joint(i).qposadr[0])])
                for i in range(fitter.model.njnt)
                if int(fitter.model.joint(i).type[0]) != int(mujoco.mjtJoint.mjJNT_FREE)
            },
            "ctrl": [float(v) for v in ctrl],
            "latched": [bool(spec["latched"][0]), bool(spec["latched"][1])],
            "candidate_rungs_1based": [int(v) for v in spec["rungs_1based"]],
            "scene_sha256": "c4b50161e27f5d778c53cfa639e679152095bee61b8be9a3beb256ae7799e09a",
            "close_s": 0.0,
        }
    # Spawn with open hands, then close through simulation.
    for side in SIDES:
        opened = fitter.profiles["hands"][side]["open"]
        for name, value in zip(ACTIVE_NAMES, opened):
            joint = fitter.model.joint(_digit_joint(side, name))
            fitter.data.qpos[int(joint.qposadr[0])] = float(value)
    mujoco.mj_forward(fitter.model, fitter.data)
    ctrl = body_ctrl_from_qpos(fitter.model, fitter.data, fitter.preload)
    set_fingers(ctrl, fitter.profiles, (False, False))
    return {
        "name": spec["intent"],
        "source": spec["source"],
        "root_pos": [float(v) for v in fitter.data.qpos[:3]],
        "root_rot": [float(v) for v in fitter.data.qpos[3:7]],
        "joint_pos": named_qpos(fitter.model, fitter.data),
        "ctrl": [float(v) for v in ctrl],
        "latched": [bool(spec["latched"][0]), bool(spec["latched"][1])],
        "candidate_rungs_1based": [int(v) for v in spec["rungs_1based"]],
        "scene_sha256": "c4b50161e27f5d778c53cfa639e679152095bee61b8be9a3beb256ae7799e09a",
        "close_s": 1.0,
    }


def render_pose(model, data, stem: Path) -> list[str]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    try:
        renderer = mujoco.Renderer(model, height=540, width=960)
    except Exception as exc:
        (stem.parent / "render_error.txt").write_text(str(exc) + "\n")
        return []
    camera = mujoco.MjvCamera()
    paths = []
    try:
        for label, azimuth in (("left", -60.0), ("right", 60.0)):
            mujoco.mjv_defaultFreeCamera(model, camera)
            camera.lookat[:] = ( -0.35, 0.0, 1.3 )
            camera.distance = 3.2
            camera.azimuth = azimuth
            camera.elevation = -8.0
            renderer.update_scene(data, camera=camera)
            image = renderer.render()
            path = Path(str(stem) + f"_{label}.jpg")
            try:
                import imageio.v2 as imageio

                imageio.imwrite(path, image)
            except Exception:
                path = path.with_suffix(".npy")
                np.save(path, image)
            paths.append(str(path))
    finally:
        renderer.close()
    return paths


def nudge(spec: dict, report: dict) -> str:
    reasons = " ".join(report.get("reasons", []))
    bias = spec.setdefault("bias", {})
    if "missed grasp" in reasons or "not loaded" in reasons:
        for side in ("left", "right"):
            if f"{side}_hand" in reasons:
                item = bias.setdefault(side, {})
                item["x"] = float(item.get("x", 0.0)) + 0.012
                item["z"] = float(item.get("z", 0.0)) - 0.006
                return f"{side} palm closer and lower"
        if "foot" in reasons:
            spec["root_x_extra"] = float(spec.get("root_x_extra", 0.0)) + 0.02
            return "root toward ladder"
    if "unintended" in reasons or "penetration" in reasons:
        spec["root_x_extra"] = float(spec.get("root_x_extra", 0.0)) - 0.02
        return "root away from ladder"
    if "ground" in reasons:
        spec["root_z_extra"] = float(spec.get("root_z_extra", 0.0)) + 0.03
        return "root up"
    if "slip" in reasons:
        spec["root_x_extra"] = float(spec.get("root_x_extra", 0.0)) + 0.01
        return "reduce slip"
    return ""


def alternate_mappings(spec: dict) -> list[tuple[int, int, int, int]]:
    candidate = tuple(spec["rungs_1based"])
    options = [candidate]
    if candidate == (6, 6, 3, 3):
        options.append(LAUNCH_SUPPORTS)
    # Keep free limbs free; try the nearest planted shift that stays on G6.
    for delta in (-1, 1):
        if any(not 1 <= rung + delta <= 8 for rung in candidate if rung > 0):
            continue
        shifted = tuple(-1 if rung < 0 else rung + delta for rung in candidate)
        if shifted not in options:
            options.append(shifted)
    return options


def run_one(fitter: G6Fitter, row: dict, *, capture: bool = True) -> dict:
    base = intent_modes(row)
    attempts = []
    accepted = None
    last_snapshot = None
    last_report = None
    spec = dict(base)
    continued = try_continuation(fitter, spec, attempts)
    if continued:
        accepted = attempts[-1]
        last_snapshot = attempts[-1].get("snapshot")
        last_report = attempts[-1].get("hold")
        spec["rungs_1based"] = tuple(accepted.get("mapping", spec["rungs_1based"]))
        spec["latched"] = (spec["rungs_1based"][0] > 0, spec["rungs_1based"][1] > 0)
    else:
        last_snapshot = None
        last_report = None
        for mapping in alternate_mappings(base):
            spec = dict(base)
            spec["rungs_1based"] = mapping
            spec["latched"] = (mapping[0] > 0, mapping[1] > 0)
            spec["root_x_extra"] = 0.0
            spec["root_z_extra"] = 0.0
            spec["bias"] = {}
            if _fit_mapping(fitter, spec, attempts):
                accepted = attempts[-1]
                last_snapshot = attempts[-1].get("snapshot")
                last_report = attempts[-1].get("hold")
                break
            last_snapshot = attempts[-1].get("snapshot")
            last_report = attempts[-1].get("hold")
    folder = OUT / Path(base["source"]).stem
    folder.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": base["source"],
        "intent": base["intent"],
        "candidate_rungs_1based": list(base["rungs_1based"]),
        "actual_rungs_1based": list(spec["rungs_1based"]) if spec else list(base["rungs_1based"]),
        "latched": list(base["latched"]),
        "accepted": bool(accepted and accepted.get("ok")),
        "classification": "static" if accepted and accepted.get("ok") else "rejected",
        "attempts": [
            {k: v for k, v in item.items() if k not in {"snapshot", "hold"}}
            for item in attempts
        ],
        "hold": last_report,
        "snapshot": last_snapshot,
        "images": [],
        "preparation_residual": fitter.residual,
    }
    (folder / "result.json").write_text(json.dumps(payload, indent=2) + "\n")
    if last_snapshot is not None:
        (folder / "pose.json").write_text(json.dumps(last_snapshot, indent=2) + "\n")
    if capture and last_snapshot is not None:
        write_named_qpos(
            fitter.model,
            fitter.data,
            last_snapshot["joint_pos"],
            last_snapshot["root_pos"],
            last_snapshot["root_rot"],
            last_snapshot.get("qvel"),
        )
        payload["images"] = render_pose(fitter.model, fitter.data, folder / "pose")
        (folder / "result.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def _fit_mapping(fitter: G6Fitter, spec: dict, attempts: list) -> bool:
    for attempt in range(8):
        targets, worst = fitter.place(spec)
        command_errors = {
            name: float(np.linalg.norm(fitter.site(name) - target))
            for name, target in targets.items()
        }
        snapshot = snapshot_from_fitter(fitter, spec)
        write_named_qpos(
            fitter.model,
            fitter.data,
            snapshot["joint_pos"],
            snapshot["root_pos"],
            snapshot["root_rot"],
        )
        fitter.data.ctrl[:] = snapshot["ctrl"]
        report = hold_pose(
            fitter.env,
            fitter.profiles,
            rungs_1based=tuple(spec["rungs_1based"]),
            latched=tuple(spec["latched"]),
            close_s=float(snapshot.get("close_s", 1.0)),
        )
        record = {
            "mapping": list(spec["rungs_1based"]),
            "attempt": attempt,
            "ik_worst": worst,
            "ok": False,
            "reasons": report["reasons"],
            "command_errors": command_errors,
            "snapshot": snapshot,
            "hold": report,
        }
        attempts.append(record)
        if report["ok"]:
            # Publish the settled physical reset, never the open pre-grasp command.
            snapshot.update(
                root_pos=fitter.data.qpos[:3].tolist(),
                root_rot=fitter.data.qpos[3:7].tolist(),
                joint_pos=named_qpos(fitter.model, fitter.data),
                qvel=named_qvel(fitter.model, fitter.data),
                ctrl=fitter.data.ctrl.tolist(),
                actual_rungs_1based=list(spec["rungs_1based"]),
                close_s=0.0,
            )
            restored = restore_and_hold(
                fitter.env,
                snapshot,
                fitter.profiles,
                rungs_1based=tuple(spec["rungs_1based"]),
                latched=tuple(spec["latched"]),
            )
            errors = intent_reasons(LivePose(fitter), spec, spec["rungs_1based"])
            if errors:
                restored["reasons"].extend(errors)
                restored["ok"] = False
            report = restored
            record["restore_ok"] = restored["ok"]
            record["restore_reasons"] = restored["reasons"]
            record["hold"] = restored
            if restored["ok"]:
                record["ok"] = True
                record["reasons"] = []
                return True
        change = nudge(spec, report)
        record["nudge"] = change
        if not change:
            break
    return False


def run_sources(sources: tuple[str, ...] | list[str], *, capture: bool = True) -> dict:
    inventory = {row["source"]: row for row in load_inventory()}
    fitter = G6Fitter()
    results = []
    for source in sources:
        results.append(run_one(fitter, inventory[source], capture=capture))
        print(
            json.dumps(
                {
                    "source": source,
                    "accepted": results[-1]["accepted"],
                    "classification": results[-1]["classification"],
                    "reasons": (results[-1]["hold"] or {}).get("reasons"),
                    "attempts": len(results[-1]["attempts"]),
                }
            ),
            flush=True,
        )
    summary = {
        "count": len(results),
        "accepted": sum(1 for item in results if item["accepted"]),
        "results": [
            {
                "source": item["source"],
                "intent": item["intent"],
                "accepted": item["accepted"],
                "classification": item["classification"],
                "candidate_rungs_1based": item["candidate_rungs_1based"],
                "actual_rungs_1based": item.get("actual_rungs_1based"),
                "measured_supports_1based": (item["hold"] or {}).get(
                    "measured_supports_1based"
                ),
                "reasons": (item["hold"] or {}).get("reasons"),
            }
            for item in results
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_inventory_outcomes()
    return summary


def _publish(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_inventory_outcomes() -> dict:
    inventory = load_inventory()
    results = []
    pool = OUT / "static_resets"
    pool.mkdir(parents=True, exist_ok=True)
    poses = []
    for row in inventory:
        folder = OUT / Path(row["source"]).stem
        result_path = folder / "result.json"
        if not result_path.exists():
            results.append(
                {
                    "source": row["source"],
                    "intent": row["intent"],
                    "accepted": False,
                    "classification": "pending",
                    "reasons": ["pose has not been fitted"],
                }
            )
            continue
        item = json.loads(result_path.read_text())
        hold = item.get("hold") or {}
        if item["accepted"] and item["classification"] == "static":
            snapshot = item["snapshot"]
            if (not hold.get("ok") or snapshot["source"] != row["source"]
                    or snapshot.get("close_s") != 0
                    or snapshot.get("actual_rungs_1based") != hold["measured_supports_1based"]):
                raise ValueError(f"Invalid static reset: {result_path}")
            name = folder.name + ".json"
            _publish(pool / name, snapshot)
            poses.append(name)
        results.append(
            {
                "source": item["source"],
                "intent": item["intent"],
                "accepted": item["accepted"],
                "classification": item["classification"],
                "candidate_rungs_1based": item.get("candidate_rungs_1based"),
                "actual_rungs_1based": item.get("actual_rungs_1based"),
                "measured_supports_1based": hold.get("measured_supports_1based"),
                "reasons": hold.get("reasons") or [],
            }
        )
    _publish(pool / "manifest.json", {"poses": poses, "count": len(poses)})
    combined = {
        "count": len(results),
        "accepted": sum(1 for item in results if item["accepted"]),
        "rejected": sum(1 for item in results if item["classification"] == "rejected"),
        "pending": sum(1 for item in results if item["classification"] == "pending"),
        "results": results,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "inventory_outcomes.json").write_text(json.dumps(combined, indent=2) + "\n")
    return combined
