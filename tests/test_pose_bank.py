"""Pose-bank checks. The hold uses MuJoCo; no model is called."""

from __future__ import annotations

from pathlib import Path

from train_mimic.tasks.tracking.config.ladder_init import (
    LADDER_INITIAL_JOINT_POS,
    LADDER_INITIAL_POSE,
)
from train_mimic.tasks.tracking.pose_bank.config import load_config
from train_mimic.tasks.tracking.pose_bank.pose import AbsolutePose, expand_joint_patterns
from train_mimic.tasks.tracking.pose_bank.validate import LadderSim

ROOT = Path(__file__).resolve().parents[1]


def test_config_yaml_sets_the_hold() -> None:
    config = load_config(ROOT / "train_mimic/configs/pose_bank.yaml")
    assert config.hold_s == 0.5
    assert config.timestep == 0.005
    assert config.attach_distance == 0.14
    assert config.penetration_m == 0.01


def test_seed_pose_keeps_default_latch() -> None:
    assert LADDER_INITIAL_POSE.latched == (False, False)
    assert LADDER_INITIAL_POSE.name == ""


def test_expand_joint_patterns_matches_exact_names() -> None:
    values = expand_joint_patterns(
        ["left_knee_joint", "right_knee_joint", "waist_yaw_joint"],
        LADDER_INITIAL_JOINT_POS,
    )
    assert values["left_knee_joint"] == LADDER_INITIAL_JOINT_POS[".*_knee_joint"]
    assert values["waist_yaw_joint"] == 0.0


def test_seed_hold_report_has_the_contact_fields() -> None:
    sim = LadderSim.load(timestep=0.005)
    pose = AbsolutePose(
        name="seed",
        root_pos=sim.seed_root_pos,
        root_rot=sim.seed_root_rot,
        joint_pos=dict(sim.seed_joints),
        requested_joints=dict(sim.seed_joints),
        latched=(False, False),
        rungs={"left_hand": 7, "right_hand": 7, "left_foot": 3, "right_foot": 3},
    )
    _data, report = sim.settle(pose, hold_s=0.5)
    spawn = sim.spawn_penetrations(pose)
    assert spawn == []
    assert set(report) >= {
        "ok",
        "joint_limits",
        "floor_contact",
        "penetrations",
        "grab_range",
        "settled_joints",
    }
    assert len(report["settled_joints"]) == 29
    assert report["finite"] is True
