#!/usr/bin/env python3
"""Check one absolute ladder pose JSON. No API call."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from train_mimic.tasks.tracking.pose_bank.config import REPO_ROOT, load_config
from train_mimic.tasks.tracking.pose_bank.pose import AbsolutePose
from train_mimic.tasks.tracking.pose_bank.validate import LadderSim


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate a ladder pose JSON file.")
    parser.add_argument("pose_json", type=Path)
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "train_mimic/configs/pose_bank.yaml",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    raw = json.loads(args.pose_json.read_text())
    pose = AbsolutePose(
        name=str(raw.get("name", "")),
        root_pos=tuple(raw["root_pos"]),
        root_rot=tuple(raw["root_rot"]),
        joint_pos={name: float(value) for name, value in raw["joint_pos"].items()},
        requested_joints={name: float(value) for name, value in raw["joint_pos"].items()},
        latched=(bool(raw["latched"][0]), bool(raw["latched"][1])),
        rungs={key: int(value) for key, value in raw["rungs"].items()},
    )
    sim = LadderSim.load(
        timestep=config.timestep,
        attach_distance=config.attach_distance,
        penetration_m=config.penetration_m,
    )
    spawn = sim.spawn_penetrations(pose)
    _data, report = sim.settle(pose, hold_s=config.hold_s)
    report["spawn_penetrations"] = spawn
    report["ok"] = bool(report["ok"] and not spawn)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
