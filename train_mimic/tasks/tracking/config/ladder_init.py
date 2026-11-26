"""Climbing initial pose, with no simulator imports.

The mjlab ladder robot uses these values as its reset state. A prototype can
read the same pose without compiling MuJoCo.

Feet stand on 0-based rung 3 with the mass over the tread. The knees are
nearly straight so the shins stay behind the rung above, and the torso
follows the rail. Hands hold rung 7 from the climber's side, left hand on
the left and right hand on the right. The elbows hang below the shoulders
and the forearms reach forward to the rung. The wrists stay near neutral.
The grip stays clear of the wood. Under the training position targets both
welds stay under 50 N and the pelvis stays under the overspeed trip.

``LADDER_POSE_BANK`` is the reset distribution for body-point targets.
Training draws one entry uniformly. The first entry is this keyframe and
stays the robot default state. Every other entry is a JSON file in
``ladder_poses/``. Add a pose by dropping another file in that directory.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

LADDER_INITIAL_ROOT_POS = (-0.816186, 0.0, 1.576016)
# wxyz. A pitch about +Y of about 0.082 rad, with the waist sharing the rail lean.
LADDER_INITIAL_ROOT_ROT = (0.999150, 0.0, 0.041219, 0.0)
LADDER_INITIAL_JOINT_POS = {
    ".*_hip_pitch_joint": -0.135494,
    "left_hip_roll_joint": 0.003396,
    "right_hip_roll_joint": -0.003396,
    ".*_knee_joint": 0.063312,
    ".*_ankle_pitch_joint": -0.014484,
    "waist_pitch_joint": 0.060937,
    ".*_shoulder_pitch_joint": 0.065580,
    "left_shoulder_roll_joint": 0.569310,
    "right_shoulder_roll_joint": -0.569310,
    "left_shoulder_yaw_joint": -0.392490,
    "right_shoulder_yaw_joint": 0.392490,
    ".*_elbow_joint": 0.754930,
    "left_wrist_roll_joint": 0.003620,
    "right_wrist_roll_joint": -0.003620,
    ".*_wrist_pitch_joint": -0.165270,
    "left_wrist_yaw_joint": -0.018650,
    "right_wrist_yaw_joint": 0.018650,
}


@dataclass(frozen=True)
class LadderPose:
    """One reset pose. Joint values are regex patterns, as in the robot cfg.

    ``latched`` is ``(left_hand, right_hand)``. A true entry means that hand
    starts welded to the rung it is already touching.
    """

    root_pos: tuple[float, float, float]
    root_rot: tuple[float, float, float, float]
    joint_pos: dict[str, float]
    latched: tuple[bool, bool] = (False, False)
    name: str = ""


LADDER_INITIAL_POSE = LadderPose(
    root_pos=LADDER_INITIAL_ROOT_POS,
    root_rot=LADDER_INITIAL_ROOT_ROT,
    joint_pos=dict(LADDER_INITIAL_JOINT_POS),
)
LADDER_POSES_DIR = Path(__file__).resolve().parent / "ladder_poses"


def load_ladder_poses(directory: Path | None = None) -> tuple[LadderPose, ...]:
    """Load every ``*.json`` pose in ``directory``, sorted by filename."""

    folder = directory or LADDER_POSES_DIR
    if not folder.is_dir():
        return ()
    return tuple(_pose_from_json(path) for path in sorted(folder.glob("*.json")))


def _pose_from_json(path: Path) -> LadderPose:
    payload = json.loads(path.read_text())
    root_pos = _float_triple(payload, "root_pos", path)
    root_rot = payload.get("root_rot")
    if not isinstance(root_rot, list) or len(root_rot) != 4:
        raise ValueError(f"{path} root_rot must be four numbers")
    joints = payload.get("joint_pos")
    if not isinstance(joints, dict) or not joints:
        raise ValueError(f"{path} joint_pos must be a non-empty object")
    latched = payload.get("latched", [False, False])
    if (
        not isinstance(latched, list)
        or len(latched) != 2
        or any(not isinstance(item, bool) for item in latched)
    ):
        raise ValueError(f"{path} latched must be two booleans")
    name = payload.get("name") or path.stem
    return LadderPose(
        root_pos=root_pos,
        root_rot=tuple(float(value) for value in root_rot),
        joint_pos={str(key): float(value) for key, value in joints.items()},
        latched=(latched[0], latched[1]),
        name=str(name),
    )


def _float_triple(payload: dict, key: str, path: Path) -> tuple[float, float, float]:
    value = payload.get(key)
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{path} {key} must be three numbers")
    return (float(value[0]), float(value[1]), float(value[2]))


LADDER_POSE_BANK = (LADDER_INITIAL_POSE, *load_ladder_poses())
