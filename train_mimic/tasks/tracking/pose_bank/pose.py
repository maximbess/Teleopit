"""Absolute ladder poses and the seed joint expansion used to load them."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class AbsolutePose:
    name: str
    root_pos: tuple[float, float, float]
    root_rot: tuple[float, float, float, float]
    joint_pos: dict[str, float]
    requested_joints: dict[str, float]
    latched: tuple[bool, bool]
    rungs: dict[str, int]


def expand_joint_patterns(
    joint_names: list[str],
    patterns: dict[str, float],
) -> dict[str, float]:
    compiled = [(re.compile(pattern), value) for pattern, value in patterns.items()]
    values = {name: 0.0 for name in joint_names}
    for name in joint_names:
        short = name.rsplit("/", 1)[-1]
        for regex, value in compiled:
            if regex.fullmatch(short):
                values[name] = float(value)
    return values


def pitch_from_quat(root_rot: tuple[float, float, float, float]) -> float:
    w, _x, y, _z = root_rot
    return 2.0 * math.atan2(y, w)


def quat_from_pitch(pitch: float) -> tuple[float, float, float, float]:
    half = 0.5 * pitch
    return (math.cos(half), 0.0, math.sin(half), 0.0)
