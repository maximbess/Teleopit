"""Identity written into every ladder training log.

Bump ``LADDER_CODE_VERSION`` when the ladder task, reward, or contacts change
in a way that makes an older run incomparable.
"""

from __future__ import annotations

import os

LADDER_CODE_VERSION = "latched-pose-welds"
LADDER_CODE_VERSION_NOTES = (
    "Episodes last 5 seconds. The reset writes a pose from the bank, then "
    "moves one limb inside a 25 cm ball. The other three limbs and the head "
    "stay on the measured points. Each point has a weight in [0, 1]: limbs "
    "start firm, one limb is softened half the time, and the head is usually "
    "a soft tether. Targets and weights stay fixed until the next reset. "
    "A hand the sampled pose marks as latched starts welded. A grip command "
    "of -1 opens that weld in one second, and a weld force above 100 N opens "
    "it immediately. Each open pose latch then costs 1 per second until the "
    "next reset. A pose that leaves a hand free does not weld it. Each "
    "second pays 1.25 minus the capped weighted distance, plus twice the "
    "weighted drop in per-point distance. A reset and a weight that was zero "
    "on the previous step pay no drop. Ground contact pays nothing from "
    "either tracking term and ends the episode. Action rate, self-collision, "
    "joint limits, and ankle acceleration stay on. The deadline bootstraps; "
    "touching the ground does not."
)


def record_ladder_code_version(log_dir: str) -> str:
    """Write ``code_version.txt`` into a new run directory and return the path."""

    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, "code_version.txt")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(f"{LADDER_CODE_VERSION}\n{LADDER_CODE_VERSION_NOTES}\n")
    return path
