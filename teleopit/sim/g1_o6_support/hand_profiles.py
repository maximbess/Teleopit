"""Named O6 motor profiles fitted from the archived G6 ascent commands."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from teleopit.sim.g1_o6.holding import COMMAND_RATE_RAD_S
from teleopit.sim.o6_hand import ACTIVE_NAMES

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_COMMANDS = ROOT / "docs/g1_o6/one_rung_ascent/hand_loads/ascent_commands.npz"

SIDES = ("left", "right")
FINGER_COUNT = 6
BODY_ACTUATORS = 29
FINGER_SLICES = {"left": slice(29, 35), "right": slice(35, 41)}
def _digit_name(side: str, name: str) -> str:
    prefix = "lh" if side == "left" else "rh"
    return name.replace("rh_", f"{prefix}_", 1)


SERVO_NAMES = {
    side: tuple(f"{side}_o6_{_digit_name(side, name)}_servo" for name in ACTIVE_NAMES)
    for side in SIDES
}
OPEN_REQUEST = -1.0
HOLD_REQUEST = 0.0
CLOSE_REQUEST = 1.0
REQUEST_VALUES = (OPEN_REQUEST, HOLD_REQUEST, CLOSE_REQUEST)


def decode_grip_request(value: float, previous: float) -> float:
    """Map demonstration −1/0/+1 onto a persistent OPEN/GRIP request."""

    request = float(value)
    if request not in REQUEST_VALUES:
        raise ValueError(f"grip request must be -1, 0 or +1, got {value}")
    if request == HOLD_REQUEST:
        if previous not in (OPEN_REQUEST, CLOSE_REQUEST):
            raise ValueError("hold requires a previous OPEN or GRIP request")
        return float(previous)
    return request


def _phase_slice(phase: np.ndarray, name: str) -> np.ndarray:
    index = np.flatnonzero(phase == name)
    if index.size == 0:
        raise ValueError(f"ascent commands have no phase {name!r}")
    return index


def fit_hand_profiles(commands: Path | str = DEFAULT_COMMANDS) -> dict:
    """Fit open, approach, close and hold targets from named motor commands."""

    commands = Path(commands)
    with np.load(commands, allow_pickle=False) as saved:
        ctrl = np.asarray(saved["ctrl"], dtype=np.float64)
        phase = np.asarray(saved["phase"])
        grip = np.asarray(saved["grip"], dtype=np.float64)
        time = np.asarray(saved["time"], dtype=np.float64)
    if ctrl.ndim != 2 or ctrl.shape[1] != BODY_ACTUATORS + 2 * FINGER_COUNT:
        raise ValueError("ascent ctrl must have 41 named actuators")

    profiles = {
        "commands": str(commands),
        "actuator_rate_rad_s": COMMAND_RATE_RAD_S,
        "hands": {},
    }
    for side in SIDES:
        release = _phase_slice(phase, f"{side}_hand_release")
        retreat = _phase_slice(phase, f"{side}_hand_retreat")
        traverse = _phase_slice(phase, f"{side}_hand_traverse")
        approach = _phase_slice(phase, f"{side}_hand_approach")
        close = _phase_slice(phase, f"{side}_hand_close")
        fingers = FINGER_SLICES[side]
        opened = ctrl[retreat[-1], fingers]
        closed = ctrl[close[-1], fingers]
        hold = ctrl[_phase_slice(phase, "final_hold")[-1], fingers]
        open_idx = np.concatenate([release, retreat, traverse])
        profiles["hands"][side] = {
            "servo_names": list(SERVO_NAMES[side]),
            "open": opened.tolist(),
            "approach": ctrl[approach[-1], fingers].tolist(),
            "close": closed.tolist(),
            "open_traj": ctrl[open_idx, fingers].tolist(),
            "approach_traj": ctrl[approach, fingers].tolist(),
            "close_traj": ctrl[close, fingers].tolist(),
            "hold": hold.tolist(),
            "release_start_s": float(time[release[0]]),
            "close_end_s": float(time[close[-1]]),
            "open_request_samples": int(np.sum(grip[:, SIDES.index(side)] < 0)),
            "close_request_samples": int(np.sum(grip[:, SIDES.index(side)] > 0)),
        }
        if np.max(opened) > 0.15:
            raise ValueError(f"{side} open profile is not an open hand: {opened}")
        if np.min(closed[2:]) < 0.4:
            raise ValueError(f"{side} close profile is not a closed hand: {closed}")
    return profiles


def finger_targets_for_request(
    request: float,
    current: np.ndarray,
    profiles: dict,
    side: str,
    *,
    dt: float,
    rate_rad_s: float = COMMAND_RATE_RAD_S,
) -> np.ndarray:
    """Slew six named finger servos toward the requested open or close pose."""

    hand = profiles["hands"][side]
    current = np.asarray(current, dtype=np.float64)
    if request == HOLD_REQUEST:
        goal = current
    elif request == OPEN_REQUEST:
        goal = np.asarray(hand["open"], dtype=np.float64)
    elif request == CLOSE_REQUEST:
        goal = np.asarray(hand["close"], dtype=np.float64)
    else:
        raise ValueError(f"grip request must be -1, 0 or +1, got {request}")
    step = float(rate_rad_s) * float(dt)
    return current + np.clip(goal - current, -step, step)
