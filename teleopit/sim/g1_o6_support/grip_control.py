"""Persistent OPEN/GRIP control for the twelve named O6 finger servos."""

from __future__ import annotations

import numpy as np

from teleopit.sim.g1_o6.holding import COMMAND_RATE_RAD_S

from .hand_profiles import (
    CLOSE_REQUEST,
    FINGER_SLICES,
    HOLD_REQUEST,
    OPEN_REQUEST,
    SIDES,
    decode_grip_request,
    finger_targets_for_request,
)


class PersistentGrip:
    """Keep one OPEN/GRIP request per hand and drive six servos independently."""

    def __init__(self, profiles: dict, *, initial: tuple[float, float] = (CLOSE_REQUEST, CLOSE_REQUEST)):
        self.profiles = profiles
        self.request = {
            side: decode_grip_request(value, CLOSE_REQUEST)
            for side, value in zip(SIDES, initial)
        }
        self.rate_rad_s = float(profiles.get("actuator_rate_rad_s", COMMAND_RATE_RAD_S))
        self.finger_ctrl = {
            side: np.asarray(profiles["hands"][side]["close"], dtype=np.float64)
            for side in SIDES
        }
        self.frozen = {side: False for side in SIDES}
        self.mode = {side: "close" for side in SIDES}
        self.progress = {side: 0 for side in SIDES}

    def set_request(self, side: str, value: float) -> float:
        if float(value) == HOLD_REQUEST:
            self.frozen[side] = True
            self.mode[side] = "hold"
            return HOLD_REQUEST
        self.frozen[side] = False
        decoded = decode_grip_request(value, self.request[side])
        if decoded == OPEN_REQUEST and self.mode[side] not in ("open", "approach"):
            self.mode[side] = "open"
            self.progress[side] = 0
        elif decoded == CLOSE_REQUEST and self.mode[side] != "close":
            self.mode[side] = "close"
            self.progress[side] = 0
        self.request[side] = decoded
        return self.request[side]

    def begin_approach(self, side: str) -> None:
        self.frozen[side] = False
        self.request[side] = OPEN_REQUEST
        self.mode[side] = "approach"
        self.progress[side] = 0

    def _trajectory(self, side: str) -> np.ndarray:
        hand = self.profiles["hands"][side]
        key = {
            "open": "open_traj",
            "approach": "approach_traj",
            "close": "close_traj",
        }.get(self.mode[side])
        if key is None or key not in hand:
            return np.zeros((0, 6))
        return np.asarray(hand[key], dtype=np.float64)

    def apply(self, ctrl: np.ndarray, dt: float) -> np.ndarray:
        command = np.asarray(ctrl, dtype=np.float64).copy()
        for side in SIDES:
            fingers = FINGER_SLICES[side]
            start = self.finger_ctrl[side]
            if self.frozen[side] or self.mode[side] == "hold":
                command[fingers] = start
            else:
                traj = self._trajectory(side)
                if len(traj):
                    index = min(self.progress[side], len(traj) - 1)
                    goal = traj[index]
                    self.progress[side] += 1
                    step = self.rate_rad_s * float(dt)
                    command[fingers] = start + np.clip(goal - start, -step, step)
                else:
                    request = self.request[side]
                    command[fingers] = finger_targets_for_request(
                        request,
                        start,
                        self.profiles,
                        side,
                        dt=dt,
                        rate_rad_s=self.rate_rad_s,
                    )
            self.finger_ctrl[side] = command[fingers].copy()
        return command

    def sync(self, ctrl: np.ndarray) -> None:
        command = np.asarray(ctrl, dtype=np.float64)
        for side in SIDES:
            self.finger_ctrl[side] = command[FINGER_SLICES[side]].copy()
            self.progress[side] = 0

    def hold(self) -> None:
        for side in SIDES:
            self.set_request(side, HOLD_REQUEST)
