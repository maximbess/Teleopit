"""Grip request decoding and named O6 motor profiles."""

from __future__ import annotations

import numpy as np
import pytest

from teleopit.sim.g1_o6_support.grip_control import PersistentGrip
from teleopit.sim.g1_o6_support.ascent_launch import load_launch_model
from teleopit.sim.g1_o6_support.hand_profiles import (
    CLOSE_REQUEST,
    HOLD_REQUEST,
    OPEN_REQUEST,
    SERVO_NAMES,
    decode_grip_request,
    finger_targets_for_request,
    fit_hand_profiles,
)


def test_zero_grip_request_retains_the_previous_open_or_close() -> None:
    assert decode_grip_request(HOLD_REQUEST, CLOSE_REQUEST) == CLOSE_REQUEST
    assert decode_grip_request(HOLD_REQUEST, OPEN_REQUEST) == OPEN_REQUEST
    assert decode_grip_request(OPEN_REQUEST, CLOSE_REQUEST) == OPEN_REQUEST
    with pytest.raises(ValueError, match="previous OPEN or GRIP"):
        decode_grip_request(HOLD_REQUEST, HOLD_REQUEST)


def test_fitted_servo_names_match_the_archived_g6_model() -> None:
    model = load_launch_model()
    names = [model.actuator(i).name for i in range(model.nu)]
    assert names[29:] == list(SERVO_NAMES["left"] + SERVO_NAMES["right"])


def test_fitted_profiles_open_and_close_each_hand() -> None:
    profiles = fit_hand_profiles()
    for side in ("left", "right"):
        hand = profiles["hands"][side]
        assert len(hand["open"]) == 6
        assert max(hand["open"]) <= 0.15
        assert min(hand["close"][2:]) >= 0.4
        assert len(hand["open_traj"]) >= 1
        assert len(hand["approach_traj"]) >= 1
        assert len(hand["close_traj"]) >= 1
        opened = finger_targets_for_request(
            OPEN_REQUEST,
            np.asarray(hand["close"]),
            profiles,
            side,
            dt=0.02,
        )
        assert np.all(opened <= np.asarray(hand["close"]) + 1e-12)
        held = finger_targets_for_request(
            HOLD_REQUEST,
            opened,
            profiles,
            side,
            dt=0.02,
        )
        np.testing.assert_allclose(held, opened)


def test_persistent_grip_does_not_move_body_actuators() -> None:
    profiles = fit_hand_profiles()
    grip = PersistentGrip(profiles)
    ctrl = np.linspace(-0.2, 0.2, 41)
    start = np.asarray(profiles["hands"]["left"]["open_traj"][0] + profiles["hands"]["right"]["close"])
    ctrl[29:] = start
    grip.sync(ctrl)
    grip.set_request("right", HOLD_REQUEST)
    grip.set_request("left", OPEN_REQUEST)
    updated = grip.apply(ctrl, 0.02)
    np.testing.assert_allclose(updated[:29], ctrl[:29])
    np.testing.assert_allclose(updated[35:], ctrl[35:])
    further = updated
    for _ in range(20):
        further = grip.apply(ctrl, 0.02)
    assert further[31] < updated[31]
    held = grip.apply(ctrl, 0.02)
    np.testing.assert_allclose(held[35:], further[35:])
    grip.begin_approach("left")
    approached = grip.apply(ctrl, 0.02)
    np.testing.assert_allclose(approached[:29], ctrl[:29])
    grip.set_request("left", CLOSE_REQUEST)
    closed = grip.apply(ctrl, 0.02)
    np.testing.assert_allclose(closed[:29], ctrl[:29])
