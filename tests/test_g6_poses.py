"""G6 pose inventory mapping and native-stance physical hold."""

from __future__ import annotations

import numpy as np

from train_mimic.tasks.tracking.pose_bank.g6_fit import csv_rung_to_g6, intent_modes, load_inventory
from train_mimic.tasks.tracking.pose_bank.g6_validate import hold_pose, load_g6


def test_inventory_candidates_are_zero_based_and_map_to_g6_names() -> None:
    assert csv_rung_to_g6(-1) == -1
    assert csv_rung_to_g6(5) == 6
    seed = next(row for row in load_inventory() if row["source"] == "ladder_init.py")
    spec = intent_modes(seed)
    assert spec["rungs_1based"] == (6, 6, 3, 3)
    assert spec["latched"] == (True, True)


def test_native_g6_stance_holds_for_two_seconds_without_welds() -> None:
    env, _residual, profiles = load_g6()
    assert env.model.neq == 10
    report = hold_pose(
        env,
        profiles,
        rungs_1based=(7, 7, 2, 2),
        latched=(True, True),
        close_s=0.0,
        hold_s=2.0,
    )
    assert report["ok"], report["reasons"]
    assert report["grasp"] == [True, True]
    assert all(report["loaded"])
    assert max(report["slip_m"]) <= 0.010
    assert report["welds"] == 0
    assert report["joint_couplings"] == 10
