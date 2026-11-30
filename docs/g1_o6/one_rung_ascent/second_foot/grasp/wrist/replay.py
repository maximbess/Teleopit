"""Repeat the wrist follow-up against a byte-identical frozen matrix."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT))
from scripts.g1_o6_second_foot_matrix import NativeBranch, PARENT, compose  # noqa: E402


def replay(matrix):
    report = json.loads(Path(__file__).with_name("report.json").read_text())
    if (
        hashlib.sha256(matrix.read_bytes()).hexdigest()
        != report["frozen_matrix_sha256"]
    ):
        raise ValueError("The input matrix differs from the tested command archive.")
    with np.load(matrix) as inputs, np.load(PARENT) as parent:
        stage = NativeBranch(parent, int(inputs["start_tick"]))
        ctrl = inputs["ctrl_" + report["frozen_route"]]
        phase = inputs["phase_" + report["frozen_route"]]
    model = stage.model
    arm = [
        model.actuator(name).id
        for name in np.load(Path(__file__).with_name("wrist_delta.npz"))[
            "actuator_names"
        ]
    ]
    bounds = model.jnt_range[model.actuator_trnid[:, 0]]
    u = np.clip(
        (np.arange(len(ctrl)) - report["start_tick"] + 1) / report["ramp_ticks"], 0, 1
    )
    ramp = u * u * (3 - 2 * u)
    for case in report["candidates"]:
        targets = ctrl.copy()
        targets[:, arm] += ramp[:, None] * case["plateau_7_left_arm_rad"]
        targets = compose(np.clip(targets, *bounds.T), [], ctrl[0])
        outcome, _ = stage.trial(targets, phase)
        failure = outcome["first_failure"]
        assert failure["time_s"] == case["first_failure_s"]
        assert failure["missing_left_digits"] == case["missing_digits"]
        np.testing.assert_allclose(
            -1000 * outcome["last_valid"]["fore_aft_overlap_m"],
            case["foot_front_shortfall_mm"],
            rtol=0,
            atol=1e-8,
        )
        print(case["mechanism"], case["amplitude_mm"], failure["time_s"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    replay(parser.parse_args().matrix)
