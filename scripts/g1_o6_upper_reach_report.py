"""Report consecutive native grasp intervals and their signed vertical loads."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.g1_o6_upper_hand_diagnostic import intervals
from scripts.view.view_native_ascent import native_inputs


def grasp_windows(time, stable, unintended, force, peaks):
    """Longest uninterrupted measured stances, including diagnostic continuations."""
    assigned = stable & (peaks[:, :, ::-1] < 1.0)
    planted = assigned[:, 2:, 1].all(axis=1) & (unintended == 0)
    right = planted & assigned[:, 1, 1]
    vertical = force[:, :, :, 2].sum(axis=2)
    result = {}
    for name, valid in (
        ("right8_and_feet3", right),
        ("mixed_stance", right & assigned[:, 0, 0]),
        ("destination_stance", right & assigned[:, 0, 1]),
    ):
        spans = intervals(valid)
        if not spans:
            result[name] = None
            continue
        a, b = max(spans, key=lambda span: span[1] - span[0])
        result[name] = {
            "start_s": float(time[a]),
            "last_sample_s": float(time[b - 1]),
            "samples": b - a,
            "mean_fz_N": vertical[a:b].mean(axis=0).tolist(),
            "last_fz_N": vertical[b - 1].tolist(),
        }
    return result


def summarize(run):
    verification, trace = native_inputs(run, run / "verification.json")
    with np.load(run / "physics.npz", allow_pickle=False) as physics:
        wrong = physics["unintended_count"]
    time = trace["time"]
    fault = verification["first_failure"]
    with np.load(run / "native_measurements.npz", allow_pickle=False) as measurements:
        result = grasp_windows(
            time, trace["stable"], wrong, trace["force"], measurements["peaks"]
        )
    fz = trace["force"][:, :, :, 2].sum(axis=2)
    end = int(np.searchsorted(time, fault["time_s"] - 1e-8)) if fault else len(time)
    if end > 0:
        result["last_sample_before_first_failure"] = {
            "time_s": float(time[end - 1]),
            "phase": str(trace["phase"][end - 1]),
            "fz_N": fz[end - 1].tolist(),
        }
    result.update(
        verdict=verification["verdict"],
        first_failure=fault,
        support_order=verification["support_order"],
        last_sample_s=float(time[-1]),
        last_fz_N=fz[-1].tolist(),
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.run), indent=2, allow_nan=False))
