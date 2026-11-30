from pathlib import Path
import numpy as np
import json
from scripts.g1_o6_second_foot_matrix import NativeBranch, PARENT

p = Path("docs/g1_o6/one_rung_ascent/second_foot/routes/hover")
record = np.load(p / "executed.npz")
original = dict(np.load(PARENT))
base = NativeBranch(original, 912)
ctrl = np.r_[original["ctrl"][:912], record["ctrl"]]
phase = np.array(["left_foot_traverse"] * len(ctrl))
out, tr = base.trial(ctrl, phase)
saved = np.load(p / "native.npz")
rows = tr["time_s"] >= 20.24
metrics = {
    k: float(np.max(abs(saved[k] - tr[k][rows])))
    for k in [
        "time_s",
        "sole_xyz_m",
        "slip_m_s",
        "vertical_force_N",
        "digit_force_N",
        "fore_aft_overlap_m",
    ]
}
report = {
    "from_prepared_lower_launch": True,
    "baseline_intervals": 912,
    "applied_braking_and_route_intervals": len(record["time"]),
    "failure": out["first_failure"],
    "right_foot_slip_failed_sample_m_s": tr["slip_m_s"][-1, 3],
    "trace_max_abs_error": metrics,
}
assert (
    out["first_failure"]
    == json.loads((p / "outcome.json").read_text())["first_failure"]
)
assert max(metrics.values()) == 0
(p / "replay.json").write_text(json.dumps(report, indent=2) + "\n")
print(report)
