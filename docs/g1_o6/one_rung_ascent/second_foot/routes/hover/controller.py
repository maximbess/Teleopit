from pathlib import Path
from scripts.g1_o6_second_foot_hover import HoverControl
import json
import argparse
import copy
from scripts.g1_o6_second_foot_matrix import NativeBranch, PARENT, fault, summarize
from teleopit.sim.g1_o6_support.pose_contacts import FINGERS
import numpy as np
import mujoco as mj


def run(route, controls, checkpoint):
    st = NativeBranch(dict(np.load(PARENT)), 912)
    d = copy.copy(st.checkpoint)
    m = st.model
    reg = HoverControl(st, d)

    hold = reg.held[:6].copy()
    rows = []
    used = []
    bad = None
    for k in range(200):
        if k >= 100:
            i = min(k - 100, len(route["time"]) - 1)
            if k == 100:
                np.testing.assert_array_equal(d.qpos, checkpoint["qpos"])
                np.testing.assert_array_equal(d.qvel, checkpoint["qvel"])
            reg.held[:6] = hold + route["swing_delta_rad"][i]
            reg.route = (
                reg.holdpos + route["sole_xyz"][i] - route["sole_xyz"][0]
            ).tolist()
        c = reg.command(d, k)
        d.ctrl[:] = c
        used.append(c.copy())
        if k < 100:
            np.testing.assert_array_equal(c, controls[k])
            mj.mj_step(m, d, nstep=20)
            mj.mj_forward(m, d)
            continue
        for j in range(20):
            mj.mj_step(m, d)
            o = st.reader.read(d)
            gap = st.gap.minimum(d)
            t = round((912 + k) * 0.02 + j * 0.001, 6)
            rows.append(st.sample(d, o, t, gap))
            bad = fault(o, "left_foot_traverse", gap)
            if bad:
                break
        if bad:
            break
        mj.mj_forward(m, d)
    trace = {key: np.array([r[key] for r in rows]) for key in rows[0]}
    first = (
        dict(
            time_s=t,
            first_gate=bad,
            unintended=o["wrong"],
            missing_left_digits=[
                n for n, ok in zip(FINGERS, o["ordered"][0, 0]) if not ok
            ],
            missing_right_digits=[
                n for n, ok in zip(FINGERS, o["ordered"][1, 0]) if not ok
            ],
        )
        if bad
        else None
    )
    report = summarize(trace, len(rows) - int(bad is not None), first)
    report["swing_progress_xyz_m"] = (
        rows[-2 if bad else -1]["sole_xyz_m"] - route["sole_xyz"][0]
    ).tolist()
    print(report, flush=True)
    return report, trace, np.array(used)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("route", type=Path)

    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    h = Path("docs/g1_o6/one_rung_ascent/second_foot/balance/hover")
    controls = np.load(h / "commands.npz")["ctrl"][912:]
    checkpoint = np.load(h / "state_20240.npz")
    r, trace, commands = run(np.load(a.route), controls, checkpoint)
    a.out.mkdir(exist_ok=True, parents=True)
    (a.out / "outcome.json").write_text(json.dumps(r, indent=2) + "\n")
    np.savez_compressed(
        a.out / "executed.npz",
        time=18.24 + np.arange(len(commands)) * 0.02,
        ctrl=commands,
    )
    np.savez_compressed(a.out / "native.npz", **trace)
