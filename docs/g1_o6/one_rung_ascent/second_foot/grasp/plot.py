"""Compare the last 80 ms of the three matched failure windows."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = Path(__file__).parent
colors = ["#a4550c", "#0e7490", "#686185", "#ad2849", "#438353"]
cases = [
    ("advance", "Earlier advance", 19.451, 1),
    ("nominal", "Whole-body control", 19.566, 3),
    ("ring", "Whole-body + ring closure", 19.566, 3),
]
fig, axes = plt.subplots(3, 3, figsize=(12.4, 8.7), sharex=True, sharey="row")
fig.subplots_adjust(
    top=0.836, bottom=0.105, left=0.09, right=0.981, hspace=0.23, wspace=0.13
)
fig.suptitle(
    "The first lost digit precedes the slip-limit crossing",
    x=0.09,
    y=0.972,
    ha="left",
    fontweight="bold",
    fontsize=18,
)
fig.text(
    0.09,
    0.921,
    "Three independent lower launches  |  Each column is aligned to its first invalid native sample",
    fontsize=11,
    color="#414953",
)
for col, (key, label, failure, digit) in enumerate(cases):
    trace = np.load(out / (key + ".npz"))
    rel = np.rint((trace["time_s"] - failure) * 1000)
    selection = (rel >= -80) & (rel <= 8)
    x = rel[selection]
    axs = axes[:, col]
    for ax in axs:
        ax.axvline(0, color="#444b57", lw=1, ls="--", zorder=0)
        ax.grid(axis="y", color="#d6d9dc", lw=0.6)
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_xlim(-80, 8)
    axs[0].set_title(
        f"{label}\n{failure:.3f} s · left {trace['digit_names'][digit]}",
        fontsize=11,
        loc="left",
        pad=8,
    )
    for j, (color, name) in enumerate(zip(colors, trace["digit_names"], strict=True)):
        axs[0].plot(
            x, trace["digit_load_N"][selection, j], color=color, lw=1.3, label=str(name)
        )
    axs[0].scatter(0, 0, facecolor="white", edgecolor=colors[digit], zorder=5, s=26)
    # Native point velocity on the digit at the force-weighted contact point.
    # Both controls have one contact on the lost digit on the approach to first failure.
    v = trace["contact_velocity_world_m_s"][selection, digit]
    normal = trace["contact_normal_world"][selection, digit]
    vnormal = (v * normal).sum(axis=1) * 1e3
    axs[1].axhline(0, color="#adb2b5", lw=0.8)
    axs[1].plot(x, vnormal, color=colors[digit], lw=1.5)
    axs[1].scatter([0], [0], marker="x", color="black", s=22, zorder=5)
    for j, (name, color) in enumerate(
        zip(
            ["Left hand", "Right hand", "Right foot"],
            ["#ad2849", "#686185", "#0e7490"],
            strict=True,
        )
    ):
        axs[2].plot(
            x,
            trace["anchor_slip_m_s"][selection, j] * 1000,
            color=color,
            lw=1.5,
            label=name,
        )
    axs[2].axhline(20, color="#545454", ls=":", lw=1.2)
    axs[2].set_xticks([-80, -60, -40, -20, 0])
axes[0, 0].set_ylabel("Left digit normal load (N)")
axes[1, 0].set_ylabel("Pad velocity along\ncontact normal (mm/s)")
axes[2, 0].set_ylabel("Anchored slip (mm/s)")
axes[0, 0].legend(ncol=3, fontsize=7, loc="upper left", framealpha=0.89)
axes[2, 0].legend(fontsize=7, loc="upper left", framealpha=0.89)
axes[2, 2].text(-78, 21, "20 mm/s limit", fontsize=8, color="#505050")
fig.text(0.525, 0.055, "Time from first failed sample (ms)", ha="center", fontsize=11)
fig.text(
    0.09,
    0.011,
    "× marks absence of a contact normal. Positive normal velocity points away from the rung. Samples after zero are diagnostic.",
    fontsize=9,
    color="#414953",
)
fig.savefig(out / "first_failure.png", dpi=180, facecolor="white")
