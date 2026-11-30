import json
from pathlib import Path

import numpy as np

from scripts.g1_o6_second_foot_hold import CAPTURE
from scripts.g1_o6_second_foot_matrix import DT
from scripts.g1_o6_second_foot_touchdown import generate


def test_native_landing_reproduces_the_four_support_capture():
    experiment = Path("docs/g1_o6/one_rung_ascent/second_foot")
    preview = json.loads(
        (experiment / "touchdown/grasp_preview_state.json").read_bytes()
    )
    with np.load(experiment / "corridor/commands.npz") as approach:
        commands, descent_start = generate(approach, preview)
    stop = round(CAPTURE / DT)
    assert np.isclose(descent_start, 22.240)
    with np.load(experiment / "hold/commands.npz") as accepted:
        np.testing.assert_array_equal(commands, accepted["ctrl"][:stop])
