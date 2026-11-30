import numpy as np

from scripts.g1_o6_upper_reach_report import grasp_windows


def test_short_and_interrupted_contacts_are_kept_separate():
    time = np.arange(600) * 0.001
    stable = np.ones((600, 4, 2), dtype=bool)
    stable[:, 0, 1] = False
    stable[200, 1, 1] = False
    stable[400:, 0, 0] = False
    unintended = np.zeros(600, dtype=int)
    unintended[350] = 1
    force = np.zeros((600, 4, 2, 3))
    force[:, :, 1, 2] = [12.0, -2.0, 180.0, 147.0]
    peaks = np.zeros_like(stable, dtype=float)
    peaks[370, 1, 0] = 1.0
    result = grasp_windows(time, stable, unintended, force, peaks)
    assert result["right8_and_feet3"]["samples"] == 229
    assert result["right8_and_feet3"]["start_s"] == time[371]
    assert result["mixed_stance"]["samples"] == 200
    assert result["mixed_stance"]["mean_fz_N"] == [12, -2, 180, 147]
    assert result["destination_stance"] is None
