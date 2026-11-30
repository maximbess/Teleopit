from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def endpoint():
    from scripts.g1_o6_second_foot_matrix import NativeBranch, nominal

    path = Path("docs/g1_o6/one_rung_ascent/left_foot_liftoff/whole_body/commands.npz")
    with np.load(path) as parent:
        branch = NativeBranch(parent, 978)
        targets = nominal(parent, 979)
    stages = np.array(["left_foot_traverse"] * len(targets))
    return branch, targets, stages


def test_archived_next_interval_matches_checkpoint_and_identifies_ring(endpoint):
    branch, targets, stages = endpoint
    result, trace = branch.trial(targets, stages)
    assert result["first_failure"]["time_s"] == pytest.approx(19.566)
    assert result["first_failure"]["missing_left_digits"] == ["ring"]
    assert trace["last_valid_index"] == 5
    assert trace["vertical_force_N"][-1, 2] == 0
    assert np.all(trace["fore_aft_overlap_m"] < 0)


def test_candidate_preserves_clock_and_limits_a_combined_command():
    from scripts.g1_o6_second_foot_matrix import compose

    base = np.array([[0.0, 0.0], [0.02, -0.01], [0.04, -0.02]])
    additional = np.array([[0.0, 0.0], [0.01, -0.06], [0.06, -0.06]])
    target = compose(base, [additional], np.zeros(2))
    np.testing.assert_array_equal(target[:, 0], base[:, 0])
    np.testing.assert_allclose(target[:, 1], [0, -0.02, -0.04])


def test_rejects_unapplied_jump_before_comparing_candidates(endpoint):
    branch, targets, stages = endpoint
    altered = targets.copy()
    altered[-1, 10] += 0.2
    with pytest.raises(ValueError, match="slew"):
        branch.trial(altered, stages)


def test_refuses_an_empty_execution_or_a_different_phase(endpoint):
    branch, targets, stages = endpoint
    with pytest.raises(ValueError, match="interval"):
        branch.trial(targets[:-1], stages[:-1])
    invalid = stages.copy()
    invalid[-1] = "right_foot_load"
    with pytest.raises(ValueError, match="left-foot"):
        branch.trial(targets, invalid)


def test_landing_requires_destination_load_after_source_release():
    from scripts.g1_o6_second_foot_matrix import summarize

    # Fore-aft overlap can precede top clearance. A source contact interrupts
    # the loaded interval; the terminal invalid sample cannot extend it.
    trace = {
        "time_s": np.arange(6) * 0.001,
        "fore_aft_overlap_m": np.full(6, 0.003),
        "sole_height_above_top_m": np.full(6, -0.02),
        "upper_left_foot_loaded": np.array([False, True, True, True, True, True]),
        "source_left_foot_touched": np.array([False, False, True, False, False, False]),
        "digit_force_N": np.ones((6, 2, 5)),
        "slip_m_s": np.zeros((6, 4)),
    }
    result = summarize(trace, 5, {"time_s": 0.005})
    assert result["destination_contact"]
    assert result["max_consecutive_loaded_top_s"] == pytest.approx(0.002)
    assert not result["overlap_with_clear_sole"]
    assert result["last_valid"]["time_s"] == pytest.approx(0.004)
