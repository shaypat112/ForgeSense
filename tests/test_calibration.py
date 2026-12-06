from dataclasses import replace

import numpy as np
import pytest

from forgesense.calibration import (
    StoppingConfig,
    diverse_order,
    random_order,
    select_and_stop,
)
from forgesense.fixed_budget import fit_fixed_budgets


def config(**changes):
    defaults = StoppingConfig(
        max_budget=20,
        min_validation=2,
        threshold_tolerance=0,
        score_tolerance=0,
        coverage_tolerance=1,
        k=1,
    )
    return replace(defaults, **changes)


def test_max_min_ties_use_first_remaining_index_and_duplicates_are_distinct_rows():
    candidates = np.array([[0.0], [-2.0], [2.0], [0.0]])
    assert list(diverse_order(candidates, first_index=0)) == [
        (0, 1.0),
        (1, 0.5),
        (2, 0.0),
        (3, 0.0),
    ]


def test_fixed_diverse_and_adaptive_share_initial_seed_and_matched_budget():
    source = [[0], [2]]
    candidates = [[10], [11], [12], [13], [14], [15]]
    validation = [[1], [3]]
    args = (source, candidates, validation)
    random = fit_fixed_budgets(*args, budgets=[3], seed=11, selection="random", k=1)[0]
    diverse = fit_fixed_budgets(
        *args, budgets=[1, 3], seed=11, selection="diverse", k=1
    )
    adaptive = select_and_stop(
        *args, seed=11, config=config(min_budget=1, max_budget=3)
    )
    assert random.selected_indices[:1] == diverse[0].selected_indices
    assert diverse[1].selected_indices == adaptive.selected_indices
    assert diverse[1].threshold == adaptive.history[-1].threshold
    np.testing.assert_array_equal(
        diverse[1].model.references, adaptive.model.references
    )


def test_unchanging_zero_scores_stop_at_third_default_checkpoint():
    args = ([[0]], np.zeros((20, 1)), [[0], [0]])
    result = select_and_stop(*args, seed=11, config=config(coverage_tolerance=0))
    repeat = select_and_stop(*args, seed=11, config=config(coverage_tolerance=0))
    assert result.ready
    assert result.stop_reason == "stable"
    assert result.selected_indices == repeat.selected_indices
    assert result.history == repeat.history
    assert [row.budget for row in result.history] == [5, 10, 15]
    assert [row.stable for row in result.history] == [False, True, True]
    assert result.history[-1].normalized_coverage == 0
    assert result.history[-1].median_relative_score_change == 0


def test_score_change_resets_consecutive_stability():
    candidates = np.empty((6, 1))
    candidates[random_order(6, seed=11), 0] = [0, 20, 10, 5, 15, 2]
    result = select_and_stop(
        [[100]],
        candidates,
        [[10], [10]],
        seed=11,
        config=config(min_budget=1, checkpoint_interval=1),
    )
    assert result.stop_reason == "stable"
    assert [row.threshold for row in result.history] == [10, 10, 0, 0, 0]
    assert [row.stable for row in result.history] == [False, True, False, True, True]
    assert result.history[2].relative_threshold_change == 1


def test_coverage_gate_and_final_partial_checkpoint():
    candidates = np.arange(20).reshape(-1, 1)
    result = select_and_stop(
        [[0]],
        candidates,
        [[0], [0]],
        seed=11,
        config=config(max_budget=16, coverage_tolerance=0),
    )
    assert result.stop_reason == "budget_exhausted"
    assert [row.budget for row in result.history] == [5, 10, 15, 16]
    assert result.history[1].median_relative_score_change == 0
    assert result.history[1].normalized_coverage > 0
    assert not any(row.stable for row in result.history)
    assert len(result.selected_indices) == len(set(result.selected_indices)) == 16


@pytest.mark.parametrize(
    ("candidates", "validation", "reason"),
    [
        ([], [[0], [1]], "insufficient_candidates"),
        ([[0], [1]], [[0], [1]], "insufficient_candidates"),
        (np.zeros((5, 1)), [], "insufficient_validation"),
        (np.zeros((5, 1)), [[0]], "insufficient_validation"),
    ],
)
def test_insufficient_inputs_produce_unready_result(candidates, validation, reason):
    result = select_and_stop([[0]], candidates, validation, seed=11, config=config())
    assert not result.ready
    assert result.stop_reason == reason
    assert result.history == result.selected_indices == ()


@pytest.mark.parametrize(
    "changes",
    [
        {"max_budget": 4},
        {"checkpoint_interval": 0},
        {"coverage_tolerance": 1.1},
        {"epsilon": 0},
        {"score_tolerance": np.nan},
    ],
)
def test_invalid_stopping_config_rejected(changes):
    with pytest.raises(ValueError):
        config(**changes)
