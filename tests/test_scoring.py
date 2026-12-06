import numpy as np
import pytest

from forgesense.fixed_budget import fit_random_budgets
from forgesense.scoring import KnnBaseline, RmsBaseline, normal_threshold


def test_rms_deviation_is_symmetric_and_threshold_uses_validation_scores():
    model = RmsBaseline.fit([0.25, 0.75])
    np.testing.assert_array_equal(model.score([0.25, 0.5, 0.75]), [1, 0, 1])
    assert normal_threshold(model.score([0.5, 0.75])) == pytest.approx(0.9)


def test_rms_handles_constant_reference():
    np.testing.assert_array_equal(RmsBaseline.fit([0.5]).score([0.5, 0.75]), [0, 0.25])


def test_knn_caps_neighbors_and_computes_hand_checked_distances():
    model = KnnBaseline.fit([[0, 0], [2, 0]])
    assert model.k == 2
    np.testing.assert_array_equal(model.score([[1, 0], [10, 0]]), [1, 9])


def test_target_reference_does_not_refit_source_scaler():
    model = KnnBaseline.fit([[0, 0], [2, 0]], [[10, 8]], k=1)
    np.testing.assert_array_equal(model.scaler.center, [1, 0])
    np.testing.assert_array_equal(model.scaler.scale, [1, 1])
    np.testing.assert_array_equal(model.score([[10, 7], [1, 0]]), [1, 1])


def test_seeded_budgets_nest_and_cap_at_pool_size():
    source = [[0], [2]]
    candidates = [[10], [11], [12]]
    validation = [[1], [3]]
    kwargs = {"budgets": (1, 2, 5), "seed": 11, "k": 1}
    results = fit_random_budgets(source, candidates, validation, **kwargs)
    other = fit_random_budgets(source, candidates, validation, **kwargs)
    first, second, capped = results
    assert first.selected_indices == second.selected_indices[:1]
    assert second.selected_indices == capped.selected_indices[:2]
    assert sorted(capped.selected_indices) == [0, 1, 2]
    assert capped.requested_budget == 5
    assert [row.selected_indices for row in results] == [row.selected_indices for row in other]
    for row in results:
        assert len(row.model.references) == len(source) + len(row.selected_indices)
        np.testing.assert_array_equal(row.model.scaler.center, [1])
        original_candidate = candidates[row.selected_indices[0]]
        np.testing.assert_array_equal(row.model.score([original_candidate]), [0])
        assert row.threshold == 1


def test_validation_changes_threshold_only():
    args = ([[0], [2]], [[10], [11]])
    first, = fit_random_budgets(*args, [[1]], budgets=[1], seed=11, k=1)
    second, = fit_random_budgets(*args, [[5]], budgets=[1], seed=11, k=1)
    np.testing.assert_array_equal(first.model.references, second.model.references)
    assert first.threshold == 1
    assert second.threshold == 3


@pytest.mark.parametrize("invalid", [[], [[float("nan")]], [[1], [float("inf")]]])
def test_knn_rejects_empty_or_nonfinite_inputs(invalid):
    with pytest.raises(ValueError):
        KnnBaseline.fit(invalid)


def test_knn_rejects_invalid_k_and_feature_width():
    with pytest.raises(ValueError, match="positive integer"):
        KnnBaseline.fit([[0]], k=0)
    with pytest.raises(ValueError, match="width"):
        KnnBaseline.fit([[0]]).score([[0, 1]])


@pytest.mark.parametrize("budgets", [[], [0], [1.5], [1, 1]])
def test_random_budgets_reject_invalid_grid(budgets):
    with pytest.raises(ValueError, match="[Bb]udgets"):
        fit_random_budgets([[0]], [[1]], [[2]], budgets=budgets, seed=11)
