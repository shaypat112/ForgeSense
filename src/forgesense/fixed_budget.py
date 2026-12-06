"""Build repeatable fixed-budget baselines from normal splits only."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import islice
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from forgesense.calibration import diverse_order, random_order
from forgesense.scoring import KnnBaseline, SourceScaler, normal_threshold


@dataclass(frozen=True)
class BudgetBaseline:
    requested_budget: int
    selected_indices: tuple[int, ...]
    model: KnnBaseline
    threshold: float


def fit_random_budgets(
    source_normal: ArrayLike,
    target_candidates: ArrayLike,
    normal_validation: ArrayLike,
    *,
    budgets: Sequence[int],
    seed: int,
    k: int = 3,
) -> tuple[BudgetBaseline, ...]:
    """Use prefixes of one seeded order per run and keep validation separate."""
    return fit_fixed_budgets(
        source_normal,
        target_candidates,
        normal_validation,
        budgets=budgets,
        seed=seed,
        k=k,
        selection="random",
    )


def fit_fixed_budgets(
    source_normal: ArrayLike,
    target_candidates: ArrayLike,
    normal_validation: ArrayLike,
    *,
    budgets: Sequence[int],
    seed: int,
    selection: Literal["random", "diverse"],
    k: int = 3,
) -> tuple[BudgetBaseline, ...]:
    """Fit fixed budgets using nested random or max-min prefixes."""
    if not len(budgets) or any(
        type(budget) is not int or budget < 1 for budget in budgets
    ):
        raise ValueError("Budgets must contain positive integers")
    if len(set(budgets)) != len(budgets):
        raise ValueError("Requested budgets must be unique")
    if selection not in ("random", "diverse"):
        raise ValueError("Selection must be random or diverse")

    scaler = SourceScaler.fit(source_normal)
    source = scaler.transform(source_normal)
    candidates = scaler.transform(target_candidates)
    validation = scaler.transform(normal_validation)
    order = random_order(len(candidates), seed)
    if selection == "diverse":
        diverse = diverse_order(candidates, int(order[0]))
        order = np.asarray([index for index, _ in islice(diverse, max(budgets))])

    results = []
    for requested in budgets:
        selected = order[:requested]
        references = np.vstack((source, candidates[selected]))
        model = KnnBaseline.from_standardized(scaler, references, k=k)
        threshold = normal_threshold(model.score_standardized(validation))
        indices = tuple(int(index) for index in selected)
        results.append(BudgetBaseline(requested, indices, model, threshold))
    return tuple(results)
