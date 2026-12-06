"""Diverse enrollment and adaptive stopping with normal-only inputs."""

from collections.abc import Iterator
from dataclasses import dataclass
from math import isfinite
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial.distance import cdist

from forgesense.scoring import KnnBaseline, SourceScaler, normal_threshold


def random_order(count: int, seed: int) -> NDArray[np.int64]:
    if type(seed) is not int or seed < 0:
        raise ValueError("Seed must be a nonnegative integer")
    return np.random.default_rng(seed).permutation(count)


def diverse_order(
    candidates: NDArray[np.float64], first_index: int
) -> Iterator[tuple[int, float]]:
    """Yield selected row indices and mean distance to the nearest selected row."""
    index = first_index
    nearest = np.full(len(candidates), np.inf)
    selected = np.zeros(len(candidates), dtype=bool)
    for _ in range(len(candidates)):
        distances = cdist(candidates, candidates[index : index + 1]).ravel()
        nearest = np.minimum(nearest, distances)
        if not np.isfinite(nearest).all():
            raise ValueError("Candidate distances must be finite")
        selected[index] = True
        yield index, float(nearest.mean())
        index = int(np.argmax(np.where(selected, -np.inf, nearest)))


@dataclass(frozen=True)
class StoppingConfig:
    max_budget: int
    min_validation: int
    threshold_tolerance: float
    score_tolerance: float
    coverage_tolerance: float
    min_budget: int = 5
    checkpoint_interval: int = 5
    epsilon: float = 1e-8
    k: int = 3

    def __post_init__(self) -> None:
        counts = (
            self.min_budget,
            self.max_budget,
            self.min_validation,
            self.checkpoint_interval,
            self.k,
        )
        if any(type(count) is not int or count < 1 for count in counts):
            raise ValueError(
                "Budgets, checkpoint interval, validation minimum and k must be positive integers"
            )
        if self.max_budget < self.min_budget:
            raise ValueError("Maximum budget must reach the minimum budget")
        tolerances = (
            self.threshold_tolerance,
            self.score_tolerance,
            self.coverage_tolerance,
        )
        if any(not isfinite(value) or value < 0 for value in tolerances):
            raise ValueError("Tolerances must be finite and nonnegative")
        if self.coverage_tolerance > 1:
            raise ValueError("Coverage tolerance must be at most one")
        if not isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("Epsilon must be finite and positive")


@dataclass(frozen=True)
class Checkpoint:
    budget: int
    threshold: float
    validation_scores: tuple[float, ...]
    relative_threshold_change: float | None
    median_relative_score_change: float | None
    normalized_coverage: float
    stable: bool


@dataclass(frozen=True)
class CalibrationResult:
    selected_indices: tuple[int, ...]
    history: tuple[Checkpoint, ...]
    stop_reason: Literal[
        "stable",
        "budget_exhausted",
        "insufficient_candidates",
        "insufficient_validation",
    ]
    candidate_count: int
    validation_count: int
    model: KnnBaseline | None = None

    @property
    def ready(self) -> bool:
        return self.model is not None


def _normal_pool(scaler: SourceScaler, values: ArrayLike) -> NDArray[np.float64]:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.shape in ((0,), (0, scaler.center.size)):
        return np.empty((0, scaler.center.size))
    return scaler.transform(matrix)


def select_and_stop(
    source_normal: ArrayLike,
    target_candidates: ArrayLike,
    normal_validation: ArrayLike,
    *,
    seed: int,
    config: StoppingConfig,
) -> CalibrationResult:
    """Fit a diverse profile without access to evaluation data."""
    scaler = SourceScaler.fit(source_normal)
    source = scaler.transform(source_normal)
    candidates = _normal_pool(scaler, target_candidates)
    validation = _normal_pool(scaler, normal_validation)
    candidate_count, validation_count = len(candidates), len(validation)
    order = random_order(candidate_count, seed)
    budget_limit = min(config.max_budget, candidate_count)
    if budget_limit < config.min_budget:
        return CalibrationResult(
            (), (), "insufficient_candidates", candidate_count, validation_count
        )
    if validation_count < config.min_validation:
        return CalibrationResult(
            (), (), "insufficient_validation", candidate_count, validation_count
        )

    indices: list[int] = []
    history: list[Checkpoint] = []
    first_coverage = 0.0
    stable_count = 0
    for index, coverage in diverse_order(candidates, int(order[0])):
        indices.append(index)
        budget = len(indices)
        if budget == 1:
            first_coverage = coverage
        scheduled = (
            budget >= config.min_budget
            and (budget - config.min_budget) % config.checkpoint_interval == 0
        )
        if not scheduled and budget != budget_limit:
            continue

        references = np.vstack((source, candidates[indices]))
        model = KnnBaseline.from_standardized(scaler, references, k=config.k)
        scores = model.score_standardized(validation)
        threshold = normal_threshold(scores)
        coverage_ratio = coverage / first_coverage if first_coverage else 0.0
        threshold_change = score_change = None
        stable = False
        if history:
            prior = history[-1]
            previous_scores = np.asarray(prior.validation_scores)
            threshold_change = abs(threshold - prior.threshold) / max(
                abs(prior.threshold), config.epsilon
            )
            score_change = float(
                np.median(
                    np.abs(scores - previous_scores)
                    / np.maximum(np.abs(previous_scores), config.epsilon)
                )
            )
            stable = scheduled and (
                threshold_change <= config.threshold_tolerance
                and score_change <= config.score_tolerance
                and coverage_ratio <= config.coverage_tolerance
            )
        history.append(
            Checkpoint(
                budget,
                threshold,
                tuple(map(float, scores)),
                threshold_change,
                score_change,
                coverage_ratio,
                stable,
            )
        )
        stable_count = stable_count + 1 if stable else 0
        if stable_count >= 2 or budget == budget_limit:
            reason = "stable" if stable_count >= 2 else "budget_exhausted"
            return CalibrationResult(
                tuple(indices),
                tuple(history),
                reason,
                candidate_count,
                validation_count,
                model,
            )

    raise AssertionError("A valid budget must end at a checkpoint")
