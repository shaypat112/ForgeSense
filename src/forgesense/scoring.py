"""Normal-reference scores for the RMS and log-Mel baselines."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial.distance import cdist


def _rms_values(values: ArrayLike) -> NDArray[np.float64]:
    rms = np.asarray(values, dtype=np.float64)
    if rms.ndim != 1 or not rms.size or not np.isfinite(rms).all() or np.any(rms < 0):
        raise ValueError("Expected a nonempty vector of finite, nonnegative RMS values")
    return rms


@dataclass(frozen=True)
class RmsBaseline:
    center: float
    scale: float

    @classmethod
    def fit(cls, source_normal_rms: ArrayLike) -> "RmsBaseline":
        rms = _rms_values(source_normal_rms)
        scale = float(rms.std())
        return cls(float(rms.mean()), scale if scale > 0 else 1.0)

    def score(self, rms: ArrayLike) -> NDArray[np.float64]:
        return np.abs(_rms_values(rms) - self.center) / self.scale


def feature_matrix(values: ArrayLike, width: int | None = None) -> NDArray[np.float64]:
    features = np.asarray(values, dtype=np.float64)
    if features.ndim != 2 or not features.shape[0] or not features.shape[1]:
        raise ValueError("Expected a nonempty clip-by-feature matrix")
    if width is not None and features.shape[1] != width:
        raise ValueError("Feature width does not match source data")
    if not np.isfinite(features).all():
        raise ValueError("Features must be finite")
    return features


@dataclass(frozen=True)
class SourceScaler:
    center: NDArray[np.float64]
    scale: NDArray[np.float64]

    @classmethod
    def fit(cls, source_normal: ArrayLike) -> "SourceScaler":
        features = feature_matrix(source_normal)
        std = features.std(axis=0)
        return cls(features.mean(axis=0), np.where(std > 0, std, 1.0))

    def transform(self, features: ArrayLike) -> NDArray[np.float64]:
        matrix = feature_matrix(features, width=self.center.size)
        return (matrix - self.center) / self.scale


@dataclass(frozen=True)
class KnnBaseline:
    scaler: SourceScaler
    references: NDArray[np.float64]
    k: int

    @classmethod
    def fit(
        cls, source_normal: ArrayLike, target_normal: ArrayLike | None = None, *, k: int = 3
    ) -> "KnnBaseline":
        source = feature_matrix(source_normal)
        scaler = SourceScaler.fit(source)
        references = scaler.transform(source)
        if target_normal is not None:
            references = np.vstack((references, scaler.transform(target_normal)))
        return cls.from_standardized(scaler, references, k=k)

    @classmethod
    def from_standardized(
        cls, scaler: SourceScaler, references: ArrayLike, *, k: int
    ) -> "KnnBaseline":
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer")
        matrix = feature_matrix(references, width=scaler.center.size)
        return cls(scaler, matrix, min(k, len(matrix)))

    def score(self, features: ArrayLike) -> NDArray[np.float64]:
        return self.score_standardized(self.scaler.transform(features))

    def score_standardized(self, features: ArrayLike) -> NDArray[np.float64]:
        queries = feature_matrix(features, width=self.scaler.center.size)
        scores = np.empty(len(queries), dtype=np.float64)
        # Bound the temporary pairwise distance matrix for long query lists.
        for start in range(0, len(queries), 64):
            distances = cdist(queries[start : start + 64], self.references)
            nearest = np.partition(distances, self.k - 1, axis=1)[:, : self.k]
            scores[start : start + len(nearest)] = nearest.mean(axis=1)
        if not np.isfinite(scores).all():
            raise ValueError("kNN scores must be finite")
        return scores


def normal_threshold(validation_scores: ArrayLike) -> float:
    """Calibrate the 90th percentile using separate normal validation scores."""
    return float(np.quantile(_rms_values(validation_scores), 0.90, method="linear"))
