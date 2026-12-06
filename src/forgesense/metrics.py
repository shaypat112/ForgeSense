"""Decision metrics with explicit counts for abstentions in each class."""

from collections.abc import Iterable
from dataclasses import dataclass

from forgesense.decision import DecisionStatus


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


@dataclass(frozen=True)
class DecisionMetrics:
    true_negative: int
    false_positive: int
    false_negative: int
    true_positive: int
    normal_abstained: int
    anomaly_abstained: int

    @property
    def decided(self) -> int:
        return (
            self.true_negative
            + self.false_positive
            + self.false_negative
            + self.true_positive
        )

    @property
    def total(self) -> int:
        return self.decided + self.normal_abstained + self.anomaly_abstained

    @property
    def coverage(self) -> float | None:
        return _rate(self.decided, self.total)

    @property
    def selective_error(self) -> float | None:
        return _rate(self.false_positive + self.false_negative, self.decided)

    @property
    def normal_abstention_rate(self) -> float | None:
        return _rate(
            self.normal_abstained,
            self.true_negative + self.false_positive + self.normal_abstained,
        )

    @property
    def anomaly_abstention_rate(self) -> float | None:
        return _rate(
            self.anomaly_abstained,
            self.true_positive + self.false_negative + self.anomaly_abstained,
        )

    @property
    def conservative_missed_anomaly_rate(self) -> float | None:
        missed = self.false_negative + self.anomaly_abstained
        return _rate(missed, self.true_positive + missed)


def summarize_decisions(
    labels: Iterable[str], decisions: Iterable[DecisionStatus]
) -> DecisionMetrics:
    """Count paired manifest labels and decision statuses in matching order."""
    counts: dict[tuple[str, DecisionStatus], int] = {
        ("normal", "no_anomaly_detected"): 0,
        ("normal", "review"): 0,
        ("abnormal", "no_anomaly_detected"): 0,
        ("abnormal", "review"): 0,
        ("normal", "uncertain"): 0,
        ("abnormal", "uncertain"): 0,
    }
    for label, decision in zip(labels, decisions, strict=True):
        key = label, decision
        if key not in counts:
            raise ValueError("Expected a manifest label and a recognized decision")
        counts[key] += 1
    return DecisionMetrics(
        true_negative=counts["normal", "no_anomaly_detected"],
        false_positive=counts["normal", "review"],
        false_negative=counts["abnormal", "no_anomaly_detected"],
        true_positive=counts["abnormal", "review"],
        normal_abstained=counts["normal", "uncertain"],
        anomaly_abstained=counts["abnormal", "uncertain"],
    )
