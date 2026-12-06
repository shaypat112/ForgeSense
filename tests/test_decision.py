import math

import pytest

from forgesense.decision import classify
from forgesense.metrics import DecisionMetrics, summarize_decisions


@pytest.mark.parametrize(
    ("score", "expected", "reason"),
    [
        (0.749, "no_anomaly_detected", "at_or_below_threshold"),
        (0.75, "uncertain", "near_threshold"),
        (1.0, "uncertain", "near_threshold"),
        (1.25, "uncertain", "near_threshold"),
        (1.251, "review", "above_threshold"),
        (100.0, "review", "above_threshold"),
    ],
)
def test_positive_margin_boundaries(score, expected, reason):
    result = classify(score, 1.0, 0.25, quality=True)
    assert result.decision == expected
    assert result.reason_codes == (reason,)
    assert result.score == score
    assert result.threshold == 1.0


def test_zero_margin_keeps_threshold_equality_as_no_anomaly_detected():
    assert classify(1.0, 1.0, 0, quality=True).decision == "no_anomaly_detected"
    assert classify(1.001, 1.0, 0, quality=True).decision == "review"


def test_poor_quality_and_unready_profile_report_both_reasons():
    result = classify(0.1, 1.0, 0.25, quality=False, ready=False)
    assert result.decision == "uncertain"
    assert result.score is None and result.threshold is None
    assert result.reason_codes == ("poor_audio_quality", "insufficient_calibration")


def test_poor_quality_suppresses_score_even_when_profile_is_ready():
    result = classify(10.0, 1.0, 0.25, quality=False)
    assert result.decision == "uncertain"
    assert result.score is None
    assert result.threshold == 1.0
    assert result.reason_codes == ("poor_audio_quality",)


@pytest.mark.parametrize("bad_score", [None, math.nan, math.inf, -1.0])
def test_invalid_score_abstains(bad_score):
    result = classify(bad_score, 1.0, 0, quality=True)
    assert result.decision == "uncertain"
    assert result.score is None
    assert result.reason_codes == ("invalid_score",)


@pytest.mark.parametrize("bad_threshold", [math.nan, -math.inf, -1.0])
def test_invalid_threshold_abstains(bad_threshold):
    result = classify(1.0, bad_threshold, 0, quality=True)
    assert result.decision == "uncertain"
    assert result.threshold is None
    assert result.reason_codes == ("invalid_threshold",)


@pytest.mark.parametrize("margin", [-1, math.nan, math.inf])
def test_invalid_margin_rejected(margin):
    with pytest.raises(ValueError, match="Margin"):
        classify(1.0, 1.0, margin, quality=True)


def test_metrics_exclude_abstentions_from_decided_counts_and_include_missed_anomalies():
    labels = ["normal"] * 3 + ["abnormal"] * 4
    scores = [0.0, 2.0, 1.0, 0.0, 2.0, 1.0, 1.0]
    statuses = (classify(score, 1.0, 0.25, quality=True).decision for score in scores)
    metrics = summarize_decisions(labels, statuses)
    assert metrics == DecisionMetrics(1, 1, 1, 1, 1, 2)
    assert metrics.coverage == pytest.approx(4 / 7)
    assert metrics.selective_error == pytest.approx(2 / 4)
    assert metrics.normal_abstention_rate == pytest.approx(1 / 3)
    assert metrics.anomaly_abstention_rate == pytest.approx(2 / 4)
    assert metrics.conservative_missed_anomaly_rate == pytest.approx(3 / 4)


def test_empty_all_abstained_and_single_class_metrics_distinguish_zero_from_undefined():
    empty = summarize_decisions([], [])
    assert empty.coverage is None
    assert empty.conservative_missed_anomaly_rate is None

    abstained = summarize_decisions(["abnormal"], ["uncertain"])
    assert abstained.coverage == 0
    assert abstained.selective_error is None
    assert abstained.normal_abstention_rate is None
    assert abstained.conservative_missed_anomaly_rate == 1

    normal = summarize_decisions(["normal"], ["no_anomaly_detected"])
    assert normal.coverage == 1
    assert normal.selective_error == 0
    assert normal.anomaly_abstention_rate is None


def test_metrics_reject_unpaired_values_and_unknown_labels():
    with pytest.raises(ValueError):
        summarize_decisions(["normal"], [])
    with pytest.raises(ValueError, match="recognized"):
        summarize_decisions(["unknown"], ["uncertain"])
