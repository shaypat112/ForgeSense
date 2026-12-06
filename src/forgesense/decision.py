"""Convert a score and its quality and calibration checks into a decision."""

from dataclasses import dataclass
from math import isfinite
from typing import Literal

DecisionStatus = Literal["no_anomaly_detected", "review", "uncertain"]
ReasonCode = Literal[
    "poor_audio_quality",
    "insufficient_calibration",
    "invalid_threshold",
    "invalid_score",
    "near_threshold",
    "above_threshold",
    "at_or_below_threshold",
]


@dataclass(frozen=True)
class Decision:
    decision: DecisionStatus
    score: float | None
    threshold: float | None
    reason_codes: tuple[ReasonCode, ...]


def classify(
    score: float | None,
    threshold: float | None,
    margin: float,
    quality: bool,
    *,
    ready: bool = True,
) -> Decision:
    """Apply an inclusive abstention margin around a ready profile's threshold."""
    if not isfinite(margin) or margin < 0:
        raise ValueError("Margin must be finite and nonnegative")

    reasons: list[ReasonCode] = []
    valid_threshold = None
    if not ready or threshold is None:
        reasons.append("insufficient_calibration")
    elif not isfinite(threshold) or threshold < 0:
        reasons.append("invalid_threshold")
    else:
        valid_threshold = float(threshold)
    if not quality:
        reasons.insert(0, "poor_audio_quality")
    if reasons:
        return Decision("uncertain", None, valid_threshold, tuple(reasons))

    if score is None or not isfinite(score) or score < 0:
        return Decision("uncertain", None, valid_threshold, ("invalid_score",))

    # The early return above establishes that the profile has a valid threshold.
    assert valid_threshold is not None
    score = float(score)
    if margin > 0 and valid_threshold - margin <= score <= valid_threshold + margin:
        return Decision("uncertain", score, valid_threshold, ("near_threshold",))
    if score > valid_threshold:
        return Decision("review", score, valid_threshold, ("above_threshold",))
    return Decision(
        "no_anomaly_detected", score, valid_threshold, ("at_or_below_threshold",)
    )
