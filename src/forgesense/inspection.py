"""Shared scoring entry point for local inspection clients."""

from pathlib import Path

from forgesense.artifacts import Profile
from forgesense.audio import AudioQualityError, load_wav
from forgesense.decision import Decision, classify
from forgesense.features import logmel_stats


def inspect_wav(source: Path | bytes, profile: Profile) -> Decision:
    metadata = profile.metadata
    try:
        clip = load_wav(source)
    except AudioQualityError:
        return classify(None, metadata.threshold, metadata.margin, quality=False)
    score = float(profile.model.score(logmel_stats(clip)[None, :])[0])
    return classify(score, metadata.threshold, metadata.margin, quality=True)
