"""Score a pinned profile against the evaluation split and export a local run."""

import csv
import hashlib
import json
import os
import platform
import re
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

from forgesense.artifacts import MAX_PROFILE_BYTES, Profile, load_profile
from forgesense.audio import MAX_WAV_BYTES, AudioError
from forgesense.decision import Decision, classify
from forgesense.inspection import inspect_wav
from forgesense.manifest import Clip, read_manifest, validate_splits
from forgesense.metrics import summarize_decisions


@dataclass(frozen=True)
class Prediction:
    clip: Clip
    result: Decision
    latency_ms: float


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _read_bounded(path: Path, limit: int) -> bytes:
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"{path.name} exceeds the byte limit")
    return data


def _read_frozen_config(content: bytes) -> dict:
    config = json.loads(content)
    if not isinstance(config, dict) or set(config) != {
        "schema_version",
        "profile_sha256",
        "manifest_sha256",
        "dataset_kind",
    }:
        raise ValueError("Unexpected frozen config fields")
    if type(config["schema_version"]) is not int or config["schema_version"] != 1:
        raise ValueError("Unsupported frozen config version")
    for key in ("profile_sha256", "manifest_sha256"):
        value = config[key]
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError(f"Invalid frozen {key}")
    if config["dataset_kind"] not in ("fixture", "benchmark"):
        raise ValueError("Dataset kind must be fixture or benchmark")
    return config


def _predict(profile: Profile, clip: Clip, root: Path) -> Prediction:
    path = (root / clip.relative_path).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Clip {clip.clip_id!r} must be a file under the data root")
    data = _read_bounded(path, MAX_WAV_BYTES)
    if _sha256(data) != clip.sha256.lower():
        raise ValueError(f"WAV checksum mismatch for clip {clip.clip_id!r}")

    start = perf_counter()
    metadata = profile.metadata
    try:
        result = inspect_wav(data, profile)
    except AudioError:
        result = classify(None, metadata.threshold, metadata.margin, quality=False)
    return Prediction(clip, result, (perf_counter() - start) * 1000)


def _ranking_metrics(
    predictions: Sequence[Prediction],
) -> dict[str, float | int | None]:
    scored = [row for row in predictions if row.result.score is not None]
    positives = sum(row.clip.label == "abnormal" for row in scored)
    negatives = len(scored) - positives
    metrics = {
        "scored": len(scored),
        "scored_anomalies": positives,
        "scored_normals": negatives,
        "auroc": None,
        "average_precision": None,
        "standardized_partial_auroc_fpr_0_10": None,
    }
    if not positives or not negatives:
        return metrics

    ordered = sorted(scored, key=lambda row: float(row.result.score), reverse=True)
    scores = np.array([row.result.score for row in ordered])
    ends = np.r_[np.flatnonzero(scores[1:] != scores[:-1]), len(scores) - 1]
    tp = np.cumsum([row.clip.label == "abnormal" for row in ordered])[ends]
    tpr = np.r_[0.0, tp / positives]
    fpr = np.r_[0.0, (ends + 1 - tp) / negatives]
    cutoff = 0.1
    index = np.searchsorted(fpr, cutoff, side="right")
    cutoff_tpr = np.interp(
        cutoff, fpr[index - 1 : index + 1], tpr[index - 1 : index + 1]
    )
    partial = np.trapezoid(np.r_[tpr[:index], cutoff_tpr], np.r_[fpr[:index], cutoff])
    random_area = cutoff**2 / 2
    metrics.update(
        auroc=float(np.trapezoid(tpr, fpr)),
        average_precision=float(np.diff(tpr) @ (tp / (ends + 1))),
        standardized_partial_auroc_fpr_0_10=float(
            (1 + (partial - random_area) / (cutoff - random_area)) / 2
        ),
    )
    return metrics


def _summary(predictions: Sequence[Prediction]) -> dict:
    counts = summarize_decisions(
        (row.clip.label for row in predictions),
        (row.result.decision for row in predictions),
    )
    decided_normals = counts.true_negative + counts.false_positive
    decided_anomalies = counts.true_positive + counts.false_negative
    latency = [row.latency_ms for row in predictions]
    return {
        **asdict(counts),
        "total": counts.total,
        "coverage": counts.coverage,
        "selective_error": counts.selective_error,
        "normal_abstention_rate": counts.normal_abstention_rate,
        "anomaly_abstention_rate": counts.anomaly_abstention_rate,
        "conservative_missed_anomaly_rate": counts.conservative_missed_anomaly_rate,
        "decided_fpr": counts.false_positive / decided_normals
        if decided_normals
        else None,
        "decided_recall": counts.true_positive / decided_anomalies
        if decided_anomalies
        else None,
        "latency_p50_ms": float(np.percentile(latency, 50)),
        "latency_p95_ms": float(np.percentile(latency, 95)),
        **_ranking_metrics(predictions),
    }


def evaluate_run(
    config_path: Path,
    manifest_path: Path,
    profile_path: Path,
    data_root: Path,
    out: Path,
) -> dict:
    """Verify frozen inputs, score only evaluation rows, then publish a complete run."""
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Run already exists: {out}")
    config_bytes = _read_bounded(config_path, 16 * 1024)
    config = _read_frozen_config(config_bytes)
    manifest_bytes = _read_bounded(manifest_path, 64 * 1024 * 1024)
    profile_bytes = _read_bounded(profile_path, MAX_PROFILE_BYTES)
    if _sha256(manifest_bytes) != config["manifest_sha256"]:
        raise ValueError("Frozen manifest checksum mismatch")
    if _sha256(profile_bytes) != config["profile_sha256"]:
        raise ValueError("Frozen profile checksum mismatch")
    profile = load_profile(profile_bytes)
    clips = read_manifest(manifest_bytes)
    validate_splits(clips)
    evaluation = [clip for clip in clips if clip.split == "evaluation"]
    if any(clip.machine_type != profile.metadata.machine_type for clip in evaluation):
        raise ValueError("Evaluation machine type must match the profile")
    root = data_root.resolve(strict=True)
    predictions = [_predict(profile, clip, root) for clip in evaluation]
    metrics = {
        "dataset_kind": config["dataset_kind"],
        "machine_type": profile.metadata.machine_type,
        "overall": _summary(predictions),
        "by_domain": {
            domain: _summary([row for row in predictions if row.clip.domain == domain])
            for domain in sorted({row.clip.domain for row in predictions})
        },
    }
    provenance = {
        "config_sha256": _sha256(config_bytes),
        "dataset_version": evaluation[0].dataset_version,
        "profile": asdict(profile.metadata),
        "model_bytes": len(profile_bytes),
        "k": profile.model.k,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }
    _write_run(out, config_bytes, provenance, metrics, predictions)
    return metrics


def _write_run(
    out: Path,
    config: bytes,
    provenance: dict,
    metrics: dict,
    predictions: list[Prediction],
) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as staging:
        run = Path(staging) / "run"
        run.mkdir()
        (run / "config.json").write_bytes(config)
        for name, document in (
            ("provenance.json", provenance),
            ("metrics.json", metrics),
        ):
            (run / name).write_text(
                json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
        with (run / "predictions.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(
                (
                    "clip_id",
                    "label",
                    "domain",
                    "score",
                    "decision",
                    "reason_codes",
                    "latency_ms",
                )
            )
            for row in predictions:
                writer.writerow(
                    (
                        row.clip.clip_id,
                        row.clip.label,
                        row.clip.domain,
                        row.result.score,
                        row.result.decision,
                        "|".join(row.result.reason_codes),
                        row.latency_ms,
                    )
                )
        if out.exists() or out.is_symlink():
            raise FileExistsError(f"Run already exists: {out}")
        os.rename(run, out)
