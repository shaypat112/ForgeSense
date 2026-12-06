"""Read and validate declared dataset metadata before loading audio."""

import csv
import io
import re
from dataclasses import dataclass, fields
from pathlib import Path, PurePosixPath, PureWindowsPath


@dataclass(frozen=True)
class Clip:
    clip_id: str
    relative_path: str
    dataset_version: str
    machine_type: str
    section_id: str
    domain: str
    label: str
    recording_group: str
    split: str
    sha256: str


COLUMNS = tuple(field.name for field in fields(Clip))
SPLITS = ("source_fit", "target_candidate", "normal_validation", "evaluation")


def read_manifest(path: Path | bytes) -> tuple[Clip, ...]:
    """Load the declared CSV schema with UTF-8 encoding."""
    source = (
        io.StringIO(path.decode("utf-8"), newline="")
        if isinstance(path, bytes)
        else path.open(encoding="utf-8", newline="")
    )
    with source as stream:
        reader = csv.DictReader(stream, strict=True)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError("unexpected manifest header")
        clips = []
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"line {reader.line_num}: wrong number of columns")
            clips.append(Clip(**{key: value.strip() for key, value in row.items()}))
    return tuple(clips)


def validate_splits(clips: tuple[Clip, ...]) -> dict[str, int]:
    """Check split roles and isolation, then return raw clip counts."""
    counts = dict.fromkeys(SPLITS, 0)
    seen_ids: set[str] = set()
    seen_paths: set[PurePosixPath] = set()
    hash_splits: dict[str, str] = {}
    group_splits: dict[str, str] = {}
    versions: set[str] = set()

    for clip in clips:
        prefix = f"clip {clip.clip_id!r}"
        if any(not getattr(clip, column) for column in COLUMNS if column != "recording_group"):
            raise ValueError(f"{prefix}: required value is blank")
        path = PurePosixPath(clip.relative_path)
        if (
            path.is_absolute()
            or path == PurePosixPath(".")
            or ".." in path.parts
            or PureWindowsPath(clip.relative_path).drive
            or "\\" in clip.relative_path
            or "\x00" in clip.relative_path
        ):
            raise ValueError(f"{prefix}: expected a relative POSIX file path")
        if clip.clip_id in seen_ids or path in seen_paths:
            raise ValueError(f"{prefix}: duplicate clip ID or path")
        if not re.fullmatch(r"[0-9a-f]{64}", clip.sha256, flags=re.IGNORECASE | re.ASCII):
            raise ValueError(f"{prefix}: invalid SHA-256")
        if clip.split not in counts or clip.domain not in {"source", "target"}:
            raise ValueError(f"{prefix}: invalid split or domain")
        if clip.label not in {"normal", "abnormal"}:
            raise ValueError(f"{prefix}: invalid label")
        if clip.split != "evaluation" and clip.label != "normal":
            raise ValueError(f"{prefix}: {clip.split} requires a normal clip")
        if clip.split == "source_fit" and clip.domain != "source":
            raise ValueError(f"{prefix}: source_fit requires the source domain")
        if clip.split == "target_candidate" and clip.domain != "target":
            raise ValueError(f"{prefix}: target_candidate requires the target domain")
        if hash_splits.setdefault(clip.sha256.lower(), clip.split) != clip.split:
            raise ValueError(f"{prefix}: SHA-256 crosses splits")
        if (
            clip.recording_group
            and group_splits.setdefault(clip.recording_group, clip.split) != clip.split
        ):
            raise ValueError(f"{prefix}: recording group crosses splits")
        seen_ids.add(clip.clip_id)
        seen_paths.add(path)
        versions.add(clip.dataset_version)
        counts[clip.split] += 1

    if len(versions) > 1:
        raise ValueError("manifest mixes dataset versions")
    missing = [split for split, count in counts.items() if count == 0]
    if missing:
        raise ValueError(f"empty required splits: {', '.join(missing)}")
    return counts
