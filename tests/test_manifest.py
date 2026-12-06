import csv
import json
from dataclasses import astuple, replace
from pathlib import Path

import pytest

from forgesense.cli import main
from forgesense.manifest import COLUMNS, SPLITS, Clip, read_manifest, validate_splits


@pytest.fixture
def clips() -> tuple[Clip, ...]:
    return tuple(
        Clip(
            clip_id=str(index),
            relative_path=f"fan/{index}.wav",
            dataset_version="fixture",
            machine_type="fan",
            section_id="00",
            domain="source" if split == "source_fit" else "target",
            label="abnormal" if split == "evaluation" else "normal",
            recording_group=f"session-{index}",
            split=split,
            sha256=f"{index:064x}",
        )
        for index, split in enumerate(SPLITS)
    )


def test_validate_command(tmp_path: Path, clips: tuple[Clip, ...], monkeypatch, capsys) -> None:
    path = tmp_path / "manifest.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        writer.writerows(map(astuple, clips))
    assert read_manifest(path) == clips

    monkeypatch.setattr("sys.argv", ["forgesense", "validate", "--manifest", str(path)])
    assert main() == 0
    assert json.loads(capsys.readouterr().out) == {
        "split_counts": dict.fromkeys(SPLITS, 1),
        "missing_recording_groups": 0,
    }


@pytest.mark.parametrize(
    ("field", "message"),
    [("sha256", "SHA-256 crosses splits"), ("recording_group", "recording group crosses splits")],
)
def test_rejects_leakage(clips: tuple[Clip, ...], field: str, message: str) -> None:
    evaluation = replace(clips[-1], **{field: getattr(clips[0], field)})
    with pytest.raises(ValueError, match=message):
        validate_splits((*clips[:-1], evaluation))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"label": "abnormal"}, "requires a normal clip"),
        ({"domain": "source"}, "requires the target domain"),
        ({"relative_path": "../fan.wav"}, "relative POSIX file path"),
        ({"dataset_version": "another"}, "mixes dataset versions"),
    ],
)
def test_rejects_invalid_candidate(
    clips: tuple[Clip, ...], changes: dict[str, str], message: str
) -> None:
    candidate = replace(clips[1], **changes)
    with pytest.raises(ValueError, match=message):
        validate_splits((clips[0], candidate, *clips[2:]))


def test_rejects_missing_evaluation(clips: tuple[Clip, ...]) -> None:
    with pytest.raises(ValueError, match="empty required splits: evaluation"):
        validate_splits(clips[:-1])
