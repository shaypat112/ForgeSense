import hashlib
import io
import json
import zipfile
from dataclasses import replace

import numpy as np
import pytest

from forgesense.artifacts import (
    FEATURE_WIDTH,
    ArtifactError,
    Profile,
    ProfileMetadata,
    load_profile,
    save_profile,
)
from forgesense.decision import classify
from forgesense.scoring import KnnBaseline


@pytest.fixture
def profile():
    model = KnnBaseline.fit(np.array([[0.0] * FEATURE_WIDTH, [2.0] * FEATURE_WIDTH]))
    metadata = ProfileMetadata(
        profile_id="fan-fixture",
        machine_type="fan",
        source_manifest_hash=hashlib.sha256(b"synthetic manifest").hexdigest(),
        threshold=1.0,
        margin=0.1,
        calibration_count=0,
        validation_count=2,
        seed=11,
        training_commit=None,
    )
    return Profile(metadata, model)


def _rewrite(path, change):
    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    document = json.loads(members["metadata.json"])
    change(members, document)
    members["metadata.json"] = json.dumps(document).encode()
    with zipfile.ZipFile(path, "w") as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)


def test_profile_round_trip_preserves_scores_and_decisions(tmp_path, profile):
    path = tmp_path / "profile.zip"
    save_profile(path, profile)
    restored = load_profile(path)
    assert restored.metadata == profile.metadata
    query = np.ones((1, FEATURE_WIDTH))
    before = profile.model.score(query)
    after = restored.model.score(query)
    np.testing.assert_array_equal(before, after)
    assert classify(
        before[0], profile.metadata.threshold, profile.metadata.margin, True
    ) == classify(after[0], restored.metadata.threshold, restored.metadata.margin, True)
    assert not restored.model.references.flags.writeable


def test_failed_atomic_replace_keeps_existing_profile(tmp_path, monkeypatch, profile):
    path = tmp_path / "profile.zip"
    save_profile(path, profile)
    replacement = replace(profile, metadata=replace(profile.metadata, threshold=2.0))

    def denied(*args):
        raise PermissionError("fixture replacement failure")

    monkeypatch.setattr("forgesense.artifacts.os.replace", denied)
    with pytest.raises(PermissionError):
        save_profile(path, replacement)
    assert load_profile(path).metadata == profile.metadata
    assert list(tmp_path.iterdir()) == [path]


def test_loader_rejects_checksum_mismatch(tmp_path, profile):
    path = tmp_path / "profile.zip"
    save_profile(path, profile)
    _rewrite(path, lambda members, _: members.update({"center.npy": b"corrupted"}))
    with pytest.raises(ArtifactError, match="checksum"):
        load_profile(path)


@pytest.mark.parametrize("member", ["schema_version", "feature_version", "algorithm"])
def test_loader_rejects_unsupported_versions(tmp_path, profile, member):
    path = tmp_path / "profile.zip"
    save_profile(path, profile)
    _rewrite(path, lambda _, doc: doc.update({member: "unknown"}))
    with pytest.raises(ArtifactError, match="Unsupported"):
        load_profile(path)


@pytest.mark.parametrize(
    ("array", "message"),
    [
        (np.zeros(FEATURE_WIDTH), "scale must be positive"),
        (np.full(FEATURE_WIDTH, np.nan), "scaler vector"),
        (np.ones(FEATURE_WIDTH - 1), "scaler vector"),
        (np.array([None], dtype=object), "float64"),
    ],
)
def test_loader_rejects_invalid_array_even_with_matching_checksum(
    tmp_path, profile, array, message
):
    path = tmp_path / "profile.zip"
    save_profile(path, profile)

    def change(members, document):
        output = io.BytesIO()
        np.save(output, array)
        members["scale.npy"] = output.getvalue()
        document["sha256"]["scale.npy"] = hashlib.sha256(output.getvalue()).hexdigest()

    _rewrite(path, change)
    with pytest.raises(ArtifactError, match=message):
        load_profile(path)


def test_loader_rejects_shape_that_exceeds_array_payload(tmp_path, profile):
    path = tmp_path / "profile.zip"
    save_profile(path, profile)

    def change(members, document):
        output = io.BytesIO()
        np.lib.format.write_array_header_1_0(
            output,
            {"descr": "<f8", "fortran_order": False, "shape": (10**12, FEATURE_WIDTH)},
        )
        members["references.npy"] = output.getvalue()
        document["sha256"]["references.npy"] = hashlib.sha256(
            output.getvalue()
        ).hexdigest()

    _rewrite(path, change)
    with pytest.raises(ArtifactError, match="payload size"):
        load_profile(path)


def test_loader_rejects_truncated_archive(tmp_path, profile):
    path = tmp_path / "profile.zip"
    save_profile(path, profile)
    path.write_bytes(path.read_bytes()[:-16])
    with pytest.raises(ArtifactError):
        load_profile(path)
