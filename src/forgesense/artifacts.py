"""Versioned, atomically published kNN profiles for local evaluation."""

import hashlib
import io
import json
import os
import re
import tempfile
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from sys import float_info

import numpy as np
from numpy.typing import NDArray

from forgesense.features import N_MELS
from forgesense.scoring import KnnBaseline, SourceScaler

SCHEMA_VERSION = 1
FEATURE_WIDTH = 2 * N_MELS
FEATURE_VERSION = "logmel-v1"
MAX_PROFILE_BYTES = 64 * 1024 * 1024
MAX_METADATA_BYTES = 16 * 1024
ARRAY_NAMES = ("center.npy", "scale.npy", "references.npy")


class ArtifactError(ValueError):
    """An artifact violates the supported profile format."""


@dataclass(frozen=True)
class ProfileMetadata:
    profile_id: str
    machine_type: str
    source_manifest_hash: str
    threshold: float
    margin: float
    calibration_count: int
    validation_count: int
    seed: int
    training_commit: str | None

    def __post_init__(self) -> None:
        for value in (self.profile_id, self.machine_type):
            if not isinstance(value, str) or not re.fullmatch(
                r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", value
            ):
                raise ArtifactError("Invalid profile ID or machine type")
        if not isinstance(self.source_manifest_hash, str) or not re.fullmatch(
            r"[0-9a-f]{64}", self.source_manifest_hash
        ):
            raise ArtifactError("Expected a lowercase SHA-256 source manifest hash")
        if self.training_commit is not None and (
            not isinstance(self.training_commit, str)
            or not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", self.training_commit)
        ):
            raise ArtifactError("Invalid training commit")
        for value in (self.threshold, self.margin):
            if type(value) not in (int, float) or not 0 <= value <= float_info.max:
                raise ArtifactError(
                    "Threshold and margin must be finite and nonnegative"
                )
        for value in (self.calibration_count, self.seed):
            if type(value) is not int or value < 0:
                raise ArtifactError(
                    "Calibration count and seed must be nonnegative integers"
                )
        if type(self.validation_count) is not int or self.validation_count < 1:
            raise ArtifactError("Validation count must be a positive integer")


@dataclass(frozen=True)
class Profile:
    metadata: ProfileMetadata
    model: KnnBaseline


def _validate_model(profile: Profile) -> None:
    model = profile.model
    for vector in (model.scaler.center, model.scaler.scale):
        if vector.shape != (FEATURE_WIDTH,) or not np.isfinite(vector).all():
            raise ArtifactError("Invalid scaler vector")
    if np.any(model.scaler.scale <= 0):
        raise ArtifactError("Scaler scale must be positive")
    references = model.references
    if references.ndim != 2 or references.shape[1] != FEATURE_WIDTH:
        raise ArtifactError("Invalid reference matrix width")
    if not np.isfinite(references).all():
        raise ArtifactError("References must be finite")
    if type(model.k) is not int or not 1 <= model.k <= len(references):
        raise ArtifactError("Invalid neighbor count")
    if profile.metadata.calibration_count >= len(references):
        raise ArtifactError("References must include source-normal rows")


def _array_file(array: NDArray[np.float64]) -> bytes:
    output = io.BytesIO()
    np.lib.format.write_array(
        output,
        np.asarray(array, dtype="<f8", order="C"),
        version=(1, 0),
        allow_pickle=False,
    )
    return output.getvalue()


def _read_array(payload: bytes) -> NDArray[np.float64]:
    """Validate the header and actual payload size before creating a view."""
    stream = io.BytesIO(payload)
    if np.lib.format.read_magic(stream) != (1, 0):
        raise ArtifactError("Unsupported array format version")
    shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(stream)
    offset = stream.tell()
    if dtype != np.dtype("<f8") or fortran_order or len(shape) not in (1, 2):
        raise ArtifactError("Expected C-order little-endian float64 arrays")
    if any(size <= 0 for size in shape):
        raise ArtifactError("Array dimensions must be positive")
    count = shape[0] * (shape[1] if len(shape) == 2 else 1)
    if count * dtype.itemsize != len(payload) - offset:
        raise ArtifactError("Array payload size does not match its shape")
    return np.frombuffer(payload, dtype=dtype, count=count, offset=offset).reshape(
        shape
    )


def save_profile(path: Path, profile: Profile) -> None:
    """Publish a complete file in one rename, replacing a previous version."""
    _validate_model(profile)
    model = profile.model
    if model.references.size * 8 >= MAX_PROFILE_BYTES:
        raise ArtifactError("Profile exceeds the size limit")
    arrays = {
        name: _array_file(array)
        for name, array in zip(
            ARRAY_NAMES,
            (model.scaler.center, model.scaler.scale, model.references),
            strict=True,
        )
    }
    document = {
        "schema_version": SCHEMA_VERSION,
        "algorithm": "knn",
        "feature_version": FEATURE_VERSION,
        "k": model.k,
        "metadata": asdict(profile.metadata),
        "sha256": {
            name: hashlib.sha256(data).hexdigest() for name, data in arrays.items()
        },
    }
    metadata = json.dumps(document, sort_keys=True, allow_nan=False).encode("utf-8")
    if len(metadata) > MAX_METADATA_BYTES:
        raise ArtifactError("Profile metadata exceeds the size limit")
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            with zipfile.ZipFile(stream, "w") as archive:
                archive.writestr("metadata.json", metadata)
                for name, data in arrays.items():
                    archive.writestr(name, data)
            if stream.tell() > MAX_PROFILE_BYTES:
                raise ArtifactError("Profile exceeds the size limit")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_profile(path: Path | bytes) -> Profile:
    """Load a bounded local profile and verify its schema and arrays."""
    try:
        if isinstance(path, bytes):
            if len(path) > MAX_PROFILE_BYTES:
                raise ArtifactError("Profile exceeds the size limit")
            with zipfile.ZipFile(io.BytesIO(path)) as archive:
                return _load_archive(archive)
        with Path(path).open("rb") as stream:
            if os.fstat(stream.fileno()).st_size > MAX_PROFILE_BYTES:
                raise ArtifactError("Profile exceeds the size limit")
            with zipfile.ZipFile(stream) as archive:
                return _load_archive(archive)
    except ArtifactError:
        raise
    except (
        OSError,
        RuntimeError,
        EOFError,
        ValueError,
        TypeError,
        KeyError,
        zipfile.BadZipFile,
    ) as exc:
        raise ArtifactError("Could not read profile") from exc


def _load_archive(archive: zipfile.ZipFile) -> Profile:
    members = archive.infolist()
    if sorted(info.filename for info in members) != sorted(
        ("metadata.json", *ARRAY_NAMES)
    ):
        raise ArtifactError("Unexpected profile archive members")
    if any(info.compress_type != zipfile.ZIP_STORED for info in members):
        raise ArtifactError("Profile members must be uncompressed")
    if sum(info.file_size for info in members) > MAX_PROFILE_BYTES:
        raise ArtifactError("Profile contents exceed the size limit")
    if archive.getinfo("metadata.json").file_size > MAX_METADATA_BYTES:
        raise ArtifactError("Profile metadata exceeds the size limit")
    document = json.loads(archive.read("metadata.json"))
    if not isinstance(document, dict) or (
        type(document.get("schema_version")) is not int
        or document["schema_version"] != SCHEMA_VERSION
        or document.get("algorithm") != "knn"
        or document.get("feature_version") != FEATURE_VERSION
    ):
        raise ArtifactError("Unsupported profile schema, algorithm or feature version")

    metadata = ProfileMetadata(**document["metadata"])
    checksums = document["sha256"]
    if not isinstance(checksums, dict) or set(checksums) != set(ARRAY_NAMES):
        raise ArtifactError("Expected one checksum per array")
    arrays = []
    for name in ARRAY_NAMES:
        data = archive.read(name)
        if hashlib.sha256(data).hexdigest() != checksums[name]:
            raise ArtifactError("Profile array checksum mismatch")
        arrays.append(_read_array(data))
    center, scale, references = arrays
    profile = Profile(
        metadata, KnnBaseline(SourceScaler(center, scale), references, document["k"])
    )
    _validate_model(profile)
    return profile
