import json
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.datastructures import UploadFile
from test_audio_features import tone, wav_bytes

from forgesense.api import create_app
from forgesense.artifacts import Profile, ProfileMetadata, save_profile
from forgesense.audio import SAMPLE_RATE, load_wav
from forgesense.cli import main
from forgesense.features import logmel_stats
from forgesense.scoring import KnnBaseline


@pytest.fixture
def local_profile(tmp_path):
    reference = logmel_stats(load_wav(wav_bytes(tone(SAMPLE_RATE, 500))))
    path = tmp_path / "fan.zip"
    save_profile(
        path,
        Profile(
            ProfileMetadata("fan", "fan", "a" * 64, 1.0, 0.0, 0, 1, 11, None),
            KnnBaseline.fit(reference[None, :]),
        ),
    )
    return path


@pytest.fixture
def client(local_profile):
    with TestClient(
        create_app([local_profile]), base_url="http://localhost"
    ) as session:
        yield session


def post(client, content, identifier="fan"):
    return client.post(
        "/v1/inspect",
        data={"profile_id": identifier},
        files={"wav": ("client-name.wav", content, "audio/wav")},
    )


def test_health_profiles_and_cli_api_parity(
    client, local_profile, tmp_path, monkeypatch, capsys
):
    assert client.get("/health").json() == {"status": "ok", "version": "1"}
    assert client.get("/v1/profiles").json() == [
        {
            "profile_id": "fan",
            "machine_type": "fan",
            "model_version": "1",
            "enrollment_count": 0,
            "ready": True,
        }
    ]
    wav = tmp_path / "clip.wav"
    wav.write_bytes(wav_bytes(tone(SAMPLE_RATE, 2_000)))
    monkeypatch.setattr(
        sys,
        "argv",
        ["forgesense", "inspect", "--profile", str(local_profile), "--wav", str(wav)],
    )
    assert main() == 0
    cli = json.loads(capsys.readouterr().out)
    response = post(client, wav.read_bytes())
    assert response.status_code == 200
    assert {key: response.json()[key] for key in cli} == cli
    assert cli["decision"] == "review"


def test_quality_failure_abstains_and_corrupt_audio_is_unprocessable(client):
    quiet = wav_bytes(np.zeros(SAMPLE_RATE, dtype="<i2"))
    response = post(client, quiet)
    assert response.status_code == 200
    assert response.json()["reason_codes"] == ["poor_audio_quality"]
    assert response.json()["score"] is None
    assert post(client, b"not a WAV").status_code == 422


def test_profile_lookup_and_unavailable_service(client):
    wav = wav_bytes(tone(SAMPLE_RATE, 500))
    assert post(client, wav, "../fan").status_code == 400
    assert post(client, wav, "missing").status_code == 404
    with TestClient(create_app(), base_url="http://localhost") as empty:
        assert post(empty, wav).status_code == 503
    assert client.get("/health", headers={"host": "example.test"}).status_code == 400


def test_upload_limit_checks_declared_and_streamed_size(client, monkeypatch):
    monkeypatch.setattr("forgesense.api.MAX_WAV_BYTES", 64)
    monkeypatch.setattr("forgesense.api.MAX_REQUEST_BYTES", 1024)
    assert post(client, bytes(65)).status_code == 413
    assert post(client, bytes(1024)).status_code == 413

    def chunks():
        yield b"x" * 700
        yield b"x" * 400

    response = client.post(
        "/v1/inspect",
        content=chunks(),
        headers={"content-type": "multipart/form-data; boundary=fixture"},
    )
    assert response.status_code == 413


def test_upload_file_is_closed_after_profile_lookup_failure(client, monkeypatch):
    closed = []
    original_close = UploadFile.close

    async def record_close(upload):
        await original_close(upload)
        closed.append(upload.file.closed)

    monkeypatch.setattr(UploadFile, "close", record_close)
    assert post(client, wav_bytes(tone(SAMPLE_RATE, 500)), "missing").status_code == 404
    assert closed == [True]


def test_serve_command_binds_loopback(local_profile, monkeypatch):
    observed = {}

    def run(app, **kwargs):
        observed.update(kwargs)

    monkeypatch.setattr("uvicorn.run", run)
    monkeypatch.setattr(
        sys, "argv", ["forgesense", "serve", "--profile", str(local_profile)]
    )
    assert main() == 0
    assert observed == {"host": "127.0.0.1", "port": 8000, "proxy_headers": False}
