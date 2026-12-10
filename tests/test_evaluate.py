import csv
import hashlib
import json
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_audio_features import tone, wav_bytes

from forgesense.api import create_app
from forgesense.artifacts import Profile, ProfileMetadata, save_profile
from forgesense.audio import SAMPLE_RATE, load_wav
from forgesense.cli import main
from forgesense.decision import classify
from forgesense.evaluate import Prediction, _ranking_metrics, evaluate_run
from forgesense.features import logmel_stats
from forgesense.manifest import COLUMNS, Clip
from forgesense.scoring import KnnBaseline


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def frozen_run(tmp_path):
    config, manifest, profile = (
        tmp_path / "frozen.json",
        tmp_path / "manifest.csv",
        tmp_path / "profile.zip",
    )
    audio_root = tmp_path / "audio"
    audio_root.mkdir()
    train_wav = wav_bytes(tone(SAMPLE_RATE, 500))
    normal_samples = tone(SAMPLE_RATE, 500)
    normal_samples[0] = 1
    normal_wav = wav_bytes(normal_samples)
    abnormal_wav = wav_bytes(tone(SAMPLE_RATE, 2_000))
    quiet_wav = wav_bytes(np.zeros(SAMPLE_RATE, dtype="<i2"))
    inputs = [
        ("fit", "source_fit", "source", "normal", None),
        ("pool", "target_candidate", "target", "normal", None),
        ("validation", "normal_validation", "target", "normal", None),
        ("normal", "evaluation", "source", "normal", normal_wav),
        ("abnormal", "evaluation", "source", "abnormal", abnormal_wav),
        ("quiet", "evaluation", "target", "abnormal", quiet_wav),
    ]
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        for clip_id, split, domain, label, data in inputs:
            path = audio_root / f"{clip_id}.wav"
            if data is not None:
                path.write_bytes(data)
            writer.writerow(
                (
                    clip_id,
                    path.name,
                    "fixture-v1",
                    "fan",
                    "00",
                    domain,
                    label,
                    clip_id,
                    split,
                    digest(data if data is not None else clip_id.encode()),
                )
            )
    vector = logmel_stats(load_wav(train_wav))
    save_profile(
        profile,
        Profile(
            ProfileMetadata(
                "fixture", "fan", digest(b"normal manifest"), 1.0, 0.0, 0, 1, 11, None
            ),
            KnnBaseline.fit(vector[None, :]),
        ),
    )
    config.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset_kind": "fixture",
                "profile_sha256": digest(profile.read_bytes()),
                "manifest_sha256": digest(manifest.read_bytes()),
            }
        ),
        encoding="utf-8",
    )
    return config, manifest, profile, audio_root, tmp_path / "runs" / "demo"


def test_cli_exports_frozen_run_and_never_reads_normal_split_wavs(
    frozen_run, monkeypatch, capsys
):
    config, manifest, profile, root, out = frozen_run
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "forgesense",
            "evaluate",
            "--config",
            str(config),
            "--manifest",
            str(manifest),
            "--profile",
            str(profile),
            "--root",
            str(root),
            "--out",
            str(out),
        ],
    )
    assert main() == 0
    metrics = json.loads(capsys.readouterr().out)
    assert metrics["dataset_kind"] == "fixture"
    assert metrics["overall"]["coverage"] == pytest.approx(2 / 3)
    assert metrics["overall"]["conservative_missed_anomaly_rate"] == 0.5
    assert metrics["overall"]["scored"] == 2
    assert metrics["by_domain"]["source"]["auroc"] == 1
    assert metrics["by_domain"]["target"]["auroc"] is None
    assert (out / "config.json").read_bytes() == config.read_bytes()
    assert json.loads((out / "metrics.json").read_text()) == metrics
    with (out / "predictions.csv").open(newline="") as stream:
        normal, abnormal, quiet = csv.DictReader(stream)
    assert normal["decision"] == "no_anomaly_detected"
    assert abnormal["decision"] == "review"
    assert quiet["decision"] == "uncertain" and quiet["score"] == ""
    with pytest.raises(FileExistsError):
        evaluate_run(*frozen_run)


@pytest.mark.parametrize(
    ("file_index", "message"),
    [(1, "Frozen manifest checksum"), (2, "Frozen profile checksum")],
)
def test_frozen_input_tampering_does_not_publish(frozen_run, file_index, message):
    path = frozen_run[file_index]
    path.write_bytes(path.read_bytes() + b"edited")
    with pytest.raises(ValueError, match=message):
        evaluate_run(*frozen_run)
    assert not frozen_run[-1].exists()


def test_audio_hash_mismatch_does_not_publish(frozen_run):
    audio = frozen_run[3] / "normal.wav"
    audio.write_bytes(wav_bytes(tone(SAMPLE_RATE, 600)))
    with pytest.raises(ValueError, match="WAV checksum"):
        evaluate_run(*frozen_run)
    assert not frozen_run[-1].exists()


def test_evaluation_symlink_cannot_escape_data_root(frozen_run):
    audio = frozen_run[3] / "normal.wav"
    escaped = audio.parent.parent / audio.name
    audio.rename(escaped)
    audio.symlink_to(escaped)
    with pytest.raises(ValueError, match="under the data root"):
        evaluate_run(*frozen_run)
    assert not frozen_run[-1].exists()


def test_fixture_evaluation_and_local_inspection_agree(frozen_run):
    _, _, profile, audio_root, out = frozen_run
    metrics = evaluate_run(*frozen_run)
    with (out / "predictions.csv").open(newline="") as stream:
        predictions = list(csv.DictReader(stream))

    app = create_app([profile], [f"demo={out / 'metrics.json'}"])
    with TestClient(app, base_url="http://localhost") as client:
        profiles = client.get("/v1/profiles")
        assert profiles.status_code == 200
        assert [item["profile_id"] for item in profiles.json()] == ["fixture"]
        assert [item["clip_id"] for item in predictions] == ["normal", "abnormal", "quiet"]
        for prediction in predictions:
            clip = audio_root / f"{prediction['clip_id']}.wav"
            response = client.post(
                "/v1/inspect",
                data={"profile_id": "fixture"},
                files={"wav": (clip.name, clip.read_bytes(), "audio/wav")},
            )
            assert response.status_code == 200
            result = response.json()
            assert result["decision"] == prediction["decision"]
            score = prediction["score"]
            assert result["score"] == (pytest.approx(float(score)) if score else None)

        summary = client.get("/v1/runs/demo/summary")
        assert summary.status_code == 200
        assert summary.json() == {"run_id": "demo", **metrics}


def test_approved_run_summary_exposes_only_public_metrics(frozen_run):
    metrics = evaluate_run(*frozen_run)
    path = frozen_run[-1] / "metrics.json"
    with_private_fields = json.loads(path.read_text())
    with_private_fields["private_path"] = "/local/private/path"
    with_private_fields["overall"]["clip_ids"] = ["fixture-input"]
    path.write_text(json.dumps(with_private_fields))
    with TestClient(
        create_app(run_summaries=[f"demo={path}"]), base_url="http://localhost"
    ) as client:
        response = client.get("/v1/runs/demo/summary")
        assert response.status_code == 200
        assert response.json() == {"run_id": "demo", **metrics}
        assert client.get("/v1/runs/unknown/summary").status_code == 404
        assert client.get("/v1/runs/demo.json/summary").status_code == 400


def test_run_summary_rejects_bad_metrics_at_startup(frozen_run):
    metrics = evaluate_run(*frozen_run)
    metrics["overall"]["coverage"] = 2
    path = frozen_run[-1] / "metrics.json"
    path.write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match="coverage"):
        create_app(run_summaries=[f"demo={path}"])


def test_ranking_metrics_group_ties_and_keep_scored_abstentions():
    rows = []
    for label, score in [("normal", 1.0), ("abnormal", 1.0)]:
        clip = Clip(
            label,
            "test.wav",
            "fixture",
            "fan",
            "00",
            "target",
            label,
            "",
            "evaluation",
            "a" * 64,
        )
        rows.append(Prediction(clip, classify(score, 1.0, 0.1, quality=True), 0))
    summary = _ranking_metrics(rows)
    assert summary["scored"] == 2
    assert summary["auroc"] == 0.5
    assert summary["average_precision"] == 0.5
    assert summary["standardized_partial_auroc_fpr_0_10"] == 0.5
