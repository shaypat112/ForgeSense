import importlib
import wave
from pathlib import Path


def test_package_imports_and_wav_fixture_round_trips(tmp_path: Path) -> None:
    assert importlib.import_module("forgesense").__name__ == "forgesense"

    fixture = tmp_path / "fixture.wav"
    samples = b"\x00\x00\x01\x00\xff\xff\x00\x00"
    with wave.open(str(fixture), "wb") as audio:
        audio.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        audio.writeframes(samples)

    with wave.open(str(fixture), "rb") as audio:
        assert audio.getframerate() == 16_000
        assert audio.getnframes() == 4
        assert audio.readframes(4) == samples
