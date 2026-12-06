import io
import wave

import numpy as np
import pytest

from forgesense.audio import MAX_WAV_BYTES, SAMPLE_RATE, AudioClip, AudioError, load_wav
from forgesense.features import N_MELS, logmel_stats
from forgesense.fixed_budget import fit_random_budgets


def tone(rate: int, frequency: int, amplitude: int = 12_000) -> np.ndarray:
    time = np.arange(rate) / rate
    return np.rint(amplitude * np.sin(2 * np.pi * frequency * time)).astype("<i2")


def wav_bytes(samples: np.ndarray, rate: int = SAMPLE_RATE) -> bytes:
    stream = io.BytesIO()
    with wave.open(stream, "wb") as output:
        channels = 1 if samples.ndim == 1 else samples.shape[1]
        output.setnchannels(channels)
        output.setsampwidth(samples.dtype.itemsize)
        output.setframerate(rate)
        output.writeframes(samples.tobytes())
    return stream.getvalue()


def test_stereo_downmix_preserves_pcm_scale(tmp_path):
    left = tone(SAMPLE_RATE, 500)
    stereo = np.column_stack((left, np.zeros_like(left)))
    path = tmp_path / "stereo.wav"
    path.write_bytes(wav_bytes(stereo))
    clip = load_wav(path)
    assert clip.samples.dtype == np.float32
    np.testing.assert_array_equal(clip.samples, left / 65536)


@pytest.mark.parametrize("rate", [8_000, 44_100, 48_000])
def test_resampling_preserves_duration_and_tone(rate):
    clip = load_wav(wav_bytes(tone(rate, 500), rate))
    assert clip.sample_rate == SAMPLE_RATE
    assert clip.samples.shape == (SAMPLE_RATE,)
    assert np.argmax(np.abs(np.fft.rfft(clip.samples))) == 500


def test_resampling_attenuates_content_above_target_nyquist():
    rate = 48_000
    low = tone(rate, 500, 8_000)
    high = tone(rate, 12_000, 8_000)
    clip = load_wav(wav_bytes(low + high, rate))
    spectrum = np.abs(np.fft.rfft(clip.samples))
    assert spectrum[4_000] < spectrum[500] / 100


@pytest.mark.parametrize(
    ("samples", "rate", "message"),
    [
        (np.zeros(0, dtype="<i2"), SAMPLE_RATE, "Duration"),
        (np.zeros(31 * 8_000, dtype="<i2"), 8_000, "Duration"),
        (np.zeros(SAMPLE_RATE, dtype="u1"), SAMPLE_RATE, "16-bit PCM"),
        (np.zeros((SAMPLE_RATE, 3), dtype="<i2"), SAMPLE_RATE, "one or two channels"),
        (np.zeros(SAMPLE_RATE, dtype="<i2"), 96_000, "Sample rate"),
        (np.zeros(SAMPLE_RATE, dtype="<i2"), SAMPLE_RATE, "Silent"),
        (np.full(SAMPLE_RATE, 32767, dtype="<i2"), SAMPLE_RATE, "clipped"),
    ],
)
def test_rejects_unsupported_or_poor_quality_audio(samples, rate, message):
    with pytest.raises(AudioError, match=message):
        load_wav(wav_bytes(samples, rate))


def test_rejects_malformed_oversized_and_truncated_wav():
    with pytest.raises(AudioError, match="Malformed"):
        load_wav(b"JUNK\x04\x00\x00\x00junk")
    with pytest.raises(AudioError, match="byte limit"):
        load_wav(bytes(MAX_WAV_BYTES + 1))
    truncated = bytearray(wav_bytes(tone(SAMPLE_RATE, 500))[:-2])
    truncated[4:8] = (len(truncated) - 8).to_bytes(4, "little")
    with pytest.raises(AudioError, match="Incomplete"):
        load_wav(bytes(truncated))


def test_logmel_stats_are_finite_repeatable_and_frequency_sensitive():
    low = load_wav(wav_bytes(tone(SAMPLE_RATE, 500)))
    high = load_wav(wav_bytes(tone(SAMPLE_RATE, 2_000)))
    low_stats = logmel_stats(low)
    high_stats = logmel_stats(high)
    assert low_stats.shape == (128,)
    assert low_stats.dtype == np.float32
    assert np.isfinite(low_stats).all() and np.isfinite(high_stats).all()
    np.testing.assert_array_equal(logmel_stats(low), low_stats)
    assert np.argmax(low_stats[:N_MELS]) < np.argmax(high_stats[:N_MELS])


def test_logmel_rejects_nonfinite_samples():
    waveform = np.full(SAMPLE_RATE, np.nan, dtype=np.float32)
    with pytest.raises(ValueError, match="finite"):
        logmel_stats(AudioClip(waveform))


def test_fixed_budget_pipeline_accepts_features_from_wav_fixtures():
    features = np.stack(
        [logmel_stats(load_wav(wav_bytes(tone(SAMPLE_RATE, hz)))) for hz in range(400, 1000, 100)]
    )
    result, = fit_random_budgets(features[:2], features[2:4], features[4:5], budgets=[1], seed=11)
    assert len(result.selected_indices) == 1
    assert result.model.references.shape == (3, 128)
    assert np.isfinite(result.threshold)
    assert np.isfinite(result.model.score(features[5:])).all()
