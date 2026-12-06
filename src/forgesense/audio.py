"""Bounded WAV decoding for the offline feature pipeline."""

import io
import wave
from dataclasses import dataclass
from math import gcd
from pathlib import Path
from struct import error as StructError

import numpy as np
from numpy.typing import NDArray
from scipy.signal import resample_poly

SAMPLE_RATE = 16_000
MAX_WAV_BYTES = 10_000_000
MIN_SECONDS = 1
MAX_SECONDS = 30
MIN_RMS = 1e-4
MAX_CLIPPED_FRACTION = 0.01


class AudioError(ValueError):
    """A WAV could not be decoded or did not meet input quality limits."""


class AudioQualityError(AudioError):
    """A decoded WAV failed the signal quality checks."""


@dataclass(frozen=True)
class AudioClip:
    samples: NDArray[np.float32]
    sample_rate: int = SAMPLE_RATE


def load_wav(source: str | Path | bytes) -> AudioClip:
    """Read a 16-bit PCM WAV and return mono audio at 16 kHz."""
    if isinstance(source, bytes):
        content = source
    else:
        try:
            with Path(source).open("rb") as stream:
                content = stream.read(MAX_WAV_BYTES + 1)
        except OSError as exc:
            raise AudioError("Could not read WAV") from exc

    if len(content) > MAX_WAV_BYTES:
        raise AudioError("WAV exceeds the byte limit")
    if len(content) < 12 or int.from_bytes(content[4:8], "little") + 8 != len(content):
        raise AudioError("Invalid WAV size")

    try:
        with wave.open(io.BytesIO(content), "rb") as wav:
            channels = wav.getnchannels()
            rate = wav.getframerate()
            frames = wav.getnframes()
            if wav.getsampwidth() != 2 or channels not in (1, 2):
                raise AudioError("Expected 16-bit PCM with one or two channels")
            if not 8_000 <= rate <= 48_000:
                raise AudioError("Sample rate must be between 8 and 48 kHz")
            if not MIN_SECONDS * rate <= frames <= MAX_SECONDS * rate:
                raise AudioError("Duration must be between 1 and 30 seconds")
            raw = wav.readframes(frames + 1)
    except (wave.Error, EOFError, StructError) as exc:
        raise AudioError("Malformed or unsupported WAV") from exc

    if len(raw) != frames * channels * 2:
        raise AudioError("Incomplete or misaligned PCM data")
    pcm = np.frombuffer(raw, dtype="<i2").reshape(-1, channels)
    at_limit = (pcm == -32768) | (pcm == 32767)
    if np.any(at_limit.mean(axis=0) >= MAX_CLIPPED_FRACTION):
        raise AudioQualityError("Severely clipped audio")

    mono = pcm.mean(axis=1, dtype=np.float32) / np.float32(32768)
    if rate != SAMPLE_RATE:
        divisor = gcd(rate, SAMPLE_RATE)
        mono = resample_poly(mono, SAMPLE_RATE // divisor, rate // divisor)
    if np.sqrt(np.mean(mono ** 2)) < MIN_RMS:
        raise AudioQualityError("Silent or near-silent audio after preprocessing")
    return AudioClip(mono)
