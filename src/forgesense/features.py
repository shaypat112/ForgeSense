"""Fixed log-Mel feature representation for preprocessed ForgeSense audio."""

import numpy as np
from numpy.typing import NDArray

from forgesense.audio import MAX_SECONDS, SAMPLE_RATE, AudioClip

N_MELS = 64
WINDOW_SAMPLES = 400
HOP_SAMPLES = 160
FFT_SIZE = 512
POWER_FLOOR = 1e-10


def _mel_filters() -> NDArray[np.float64]:
    nyquist = SAMPLE_RATE / 2
    max_mel = 2595 * np.log10(1 + nyquist / 700)
    mel_edges = np.linspace(0, max_mel, N_MELS + 2)
    hz_edges = 700 * (10 ** (mel_edges / 2595) - 1)
    frequencies = np.fft.rfftfreq(FFT_SIZE, d=1 / SAMPLE_RATE)
    left, center, right = hz_edges[:-2], hz_edges[1:-1], hz_edges[2:]
    rising = (frequencies[:, None] - left) / (center - left)
    falling = (right - frequencies[:, None]) / (right - center)
    return np.maximum(0, np.minimum(rising, falling))


def logmel_stats(clip: AudioClip) -> NDArray[np.float32]:
    """Return 64 band means followed by 64 population standard deviations."""
    samples = clip.samples
    if clip.sample_rate != SAMPLE_RATE:
        raise ValueError("Expected audio at 16 kHz")
    if samples.ndim != 1 or not WINDOW_SAMPLES <= samples.size <= MAX_SECONDS * SAMPLE_RATE:
        raise ValueError("Expected a bounded mono waveform with at least one complete frame")
    if samples.dtype != np.float32 or not np.isfinite(samples).all():
        raise ValueError("Expected finite float32 samples")

    frames = np.lib.stride_tricks.sliding_window_view(samples, WINDOW_SAMPLES)
    frames = frames[::HOP_SAMPLES]
    windowed = frames * np.hanning(WINDOW_SAMPLES)
    power = np.abs(np.fft.rfft(windowed, n=FFT_SIZE)) ** 2 / FFT_SIZE
    mel_power = power @ _mel_filters()
    log_power = np.log(np.maximum(mel_power, POWER_FLOOR))
    return np.concatenate((log_power.mean(axis=0), log_power.std(axis=0))).astype(np.float32)
