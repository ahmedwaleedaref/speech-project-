"""Audio loading: any file soundfile can read → 16 kHz mono float32."""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

SAMPLE_RATE = 16_000


def to_mono_16k(audio: np.ndarray, sr: int, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Down-mix to mono and resample.

    Args:
        audio: Samples, shape ``(n,)`` or ``(n, channels)`` (soundfile layout).
        sr: Sample rate of ``audio``.
        target_sr: Output sample rate.

    Returns:
        Float32 array of shape ``(m,)`` at ``target_sr``.
    """
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr, res_type="soxr_hq")
    return audio.astype(np.float32, copy=False)


def load_audio(path: str | Path, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Read an audio file and return 16 kHz mono float32 samples in [-1, 1]."""
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    return to_mono_16k(audio, sr, target_sr)
