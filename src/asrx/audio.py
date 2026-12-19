"""Audio loading: any audio file → 16 kHz mono float32."""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np

SAMPLE_RATE = 16_000


def load_audio(path: str | Path, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    audio, _ = librosa.load(path, sr=target_sr, mono=True, dtype=np.float32, res_type="soxr_hq")
    return audio
