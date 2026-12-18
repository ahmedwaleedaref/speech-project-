"""Model-input preprocessing: log-Mel features, SpecAugment settings, length filtering, training text.

Log-Mel features come from ``WhisperFeatureExtractor`` (80 bins for whisper-small, 128 for
large-v3; 25 ms window, 10 ms hop, padded or truncated to 30 s, then log-compressed and scaled
to roughly [-1, 1]; the scaling is Whisper's own normalization, so no extra mean/variance step).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from asrx.audio import SAMPLE_RATE

log = logging.getLogger(__name__)

WHISPER_MAX_AUDIO_S = 30.0
WHISPER_MAX_LABEL_TOKENS = 448


def log_mel(feature_extractor, audio: np.ndarray) -> np.ndarray:
    """Log-Mel features ``(n_mels, 3000)`` for one 16 kHz mono array."""
    return feature_extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="np").input_features[0]


def spec_augment_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """SpecAugment fields to set on ``WhisperConfig`` before fine-tuning.

    Whisper applies time masking (and optional feature masking) inside the encoder during training
    only, when ``apply_spec_augment`` is true.
    """
    return {
        "apply_spec_augment": bool(cfg.get("apply_spec_augment", False)),
        "mask_time_prob": float(cfg.get("mask_time_prob", 0.05)),
        "mask_time_length": int(cfg.get("mask_time_length", 10)),
        "mask_feature_prob": float(cfg.get("mask_feature_prob", 0.0)),
        "mask_feature_length": int(cfg.get("mask_feature_length", 10)),
    }


# ----------------------------------------------------------------------------- training text

_SINGLE_LETTER_ACRONYM = re.compile(r"^[A-Z]\.$")
_PRONOUN_I = re.compile(r"^i('m|'ll|'ve|'d)?$")


def ami_to_training_text(text: str) -> str:
    """Convert AMI segment text (uppercase, no punctuation) to the fine-tuning target format.

    Lowercase, except spelled-out letters (``S. P.``) and the pronoun I (and its contractions);
    first letter capitalized; fillers and disfluencies kept verbatim. No punctuation is invented.

    >>> ami_to_training_text("UM I THINK WE NEED THE S. P. STUFF I'M SURE")
    "Um I think we need the S. P. stuff I'm sure"
    """
    words = []
    for word in text.split():
        if _SINGLE_LETTER_ACRONYM.match(word):
            words.append(word)
            continue
        lower = word.lower()
        words.append("I" + lower[1:] if _PRONOUN_I.match(lower) else lower)
    out = " ".join(words)
    return out[:1].upper() + out[1:]


# ----------------------------------------------------------------------------- filtering

@dataclass
class FilterReport:
    """Counts of segments kept and dropped by :func:`filter_segments`."""

    total: int
    kept: int
    too_long_audio: int
    too_many_tokens: int
    empty_text: int

    def as_dict(self) -> dict[str, int]:
        return dict(vars(self))


def label_lengths(tokenizer, texts: Sequence[str]) -> list[int]:
    """Decoder label lengths, including the special prefix and EOS tokens Whisper adds."""
    return [len(ids) for ids in tokenizer(list(texts)).input_ids]


def filter_segments(
    durations: Sequence[float],
    texts: Sequence[str],
    tokenizer,
    max_audio_s: float = WHISPER_MAX_AUDIO_S,
    max_label_tokens: int = WHISPER_MAX_LABEL_TOKENS,
) -> tuple[list[int], FilterReport]:
    """Indices of segments that fit Whisper's limits, plus a report of what was dropped.

    A segment is dropped if its audio exceeds ``max_audio_s``, its label exceeds
    ``max_label_tokens`` tokens, or its text is empty. Each reason is counted once, in that order.
    """
    lengths = label_lengths(tokenizer, texts)
    keep: list[int] = []
    long_audio = long_label = empty = 0
    for i, (dur, text, n_tok) in enumerate(zip(durations, texts, lengths)):
        if dur > max_audio_s:
            long_audio += 1
        elif n_tok > max_label_tokens:
            long_label += 1
        elif not text.strip():
            empty += 1
        else:
            keep.append(i)
    report = FilterReport(len(durations), len(keep), long_audio, long_label, empty)
    log.info("segment filter: %s", report.as_dict())
    return keep, report
