"""Batched Whisper decoding with Hugging Face transformers.

Each input is one ≤30 s audio array (an AMI segment, or a Cut & Merge chunk in Phase 2). Decoding
is forced to the configured language and task, without timestamp tokens and without
previous-text conditioning: every chunk is decoded independently, as in WhisperX.

Confidence is the mean log-probability of the generated tokens (EOS included, padding excluded).
For beam search it is the beam's length-normalized score (``length_penalty=1``), i.e. the same
quantity. ``exp(confidence)`` is the geometric-mean token probability, in [0, 1].
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from transformers import GenerationConfig, WhisperForConditionalGeneration, WhisperProcessor

from asrx.audio import SAMPLE_RATE


@dataclass
class Transcription:
    """Decoder output for one audio chunk."""

    text: str
    avg_logprob: float
    n_tokens: int

    @property
    def confidence(self) -> float:
        """Geometric-mean token probability, in [0, 1]."""
        return math.exp(self.avg_logprob)


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


class WhisperTranscriber:
    """Loads a Whisper checkpoint once and decodes batches of audio arrays."""

    def __init__(
        self,
        model_id: str,
        language: str = "en",
        task: str = "transcribe",
        device: str | None = None,
        fp16: bool | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device or default_device()
        use_fp16 = (self.device.startswith("cuda")) if fp16 is None else fp16
        self.dtype = torch.float16 if use_fp16 else torch.float32
        self.processor = WhisperProcessor.from_pretrained(model_id)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_id, dtype=self.dtype)
        self.model.to(self.device).eval()
        self.language, self.task = language, task

    def generation_config(self, num_beams: int = 1, max_new_tokens: int = 225) -> GenerationConfig:
        """Explicit generation settings: forced language/task, no timestamps, no prev-text conditioning."""
        gc = copy.deepcopy(self.model.generation_config)
        gc.language = self.language
        gc.task = self.task
        gc.return_timestamps = False
        gc.condition_on_prev_tokens = False
        gc.num_beams = num_beams
        gc.do_sample = False
        gc.length_penalty = 1.0
        # transformers 5 strips Whisper's 4-token prompt from the output and counts max_length over
        # generated tokens only; setting max_new_tokens as well triggers a warning on every call.
        gc.max_new_tokens = None
        gc.max_length = max_new_tokens
        gc.output_scores = True
        gc.return_dict_in_generate = True
        return gc

    def features(self, audios: Sequence[np.ndarray]) -> torch.Tensor:
        """Log-Mel features for a batch, padded/truncated to 30 s by the feature extractor."""
        feats = self.processor.feature_extractor(
            list(audios), sampling_rate=SAMPLE_RATE, return_tensors="pt"
        ).input_features
        return feats.to(self.device, dtype=self.dtype)

    @torch.inference_mode()
    def transcribe_batch(
        self, audios: Sequence[np.ndarray], num_beams: int = 1, max_new_tokens: int = 225
    ) -> list[Transcription]:
        """Decode a batch of ≤30 s, 16 kHz mono arrays."""
        if not audios:
            return []
        gc = self.generation_config(num_beams, max_new_tokens)
        out = self.model.generate(self.features(audios), generation_config=gc)
        texts = self.processor.batch_decode(out.sequences, skip_special_tokens=True)
        logprobs, counts = self._token_logprobs(out, num_beams)
        return [
            Transcription(text=t.strip(), avg_logprob=lp, n_tokens=n)
            for t, lp, n in zip(texts, logprobs, counts)
        ]

    def _token_logprobs(self, out, num_beams: int) -> tuple[list[float], list[int]]:
        """Mean log-prob of generated tokens per sequence, plus the number of tokens."""
        n_gen = len(out.scores)
        gen_tokens = out.sequences[:, -n_gen:] if n_gen else out.sequences[:, :0]
        pad_id = self.model.generation_config.pad_token_id
        eos_id = self.model.generation_config.eos_token_id
        # A token is real up to and including the first EOS.
        is_eos = gen_tokens == eos_id
        after_eos = torch.cumsum(is_eos.int(), dim=1) - is_eos.int() > 0
        mask = ~after_eos
        if pad_id is not None and pad_id != eos_id:
            mask &= gen_tokens != pad_id
        counts = mask.sum(dim=1).tolist()
        if num_beams > 1 and getattr(out, "sequences_scores", None) is not None:
            return out.sequences_scores.float().tolist(), counts
        scores = self.model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
        scores = scores.float().masked_fill(~mask, 0.0)
        sums = scores.sum(dim=1).tolist()
        return [s / max(c, 1) for s, c in zip(sums, counts)], counts
