"""Batched Whisper decoding with Hugging Face transformers.

Each input is one ≤30 s audio array (an AMI segment, or a Cut & Merge chunk in Phase 2). Decoding
is forced to the configured language and task, without timestamp tokens and without
previous-text conditioning: every chunk is decoded independently, as in WhisperX.

Confidence is the mean log-probability of the emitted tokens (EOS included, padding excluded) under
the model, computed by one teacher-forced decoder pass over the final sequences. The definition is
the same for greedy and beam search, and generation never has to keep per-step vocabulary scores
(which for beam = 5 × batch 16 would hold 80 × 51,865 logits per step). The encoder runs once per
batch; its output is shared by generation and scoring. ``exp(confidence)`` is the geometric-mean
token probability, in [0, 1].
"""

from __future__ import annotations

import copy
import math
import zlib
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
    fallback_temperature: float | None = None  # set when the loop guard replaced a repetitive output

    @property
    def confidence(self) -> float:
        """Geometric-mean token probability, in [0, 1]."""
        return math.exp(self.avg_logprob)


def compression_ratio(text: str) -> float:
    """UTF-8 bytes / zlib-compressed bytes, as in OpenAI's Whisper; repetition loops score high."""
    data = text.encode("utf-8")
    return len(data) / len(zlib.compress(data)) if data else 0.0


@dataclass(frozen=True)
class LoopGuard:
    """Re-decode outputs whose compression ratio exceeds ``threshold`` by sampling at rising temperatures.

    The first candidate at or below the threshold replaces the output; if none is, the least repetitive candidate
    (original included) is kept. Sampling is seeded, so a run is repeatable on the same hardware and software.
    Thresholds are per language (DESIGN decision 47): normal transcripts compress less in English than in
    Arabic, whose letters take two UTF-8 bytes each.
    """

    threshold: float = 2.4
    temperatures: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8, 1.0)
    seed: int = 0

    @classmethod
    def from_config(cls, cfg) -> "LoopGuard | None":
        """``decoding.loop_guard`` mapping → LoopGuard, or None when absent or ``enabled: false``."""
        if not cfg or not cfg.get("enabled", False):
            return None
        return cls(threshold=float(cfg.get("compression_ratio_threshold", 2.4)),
                   temperatures=tuple(float(t) for t in cfg.get("temperatures", cls.temperatures)),
                   seed=int(cfg.get("seed", 0)))


# OpenAI transcribe() defaults for sequential long-form decoding (system A). transformers reads these from
# generate() arguments; it computes the compression ratio on token ids, and documents 1.35 as the
# equivalent of OpenAI's 2.4 on text.
LONGFORM_KWARGS = {
    "return_timestamps": True,
    "condition_on_prev_tokens": True,
    "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    "compression_ratio_threshold": 1.35,
    "logprob_threshold": -1.0,
    "no_speech_threshold": 0.6,
}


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
        loop_guard: LoopGuard | None = None,
    ) -> None:
        self.model_id = model_id
        self.loop_guard = loop_guard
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
        gc.output_scores = False
        gc.return_dict_in_generate = False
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
        feats = self.features(audios)
        encoded = self.model.get_encoder()(feats)
        gc = self.generation_config(num_beams, max_new_tokens)
        sequences = self.model.generate(input_features=feats, encoder_outputs=encoded, generation_config=gc)
        generated = self._strip_prefix(sequences)
        texts = self.processor.batch_decode(generated, skip_special_tokens=True)
        logprobs, counts = self._score(encoded, generated)
        out = [
            Transcription(text=t.strip(), avg_logprob=lp, n_tokens=n)
            for t, lp, n in zip(texts, logprobs, counts)
        ]
        if self.loop_guard is not None:
            self._guard_loops(out, feats, encoded, max_new_tokens)
        return out

    def _guard_loops(self, out: list[Transcription], feats: torch.Tensor, encoded, max_new_tokens: int) -> None:
        """Replace repetitive outputs in place (see :class:`LoopGuard`)."""
        guard = self.loop_guard
        pending = [i for i, t in enumerate(out) if compression_ratio(t.text) > guard.threshold]
        best = {i: (compression_ratio(out[i].text), out[i]) for i in pending}
        for temperature in guard.temperatures:
            if not pending:
                break
            idx = torch.tensor(pending, device=feats.device)
            sub_feats = feats.index_select(0, idx)
            sub_enc = copy.copy(encoded)
            sub_enc["last_hidden_state"] = encoded.last_hidden_state.index_select(0, idx)
            gc = self.generation_config(1, max_new_tokens)
            torch.manual_seed(guard.seed + int(round(temperature * 100)))
            # Whisper's generate() sets do_sample from its own ``temperature`` argument (greedy when it is None)
            # and ignores the temperature on the generation config, so it must be passed here.
            seqs = self._strip_prefix(self.model.generate(input_features=sub_feats, encoder_outputs=sub_enc,
                                                          generation_config=gc, temperature=temperature))
            texts = self.processor.batch_decode(seqs, skip_special_tokens=True)
            logprobs, counts = self._score(sub_enc, seqs)
            still = []
            for i, t, lp, n in zip(pending, texts, logprobs, counts):
                cand = Transcription(t.strip(), lp, n, fallback_temperature=temperature)
                ratio = compression_ratio(cand.text)
                if ratio < best[i][0]:
                    best[i] = (ratio, cand)
                if ratio > guard.threshold:
                    still.append(i)
            pending = still
        for i, (_, cand) in best.items():
            out[i] = cand

    @torch.inference_mode()
    def transcribe_longform(self, audio: np.ndarray) -> dict:
        """Sequential long-form decoding as in OpenAI's ``transcribe()`` (system A in the long-form eval).

        Each 30 s window is conditioned on the previous window's text and uses timestamp tokens to decide
        where the next window starts; a window is re-decoded at a higher temperature when its output is
        too repetitive (compression ratio), too unlikely (mean log-prob), or judged silent.

        Returns ``{"text", "segments": [{start, end, text}]}``.
        """
        gc = copy.deepcopy(self.model.generation_config)
        gc.language, gc.task = self.language, self.task
        gc.num_beams = 1
        gc.output_scores = False
        gc.return_dict_in_generate = False
        long = len(audio) > 30 * SAMPLE_RATE
        inputs = self.processor.feature_extractor(
            audio, sampling_rate=SAMPLE_RATE, return_tensors="pt", return_attention_mask=True,
            **({"truncation": False, "padding": "longest"} if long else {}))
        out = self.model.generate(
            input_features=inputs.input_features.to(self.device, dtype=self.dtype),
            attention_mask=inputs.attention_mask.to(self.device),
            generation_config=gc, return_segments=True, **LONGFORM_KWARGS)
        segments = [
            {"start": round(float(seg["start"]), 3), "end": round(float(seg["end"]), 3),
             "text": self.processor.decode(seg["tokens"], skip_special_tokens=True).strip()}
            for seg in out["segments"][0]
        ]
        return {"text": " ".join(seg["text"] for seg in segments if seg["text"]), "segments": segments}

    @property
    def prefix_ids(self) -> list[int]:
        """Decoder prompt: <|startoftranscript|> <|lang|> <|task|> <|notimestamps|>."""
        tok = self.processor.tokenizer
        tok.set_prefix_tokens(language=self.language, task=self.task, predict_timestamps=False)
        return list(tok.prefix_tokens)

    def _strip_prefix(self, sequences: torch.Tensor) -> torch.Tensor:
        """Drop the decoder prompt if generate() returned it (transformers 5 does not)."""
        prefix = torch.tensor(self.prefix_ids, device=sequences.device)
        n = len(prefix)
        if sequences.shape[1] >= n and torch.all(sequences[:, :n] == prefix):
            return sequences[:, n:]
        return sequences

    def _score(self, encoded, generated: torch.Tensor) -> tuple[list[float], list[int]]:
        """Teacher-forced mean log-prob of the generated tokens, and their count, per sequence."""
        eos_id = self.model.generation_config.eos_token_id
        pad_id = self.model.generation_config.pad_token_id
        # A token counts up to and including the first EOS (Whisper pads with EOS after it).
        is_eos = generated == eos_id
        mask = (torch.cumsum(is_eos.int(), dim=1) - is_eos.int()) == 0
        if pad_id is not None and pad_id != eos_id:
            mask &= generated != pad_id
        prefix = torch.tensor(self.prefix_ids, device=generated.device).expand(generated.shape[0], -1)
        full = torch.cat([prefix, generated], dim=1)
        logits = self.model(encoder_outputs=encoded, decoder_input_ids=full[:, :-1]).logits
        logits = logits[:, prefix.shape[1] - 1:].float()  # positions that predict the generated tokens
        token_lp = logits.gather(-1, generated.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, dim=-1)
        token_lp = token_lp.masked_fill(~mask, 0.0)
        counts = mask.sum(dim=1)
        means = token_lp.sum(dim=1) / counts.clamp(min=1)
        return means.tolist(), counts.tolist()
