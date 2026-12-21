"""Fine-tuning Whisper on segments (AMI for English, SADA + MGB-3 for Arabic): data preparation, collator, WER
metric and trainer setup.

Training examples are the annotated AMI segments (one utterance each). Audio stays as WAV bytes in the
dataset and is decoded and turned into log-Mel features on the fly (``with_transform``), in the data-loader
workers: precomputing features for 108k segments would need about 100 GB (80 × 3000 floats each).
Targets are the lightly cased training text of :func:`asrx.features.ami_to_training_text` (DESIGN §2.2),
behind Whisper's ``<|startoftranscript|><|en|><|transcribe|><|notimestamps|>`` prefix. Arabic targets are the
already cleaned text from ``scripts/prepare_ar.py`` (DESIGN decision 48), used as they are.
"""

from __future__ import annotations

import hashlib
import io
import logging
import statistics
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from transformers import TrainerCallback

from asrx.audio import SAMPLE_RATE, load_audio
from asrx.evaluate.metrics import score_normalized
from asrx.features import FilterReport, ami_to_training_text, filter_segments, spec_augment_config

log = logging.getLogger(__name__)

# Keys of the config's ``train`` section that configure the model, not Seq2SeqTrainingArguments.
MODEL_KEYS = {"apply_spec_augment", "mask_time_prob", "mask_time_length", "mask_feature_prob", "mask_feature_length"}


# ----------------------------------------------------------------------------- data

def keep_text(text: str) -> str:
    """Training text for datasets whose ``text`` column is already the target (the Arabic prepared sets)."""
    return text


# Training-text function per language (module-level functions, so data-loader workers can pickle them).
TRAINING_TEXT: dict[str, Callable[[str], str]] = {"en": ami_to_training_text, "ar": keep_text}


def select_segments(ds, tokenizer, max_audio_s: float, max_label_tokens: int,
                    text_fn: Callable[[str], str] = ami_to_training_text) -> tuple[Any, FilterReport]:
    """Drop segments that do not fit Whisper (audio > 30 s, label too long, empty text).

    Reads only the time and text columns, so the audio is not decoded.
    """
    durations = [float(e) - float(b) for b, e in zip(ds["begin_time"], ds["end_time"])]
    texts = [text_fn(t) for t in ds["text"]]
    keep, report = filter_segments(durations, texts, tokenizer, max_audio_s, max_label_tokens)
    return ds.select(keep), report


def eval_subset(ds, n: int | None, seed: int):
    """A fixed random subset of ``n`` segments (all of them if ``n`` is None or larger than the set)."""
    if n is None or n >= len(ds):
        return ds
    return ds.shuffle(seed=seed).select(range(n))


def ids_fingerprint(audio_ids: Sequence[str]) -> str:
    """SHA-256 over the sorted segment ids: identifies the exact evaluation subset in a run record."""
    return hashlib.sha256("\n".join(sorted(audio_ids)).encode()).hexdigest()


class SegmentTransform:
    """Turns raw segment rows into model inputs: log-Mel ``input_features`` and token ``labels``.

    Used with ``Dataset.with_transform``; it is a plain picklable object so the data-loader workers can run it.
    """

    def __init__(self, feature_extractor, tokenizer, text_fn: Callable[[str], str] = ami_to_training_text) -> None:
        self.feature_extractor = feature_extractor
        self.tokenizer = tokenizer
        self.text_fn = text_fn

    def __call__(self, batch: Mapping[str, list]) -> dict[str, list]:
        audios = [load_audio(io.BytesIO(a["bytes"])) for a in batch["audio"]]
        feats = self.feature_extractor(audios, sampling_rate=SAMPLE_RATE, return_tensors="np").input_features
        labels = self.tokenizer([self.text_fn(t) for t in batch["text"]]).input_ids
        return {"input_features": list(feats), "labels": labels}


@dataclass
class SpeechSeq2SeqCollator:
    """Stacks log-Mel features and pads labels with -100 (ignored by the loss).

    The model prepends ``decoder_start_token_id`` itself when it shifts the labels right, so a leading
    start token in the labels is removed here.
    """

    decoder_start_token_id: int

    def __call__(self, features: Sequence[Mapping[str, Any]]) -> dict[str, torch.Tensor]:
        inputs = torch.from_numpy(np.stack([np.asarray(f["input_features"], dtype=np.float32) for f in features]))
        max_len = max(len(f["labels"]) for f in features)
        labels = torch.full((len(features), max_len), -100, dtype=torch.long)
        for i, f in enumerate(features):
            labels[i, : len(f["labels"])] = torch.as_tensor(f["labels"], dtype=torch.long)
        if bool((labels[:, 0] == self.decoder_start_token_id).all()):
            labels = labels[:, 1:]
        return {"input_features": inputs, "labels": labels}


# ----------------------------------------------------------------------------- metric

def make_compute_metrics(tokenizer, normalizer: Callable[[str], str]) -> Callable:
    """``compute_metrics`` for Seq2SeqTrainer: corpus WER (and S/D/I rates) after ``normalizer``.

    References are decoded from the labels, i.e. the training text; with the ``standard`` normalization this
    scores the same as the original AMI text (both are lowercased and stripped of punctuation).
    """

    def compute(pred) -> dict[str, float]:
        pred_ids = np.where(pred.predictions == -100, tokenizer.pad_token_id, pred.predictions)
        label_ids = np.where(pred.label_ids == -100, tokenizer.pad_token_id, pred.label_ids)
        hyps = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        refs = tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        m, _, _ = score_normalized(refs, hyps, normalizer)
        return {"wer": m["wer"], "sub_rate": m["sub_rate"], "del_rate": m["del_rate"], "ins_rate": m["ins_rate"]}

    return compute


# ----------------------------------------------------------------------------- model and arguments

def load_model(model_id: str, train_cfg: Mapping[str, Any], language: str, task: str):
    """Whisper with SpecAugment settings from the config and generation fixed to ``language``/``task``.

    No timestamps and no forced decoder ids: evaluation during training decodes like the Phase 1 baselines.
    """
    from transformers import WhisperForConditionalGeneration

    model = WhisperForConditionalGeneration.from_pretrained(model_id, **spec_augment_config(train_cfg))
    model.config.forced_decoder_ids = None
    gc = model.generation_config
    gc.forced_decoder_ids = None
    gc.language, gc.task = language, task
    gc.return_timestamps = False
    if train_cfg.get("gradient_checkpointing"):
        model.config.use_cache = False
    return model


def training_arguments(train_cfg: Mapping[str, Any], output_dir: str, seed: int, **overrides: Any):
    """``Seq2SeqTrainingArguments`` from the config's ``train`` section (model keys removed) plus overrides."""
    from transformers import Seq2SeqTrainingArguments

    kwargs = {k: v for k, v in dict(train_cfg).items() if k not in MODEL_KEYS}
    kwargs.update(
        output_dir=output_dir,
        seed=seed,
        remove_unused_columns=False,  # the transform needs the raw audio and text columns
        label_names=["labels"],
        report_to=[],
    )
    kwargs.update(overrides)
    if not torch.cuda.is_available():
        kwargs["fp16"] = kwargs["bf16"] = False
    return Seq2SeqTrainingArguments(**kwargs)


# ----------------------------------------------------------------------------- bookkeeping

class StepTimer(TrainerCallback):
    """Trainer callback recording wall-clock time per optimizer step and peak GPU memory."""

    def __init__(self) -> None:
        super().__init__()
        self.step_seconds: list[float] = []
        self._t: float | None = None

    def on_step_begin(self, args, state, control, **kwargs) -> None:
        self._t = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs) -> None:
        if self._t is not None:
            self.step_seconds.append(time.perf_counter() - self._t)
            self._t = None

    def summary(self, skip: int = 10) -> dict[str, float | int | None]:
        """Median and mean seconds per step, ignoring the first ``skip`` steps (warm-up, worker start)."""
        steps = self.step_seconds[skip:] if len(self.step_seconds) > skip else self.step_seconds
        peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
        return {
            "timed_steps": len(steps),
            "median_s_per_step": statistics.median(steps) if steps else None,
            "mean_s_per_step": statistics.fmean(steps) if steps else None,
            "peak_gpu_mem_gib": peak,
        }


def summarize_log_history(log_history: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Evaluation curve, sampled training loss and the best evaluation from ``trainer.state.log_history``."""
    # a resumed run can evaluate the same step twice (eval_on_start on the resumed checkpoint): keep the last
    by_step = {e["step"]: {"step": e["step"], "wer": e["eval_wer"], "loss": e.get("eval_loss")}
               for e in log_history if "eval_wer" in e}
    evals = [by_step[k] for k in sorted(by_step)]
    train = [{"step": e["step"], "loss": e["loss"], "learning_rate": e.get("learning_rate")}
             for e in log_history if "loss" in e and "eval_wer" not in e]
    trained = [e for e in evals if e["step"] > 0]  # step 0 (eval_on_start) is the zero-shot model, not a checkpoint
    best = min(trained, key=lambda e: e["wer"]) if trained else None
    zero_shot = next((e for e in evals if e["step"] == 0), None)
    return {"eval_curve": evals, "train_loss_curve": train, "zero_shot_eval": zero_shot, "best_eval": best}
