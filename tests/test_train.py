"""Training-module tests. Tests that need the whisper-tiny tokenizer download it (public): marked `network`."""

import io
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

from asrx.train import (
    MODEL_KEYS,
    SpeechSeq2SeqCollator,
    eval_subset,
    ids_fingerprint,
    summarize_log_history,
    training_arguments,
)


def test_collator_pads_with_minus_100_and_strips_start_token():
    start = 50258
    feats = [np.zeros((80, 3000), dtype=np.float32), np.ones((80, 3000), dtype=np.float32)]
    out = SpeechSeq2SeqCollator(start)([
        {"input_features": feats[0], "labels": [start, 1, 2, 3]},
        {"input_features": feats[1], "labels": [start, 4]},
    ])
    assert out["input_features"].shape == (2, 80, 3000) and out["input_features"].dtype == torch.float32
    assert out["labels"].tolist() == [[1, 2, 3], [4, -100, -100]]


def test_collator_keeps_labels_without_start_token():
    out = SpeechSeq2SeqCollator(50258)([{"input_features": np.zeros((2, 3)), "labels": [7, 8]},
                                        {"input_features": np.zeros((2, 3)), "labels": [50258, 9]}])
    assert out["labels"].tolist() == [[7, 8], [50258, 9]]


def test_summarize_log_history_separates_zero_shot_from_best_checkpoint():
    history = [
        {"step": 0, "eval_wer": 0.20, "eval_loss": 1.0},
        {"step": 25, "loss": 0.9, "learning_rate": 1e-6},
        {"step": 500, "eval_wer": 0.15, "eval_loss": 0.8},
        {"step": 500, "eval_wer": 0.15, "eval_loss": 0.8},  # re-evaluated after a resume
        {"step": 1000, "eval_wer": 0.16, "eval_loss": 0.7},
        {"step": 1000, "train_loss": 0.85, "train_runtime": 10.0},
    ]
    s = summarize_log_history(history)
    assert [e["step"] for e in s["eval_curve"]] == [0, 500, 1000]
    assert s["zero_shot_eval"]["wer"] == 0.20
    assert s["best_eval"]["step"] == 500
    assert s["train_loss_curve"] == [{"step": 25, "loss": 0.9, "learning_rate": 1e-6}]


def test_eval_subset_is_fixed_by_seed():
    from datasets import Dataset

    ds = Dataset.from_dict({"audio_id": [f"s{i}" for i in range(50)]})
    a, b = eval_subset(ds, 10, seed=42), eval_subset(ds, 10, seed=42)
    assert a["audio_id"] == b["audio_id"] and len(a) == 10
    assert eval_subset(ds, None, 42) is ds and eval_subset(ds, 100, 42) is ds
    assert ids_fingerprint(a["audio_id"]) == ids_fingerprint(list(reversed(a["audio_id"])))


def test_training_arguments_drop_model_keys_and_keep_raw_columns(tmp_path):
    cfg = {"learning_rate": 1e-5, "max_steps": 10, "per_device_train_batch_size": 2, "fp16": False,
           "apply_spec_augment": True, "mask_time_prob": 0.05}
    args = training_arguments(cfg, str(tmp_path), seed=7, dataloader_num_workers=0)
    assert args.learning_rate == 1e-5 and args.max_steps == 10 and args.seed == 7
    assert args.remove_unused_columns is False and args.label_names == ["labels"]
    assert not any(hasattr(args, k) for k in MODEL_KEYS)


def _wav_bytes(seconds: float, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(seconds * sr), dtype=np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@pytest.mark.network
def test_select_segments_and_transform_with_whisper_tokenizer():
    from datasets import Dataset
    from transformers import WhisperProcessor

    from asrx.train import SegmentTransform, select_segments

    proc = WhisperProcessor.from_pretrained("openai/whisper-tiny", language="en", task="transcribe")
    ds = Dataset.from_dict({
        "audio_id": ["a", "b", "c"],
        "begin_time": [0.0, 0.0, 0.0], "end_time": [1.0, 31.0, 2.0],
        "text": ["YEAH I THINK THE S. P. ONE", "TOO LONG", ""],
        "audio": [{"bytes": _wav_bytes(1.0), "path": None}] * 3,
    })
    kept, report = select_segments(ds, proc.tokenizer, max_audio_s=30.0, max_label_tokens=448)
    assert kept["audio_id"] == ["a"]
    assert (report.too_long_audio, report.empty_text, report.kept) == (1, 1, 1)

    row = kept.with_transform(SegmentTransform(proc.feature_extractor, proc.tokenizer))[0]
    assert np.asarray(row["input_features"]).shape == (80, 3000)
    tok = proc.tokenizer
    assert tok.decode(row["labels"], skip_special_tokens=True) == "Yeah I think the S. P. one"
    prefix = tok.convert_ids_to_tokens(row["labels"][:4])
    assert prefix == ["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"]
    assert row["labels"][-1] == tok.eos_token_id


@pytest.mark.network
def test_compute_metrics_scores_normalized_wer():
    from transformers import WhisperTokenizer

    from asrx.text.normalize_en import get_normalizer
    from asrx.train import make_compute_metrics

    tok = WhisperTokenizer.from_pretrained("openai/whisper-tiny", language="en", task="transcribe")
    refs = tok(["Yeah I think so", "Okay"]).input_ids
    hyps = tok(["yeah, I think so.", "Okay okay"]).input_ids
    width = max(map(len, refs + hyps))
    pad = lambda rows: np.array([r + [-100] * (width - len(r)) for r in rows])
    m = make_compute_metrics(tok, get_normalizer("standard"))(SimpleNamespace(predictions=pad(hyps), label_ids=pad(refs)))
    assert m["wer"] == pytest.approx(1 / 5)  # one insertion over five reference words
    assert m["ins_rate"] == pytest.approx(1 / 5) and m["sub_rate"] == 0 and m["del_rate"] == 0


def test_arabic_training_text_is_used_as_is():
    import pickle

    from asrx.train import TRAINING_TEXT

    assert TRAINING_TEXT["ar"]("قال: أنا هنا.") == "قال: أنا هنا."
    assert pickle.loads(pickle.dumps(TRAINING_TEXT["ar"]))("x") == "x"  # data-loader workers pickle it
