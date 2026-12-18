"""Segment-level (short-form) evaluation on AMI: WER/CER under both normalizations, backchannel recall, RTF.

Runs every combination of --models × --mics × --decoding and writes one run record per combination
to reports/runs/, plus the per-segment predictions (gzipped JSONL) to reports/runs/predictions/.

Examples:
    # local CPU smoke test
    python scripts/eval_shortform.py --models openai/whisper-tiny --mics ihm --max-samples 50 --streaming --device cpu
    # full zero-shot baselines (GPU)
    python scripts/eval_shortform.py --mics ihm --decoding greedy beam
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from asrx.config import load_config
from asrx.data.ami import decode_segment_audio, load_segments
from asrx.evaluate.metrics import backchannel_recall, score_normalized
from asrx.runs import RUNS_DIR, write_run_record
from asrx.text.normalize_en import get_normalizer, normalize_vocabulary
from asrx.transcribe import WhisperTranscriber

log = logging.getLogger("eval_shortform")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="configs/en_ami.yaml")
    p.add_argument("--models", nargs="+", default=None, help="default: model.zero_shot_baselines")
    p.add_argument("--mics", nargs="+", default=None, help="AMI configs, default: data.eval_configs")
    p.add_argument("--split", default="test")
    p.add_argument("--decoding", nargs="+", default=["greedy", "beam"], choices=["greedy", "beam"])
    p.add_argument("--max-samples", type=int, default=None, help="first N segments only (smoke tests)")
    p.add_argument("--streaming", action="store_true", help="stream from the Hub instead of downloading the split")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--tag", default="", help="suffix for run names, e.g. 'finetuned'")
    p.add_argument("overrides", nargs="*", help="config overrides key=value")
    return p.parse_args()


def load_rows(mic: str, split: str, max_samples: int | None, streaming: bool) -> list[dict]:
    """Segments as a list of dicts (audio still encoded), sorted by duration, longest first."""
    ds = load_segments(mic, split, streaming=streaming, max_samples=max_samples)
    rows = [dict(r) for r in ds]
    for r in rows:
        r["duration"] = float(r["end_time"] - r["begin_time"])
    rows.sort(key=lambda r: -r["duration"])
    return rows


def decode_all(tr: WhisperTranscriber, rows: list[dict], num_beams: int, batch_size: int, max_new_tokens: int):
    """Transcribe all rows; return (transcriptions, decode seconds). Audio decoding is not timed."""
    tr.transcribe_batch([decode_segment_audio(rows[0])], num_beams=num_beams)  # warm-up, untimed
    results, elapsed = [], 0.0
    for start in range(0, len(rows), batch_size):
        audios = [decode_segment_audio(r) for r in rows[start:start + batch_size]]
        if tr.device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        results += tr.transcribe_batch(audios, num_beams=num_beams, max_new_tokens=max_new_tokens)
        if tr.device.startswith("cuda"):
            torch.cuda.synchronize()
        elapsed += time.perf_counter() - t0
        log.info("  %d/%d segments", min(start + batch_size, len(rows)), len(rows))
    return results, elapsed


def compute_metrics(refs: list[str], hyps: list[str], normalizations, backchannels) -> dict:
    metrics: dict = {}
    for name in normalizations:
        m, nrefs, nhyps = score_normalized(refs, hyps, get_normalizer(name))
        metrics[name] = m
        if name == "verbatim":
            metrics["backchannel_recall"] = backchannel_recall(nrefs, nhyps, normalize_vocabulary(backchannels))
    return metrics


def save_predictions(path: Path, rows: list[dict], results) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for r, res in zip(rows, results):
            fh.write(json.dumps({
                "audio_id": r["audio_id"], "meeting_id": r["meeting_id"], "speaker_id": r["speaker_id"],
                "microphone_id": r["microphone_id"], "duration": round(r["duration"], 3),
                "ref": r["text"], "hyp": res.text, "avg_logprob": round(res.avg_logprob, 4),
            }, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config(args.config, args.overrides)
    models = args.models or list(cfg.model.zero_shot_baselines)
    mics = args.mics or list(cfg.data.eval_configs)
    batch_size = args.batch_size or cfg.decoding.batch_size

    for mic in mics:
        rows = load_rows(mic, args.split, args.max_samples, args.streaming)
        audio_s = sum(r["duration"] for r in rows)
        log.info("%s/%s: %d segments, %.2f h", mic, args.split, len(rows), audio_s / 3600)
        refs = [r["text"] for r in rows]
        for model_id in models:
            tr = WhisperTranscriber(model_id, language=cfg.language, task=cfg.task, device=args.device)
            for decoding in args.decoding:
                num_beams = 1 if decoding == "greedy" else cfg.decoding.num_beams
                log.info("%s | %s | %s (beams=%d, batch=%d)", model_id, mic, decoding, num_beams, batch_size)
                results, elapsed = decode_all(tr, rows, num_beams, batch_size, cfg.decoding.max_new_tokens)
                hyps = [r.text for r in results]
                metrics = compute_metrics(refs, hyps, cfg.text.normalizations, cfg.text.backchannels)
                metrics["rtf"] = elapsed / audio_s
                metrics["mean_confidence"] = float(np.mean([r.confidence for r in results]))

                name = f"shortform_{model_id.split('/')[-1]}_{mic}_{args.split}_{decoding}" + (
                    f"_{args.tag}" if args.tag else "")
                pred_path = RUNS_DIR / "predictions" / f"{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}_{name}.jsonl.gz"
                save_predictions(pred_path, rows, results)
                record = write_run_record(
                    name,
                    config={"decoding": decoding, "num_beams": num_beams, "batch_size": batch_size,
                            "device": tr.device, "dtype": str(tr.dtype), "language": cfg.language,
                            "condition_on_previous_text": False, "timestamps": False,
                            "normalizations": list(cfg.text.normalizations), "config_file": cfg.config_path},
                    model_id=model_id,
                    dataset={"hf_dataset": "edinburghcstr/ami", "config": mic, "split": args.split,
                             "n_segments": len(rows), "audio_hours": round(audio_s / 3600, 4),
                             "subset": f"first {args.max_samples} (streaming order)" if args.max_samples else "full"},
                    metrics=metrics,
                    runtime_s=round(elapsed, 2),
                    extra={"predictions": str(pred_path.relative_to(RUNS_DIR.parents[1]))},
                )
                log.info("WER standard %.4f | verbatim %.4f | RTF %.4f -> %s",
                         metrics["standard"]["wer"], metrics["verbatim"]["wer"], metrics["rtf"], record.name)
            del tr
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
