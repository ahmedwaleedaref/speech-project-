"""Segment-level (short-form) evaluation on AMI: WER/CER under both normalizations, backchannel recall, RTF.

Runs every combination of --models × --mics × --decoding and writes one run record per combination
to the runs directory, plus the per-segment predictions (gzipped JSONL) under predictions/.

Long runs are safe to interrupt:
  * predictions are appended to partial/<run name>.jsonl after every batch; rerunning the same
    command skips segments already decoded and carries the accumulated decode time over (for RTF);
  * combinations that already have a run record are skipped (use --rerun to force);
  * --time-budget-h stops cleanly (exit code 3) before a platform limit, e.g. Kaggle's 12 h;
  * on CUDA out-of-memory the batch is halved and retried, and the smaller size is kept.

Examples:
    # local CPU smoke test
    python scripts/eval_shortform.py --models openai/whisper-tiny --mics ihm --max-samples 50 --streaming --device cpu
    # full zero-shot baselines (GPU)
    python scripts/eval_shortform.py --mics ihm --decoding greedy beam --time-budget-h 11
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from asrx.config import load_config
from asrx.data.ami import decode_segment_audio, load_segments
from asrx.evaluate.metrics import backchannel_recall, score_normalized
from asrx.runs import RUNS_DIR, write_run_record
from asrx.text.normalize_en import get_normalizer, normalize_vocabulary
from asrx.transcribe import Transcription, WhisperTranscriber

log = logging.getLogger("eval_shortform")
EXIT_TIME_BUDGET = 3


class TimeBudgetExceeded(RuntimeError):
    """Raised between batches when the time budget is used up."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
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
    p.add_argument("--runs-dir", type=Path, default=RUNS_DIR, help="where run records, predictions and partial files go")
    p.add_argument("--rerun", action="store_true", help="redo combinations that already have a run record")
    p.add_argument("--time-budget-h", type=float, default=None, help="stop cleanly after this many hours")
    p.add_argument("overrides", nargs="*", help="config overrides key=value")
    return p.parse_args(argv)


# ----------------------------------------------------------------------------- bookkeeping

def run_name(model_id: str, mic: str, split: str, decoding: str, tag: str, max_samples: int | None) -> str:
    name = f"shortform_{model_id.rstrip('/').split('/')[-1]}_{mic}_{split}_{decoding}"
    if max_samples:
        name += f"_n{max_samples}"
    return name + (f"_{tag}" if tag else "")


def find_record(runs_dir: Path, name: str) -> Path | None:
    """An existing run record for ``name`` (records are ``<timestamp>_<name>.json``)."""
    matches = sorted(runs_dir.glob(f"*_{name}.json"))
    return matches[-1] if matches else None


def load_partial(path: Path) -> tuple[dict[str, Transcription], float, int | None]:
    """Read a partial predictions file: (results by audio_id, decode seconds so far, last batch size).

    Each line is one finished batch. A truncated last line (killed mid-write) is ignored.
    """
    done: dict[str, Transcription] = {}
    elapsed, batch_size = 0.0, None
    if not path.exists():
        return done, elapsed, batch_size
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                break
            for item in entry["items"]:
                done[item["audio_id"]] = Transcription(item["text"], item["avg_logprob"], item["n_tokens"])
            elapsed, batch_size = entry["elapsed"], entry["batch_size"]
    return done, elapsed, batch_size


def append_partial(path: Path, ids: list[str], results: list[Transcription], elapsed: float, batch_size: int) -> None:
    entry = {"elapsed": elapsed, "batch_size": batch_size,
             "items": [{"audio_id": i, "text": r.text, "avg_logprob": r.avg_logprob, "n_tokens": r.n_tokens}
                       for i, r in zip(ids, results)]}
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


# ----------------------------------------------------------------------------- decoding

def load_rows(mic: str, split: str, max_samples: int | None, streaming: bool) -> list[dict]:
    """Segments as a list of dicts (audio still encoded), sorted by duration, longest first.

    Longest first means the most memory-hungry batch comes first, so an out-of-memory error
    (and the batch-size reduction it triggers) happens at the start, not hours in.
    """
    ds = load_segments(mic, split, streaming=streaming, max_samples=max_samples)
    rows = [dict(r) for r in ds]
    for r in rows:
        r["duration"] = float(r["end_time"] - r["begin_time"])
    rows.sort(key=lambda r: (-r["duration"], r["audio_id"]))
    return rows


def _timed_batch(tr: WhisperTranscriber, audios, num_beams: int, max_new_tokens: int):
    cuda = tr.device.startswith("cuda")
    if cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = tr.transcribe_batch(audios, num_beams=num_beams, max_new_tokens=max_new_tokens)
    if cuda:
        torch.cuda.synchronize()
    return out, time.perf_counter() - t0


def decode_all(tr: WhisperTranscriber, rows: list[dict], num_beams: int, batch_size: int, max_new_tokens: int,
               partial_path: Path | None = None, deadline: float | None = None):
    """Transcribe all rows, resuming from ``partial_path`` if it exists.

    Returns:
        (results aligned with ``rows``, decode seconds, final batch size). Audio decoding is not timed.

    Raises:
        TimeBudgetExceeded: when ``deadline`` (a ``time.time()`` value) passes; progress is kept.
    """
    done, elapsed, saved_bs = load_partial(partial_path) if partial_path else ({}, 0.0, None)
    bs = min(batch_size, saved_bs or batch_size)
    todo = [r for r in rows if r["audio_id"] not in done]
    if done:
        log.info("  resuming: %d/%d segments already decoded (%.0f s of decode time)", len(done), len(rows), elapsed)
    if todo:
        tr.transcribe_batch([decode_segment_audio(todo[0])], num_beams=num_beams)  # warm-up, untimed
    i, last_log, session_t, session_n = 0, time.time(), 0.0, 0
    while i < len(todo):
        if deadline is not None and time.time() > deadline:
            raise TimeBudgetExceeded(f"{len(done)}/{len(rows)} segments done")
        batch = todo[i:i + bs]
        audios = [decode_segment_audio(r) for r in batch]
        try:
            results, dt = _timed_batch(tr, audios, num_beams, max_new_tokens)
        except torch.cuda.OutOfMemoryError:
            if bs == 1:
                raise
            del audios
            torch.cuda.empty_cache()
            bs = max(1, bs // 2)
            log.warning("  CUDA out of memory: batch size -> %d", bs)
            continue
        elapsed += dt
        session_t, session_n = session_t + dt, session_n + len(batch)
        ids = [r["audio_id"] for r in batch]
        done.update(zip(ids, results))
        if partial_path:
            append_partial(partial_path, ids, results, elapsed, bs)
        i += len(batch)
        if time.time() - last_log > 60 or i == len(todo):
            rate = session_n / session_t if session_t else float("nan")
            remaining = (len(rows) - len(done)) / rate if rate == rate and rate > 0 else float("nan")
            log.info("  %d/%d segments | %.2f seg/s | batch %d | ETA %.1f min",
                     len(done), len(rows), rate, bs, remaining / 60)
            last_log = time.time()
    return [done[r["audio_id"]] for r in rows], elapsed, bs


# ----------------------------------------------------------------------------- scoring and output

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


def finish_combination(args, cfg, tr, model_id, mic, decoding, num_beams, batch_size, rows, results, elapsed) -> Path:
    """Score, save predictions and write the run record for one finished combination."""
    audio_s = sum(r["duration"] for r in rows)
    hyps = [r.text for r in results]
    metrics = compute_metrics([r["text"] for r in rows], hyps, cfg.text.normalizations, cfg.text.backchannels)
    metrics["rtf"] = elapsed / audio_s
    metrics["mean_confidence"] = float(np.mean([r.confidence for r in results]))
    name = run_name(model_id, mic, args.split, decoding, args.tag, args.max_samples)
    pred_path = args.runs_dir / "predictions" / f"{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}_{name}.jsonl.gz"
    save_predictions(pred_path, rows, results)
    record = write_run_record(
        name,
        config={"decoding": decoding, "num_beams": num_beams, "batch_size_final": batch_size,
                "batch_size_requested": args.batch_size or cfg.decoding.batch_size,
                "device": tr.device, "dtype": str(tr.dtype), "language": cfg.language,
                "condition_on_previous_text": False, "timestamps": False,
                "normalizations": list(cfg.text.normalizations), "config_file": cfg.config_path},
        model_id=model_id,
        dataset={"hf_dataset": "edinburghcstr/ami", "config": mic, "split": args.split,
                 "n_segments": len(rows), "audio_hours": round(audio_s / 3600, 4),
                 "subset": f"first {args.max_samples} (streaming order)" if args.max_samples else "full"},
        metrics=metrics,
        runtime_s=round(elapsed, 2),
        extra={"predictions": pred_path.name},
        runs_dir=args.runs_dir,
    )
    log.info("WER standard %.4f | verbatim %.4f | RTF %.4f -> %s",
             metrics["standard"]["wer"], metrics["verbatim"]["wer"], metrics["rtf"], record.name)
    return record


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config(args.config, args.overrides)
    models = args.models or list(cfg.model.zero_shot_baselines)
    mics = args.mics or list(cfg.data.eval_configs)
    batch_size = args.batch_size or cfg.decoding.batch_size
    deadline = time.time() + args.time_budget_h * 3600 if args.time_budget_h else None
    partial_dir = args.runs_dir / "partial"
    partial_dir.mkdir(parents=True, exist_ok=True)

    for mic in mics:
        pending = [(m, d) for m in models for d in args.decoding
                   if args.rerun or not find_record(args.runs_dir, run_name(m, mic, args.split, d, args.tag, args.max_samples))]
        if not pending:
            log.info("%s: all combinations already have run records", mic)
            continue
        rows = load_rows(mic, args.split, args.max_samples, args.streaming)
        log.info("%s/%s: %d segments, %.2f h", mic, args.split, len(rows), sum(r["duration"] for r in rows) / 3600)
        for model_id in models:
            decodings = [d for m, d in pending if m == model_id]
            if not decodings:
                log.info("%s | %s: already done", model_id, mic)
                continue
            tr = WhisperTranscriber(model_id, language=cfg.language, task=cfg.task, device=args.device)
            for decoding in decodings:
                num_beams = 1 if decoding == "greedy" else cfg.decoding.num_beams
                name = run_name(model_id, mic, args.split, decoding, args.tag, args.max_samples)
                partial = partial_dir / f"{name}.jsonl"
                if args.rerun and partial.exists():
                    partial.unlink()
                log.info("%s | %s | %s (beams=%d, batch=%d)", model_id, mic, decoding, num_beams, batch_size)
                try:
                    results, elapsed, final_bs = decode_all(tr, rows, num_beams, batch_size,
                                                            cfg.decoding.max_new_tokens, partial, deadline)
                except TimeBudgetExceeded as exc:
                    log.warning("time budget reached (%s); rerun the same command to resume", exc)
                    return EXIT_TIME_BUDGET
                finish_combination(args, cfg, tr, model_id, mic, decoding, num_beams, final_bs, rows, results, elapsed)
                partial.unlink(missing_ok=True)
            del tr
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    code = main()
    if "--streaming" in sys.argv:
        # A streaming Hub dataset abandoned after take(n) keeps a prefetch thread alive, and it aborts
        # during interpreter shutdown (exit 134). All outputs are flushed (partials are fsync'ed), so
        # leave without running interpreter teardown to keep the exit code meaningful.
        logging.shutdown()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    sys.exit(code)
