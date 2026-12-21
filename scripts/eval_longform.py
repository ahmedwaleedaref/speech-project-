"""Long-form evaluation on full recordings (AMI test meetings; Arabic: SADA test recordings): system A, B or C,
one system per call.

    A  plain Hugging Face Whisper long-form decoding (sequential, previous-text conditioning, fallback)
    B  our WhisperX pipeline (VAD -> Cut & Merge -> batched Whisper -> forced alignment -> diarization)
    C  the official whisperx package; its outputs come from scripts/run_whisperx.py (--whisperx-dir)

    python scripts/eval_longform.py --system B
    python scripts/eval_longform.py --system B cut_merge.merge_tau=15          # chunk-size ablation
    python scripts/eval_longform.py --system B --batch-size 1 --meetings EN2002a ES2004a IS1009a TS3003a
    python scripts/eval_longform.py --system A
    python scripts/eval_longform.py --system C --whisperx-dir reports/runs/whisperx/<name>
    python scripts/eval_longform.py --config configs/ar_sada.yaml --system B      # Arabic, SADA test recordings

Arabic references transcribe only part of each recording, so words, DER and cpWER are scored inside the
transcribed regions (UEM, DESIGN decision 53), and word-timing precision/recall is not computed (no word times).

Per-meeting hypotheses go to ``reports/runs/longform/<run name>/<meeting>.json.gz``; a rerun skips meetings
already there, and ``--time-budget-h`` stops cleanly between meetings (exit code 3). VAD scores and
diarization turns are cached per meeting under ``reports/runs/longform/cache/`` and reused by later B runs,
so the ablations redo only Cut & Merge, decoding and alignment (the reused stages' original times are
added back for the full RTF). The run record is written once every requested meeting is done.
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

from asrx.audio import SAMPLE_RATE, load_audio
from asrx.config import load_config
from asrx.data.ami import MeetingReference
from asrx.diarize import Turn
from asrx.evaluate.longform import (aggregate_segmentation, aggregate_text_metrics, normalize_timed_words,
                                    text_metrics, word_segmentation, words_in_uem)
from asrx.evaluate.speaker import aggregate_cpwer, aggregate_der, cp_wer, diarization_error, words_by_speaker
from asrx.output import result_to_json
from asrx.runs import RUNS_DIR, write_run_record
from asrx.text import main_normalization
from asrx.vad import FrameScores

log = logging.getLogger("eval_longform")
EXIT_TIME_BUDGET = 3


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="configs/en_ami.yaml")
    p.add_argument("--system", choices=["A", "B", "C"], required=True)
    p.add_argument("--model", default=None, help="Whisper checkpoint (default: model.base from the config)")
    p.add_argument("--meetings", nargs="+", default=None,
                   help="default: all long-form test meetings (Arabic: SADA test file ids, e.g. 6k_SBA_107_0)")
    p.add_argument("--batch-size", type=int, default=None, help="B/C batch size (default: decoding.batch_size)")
    p.add_argument("--device", default=None)
    p.add_argument("--tag", default="")
    p.add_argument("--whisperx-dir", type=Path, default=None, help="system C: run_whisperx.py output directory")
    p.add_argument("--no-diarize", action="store_true", help="system B without diarization (no HF token needed)")
    p.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    p.add_argument("--time-budget-h", type=float, default=None)
    p.add_argument("--deadline-unix", type=float, default=None,
                   help="stop between meetings after this wall-clock time (shared by a chain of runs)")
    p.add_argument("--rerun", action="store_true")
    p.add_argument("overrides", nargs="*", help="config overrides, e.g. cut_merge.merge_tau=15")
    return p.parse_args(argv)


def run_name(system: str, model_id: str, cfg, batch_size: int, n_meetings: int, n_all: int, tag: str,
             diarize: bool = True) -> str:
    name = f"longform_{system}_{model_id.rstrip('/').split('/')[-1]}"
    if system == "B":
        name += f"_tau{cfg.cut_merge.merge_tau:g}_bs{batch_size}"
        if cfg.vad.backend != "pyannote":
            name += f"_{cfg.vad.backend}"
        if not diarize:
            name += "_nodiar"
    elif system == "C":
        name += f"_bs{batch_size}"
    if n_meetings != n_all:
        name += f"_{n_meetings}mtg"
    return name + (f"_{tag}" if tag else "")


def find_record(runs_dir: Path, name: str) -> Path | None:
    found = sorted(runs_dir.glob(f"*_{name}.json"))
    return found[-1] if found else None


# ----------------------------------------------------------------------------- per-meeting decoding

def decode_meeting_b(pipe, audio, cache_dir: Path, mid: str) -> dict:
    """Run system B on one meeting, reusing / filling the VAD and diarization caches."""
    vad_dir = cache_dir / f"vad_{pipe.cfg.vad.backend}"
    diar_dir = cache_dir / f"diar_{pipe.cfg.diarize.model.split('/')[-1]}"
    vad_dir.mkdir(parents=True, exist_ok=True)
    diar_dir.mkdir(parents=True, exist_ok=True)
    vad_path, vad_meta = vad_dir / f"{mid}.npz", vad_dir / f"{mid}.json"
    diar_path = diar_dir / f"{mid}.json"

    vad_scores = FrameScores.load(vad_path) if vad_path.exists() else None
    diarization = None
    if pipe.diarize and diar_path.exists():
        diarization = [Turn(*t) for t in json.loads(diar_path.read_text())["turns"]]
    result = pipe.run(audio, vad_scores=vad_scores, diarization=diarization)

    original = {}
    if vad_scores is None:
        result["vad_scores"].save(vad_path)
        vad_meta.write_text(json.dumps({"seconds": result["timings"]["vad"], "model": pipe.vad.model_id}))
    else:
        original["vad"] = json.loads(vad_meta.read_text())["seconds"]
    if pipe.diarize:
        if diarization is None:
            diar_path.write_text(json.dumps({"turns": result["diarization"], "seconds": result["timings"]["diarize"]}))
        else:
            original["diarize"] = json.loads(diar_path.read_text())["seconds"]
    out = result_to_json(result)
    out["cached_stage_seconds"] = original
    return out


def decode_meeting_a(transcriber, audio) -> dict:
    t = time.perf_counter()
    out = transcriber.transcribe_longform(audio)
    _sync(transcriber.device)
    out["timings"] = {"transcribe": round(time.perf_counter() - t, 3)}
    out["words"], out["diarization"] = [], []
    return out


def read_json_gz(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def write_json_gz(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False)
    tmp.replace(path)  # never leave a half-written file that a resume would trust


def load_meeting_c(whisperx_dir: Path, mid: str) -> dict:
    path = whisperx_dir / f"{mid}.json.gz"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run scripts/run_whisperx.py first")
    return read_json_gz(path)


def _sync(device: str) -> None:
    import torch

    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


# ----------------------------------------------------------------------------- data

class LongformSet:
    """The long-form test recordings of one language: ids, references, scored regions and audio paths."""

    def __init__(self, cfg, meetings: list[str] | None) -> None:
        self.language = cfg.language
        lf = cfg.data.longform
        if self.language == "en":
            self.data_dir = Path(cfg.paths.data_dir) / "longform"
            self.all_ids = list(lf.meetings)
            self.ids = meetings or self.all_ids
            self.refs = {m: MeetingReference.from_dict(json.loads((self.data_dir / "refs" / f"{m}.json").read_text()))
                         for m in self.ids}
            self.uems: dict[str, list] = {}
            self.word_times = True
            self.dataset = {"corpus": "AMI", "split": "test", "meetings": len(self.ids),
                            "audio_stream": lf.audio_stream,
                            "annotations": f"AMI manual annotations v{lf.annotations_version}"}
            self._audio = lambda m: self.data_dir / "audio" / f"{m}.{lf.audio_stream}.wav"
        else:
            from asrx.data import sada

            root = Path(cfg.paths.data_dir)
            files = sada.longform_references(sada.read_split(root / "sada_meta", "test"), lf.get("files"))
            self.all_ids = sorted(files)
            self.ids = meetings or self.all_ids
            missing = set(self.ids) - set(files)
            if missing:
                raise ValueError(f"not SADA test recordings: {sorted(missing)}")
            self.refs = {m: files[m].reference for m in self.ids}
            self.uems = {m: files[m].uem for m in self.ids}
            self.word_times = False
            scored = sum(e - s for m in self.ids for s, e in self.uems[m])
            self.dataset = {"corpus": "SADA 2022 (sdaiancai/sada2022 v23)", "split": "test", "meetings": len(self.ids),
                            "audio_hours": round(sum(self.refs[m].duration for m in self.ids) / 3600, 3),
                            "scored_hours": round(scored / 3600, 3),
                            "excluded_flagged_hours": round(sum(files[m].excluded_s for m in self.ids) / 3600, 3),
                            "scoring": "inside transcribed regions (UEM); no word-timing P/R"}
            self._audio = lambda m: root / "sada_wav" / files[m].path

    def audio_path(self, mid: str) -> Path:
        return self._audio(mid)


# ----------------------------------------------------------------------------- scoring

def score_meeting(ref: MeetingReference, hyp: dict, collar: float, ngram: int, normalizations=("standard", "verbatim"),
                  language: str = "en", uem: list | None = None, word_times: bool = True) -> dict:
    """Metrics for one recording. With ``uem``, only hypothesis words (system A: segments) whose midpoint lies in
    the scored intervals count, and DER is computed over those intervals."""
    head = main_normalization(language)
    words = hyp.get("words", [])
    hyp_text = hyp["text"]
    if uem is not None:
        if words:
            words = words_in_uem(words, uem)
            hyp_text = " ".join(w["word"] for w in words)
        else:  # system A: timed segments only
            segs = [{"word": x["text"], "start": x["start"], "end": x["end"]} for x in hyp.get("segments", [])]
            hyp_text = " ".join(x["word"] for x in words_in_uem(segs, uem))
    out = {"duration": ref.duration,
           "text": {n: text_metrics(ref.transcript(), hyp_text, n, ngram, language) for n in normalizations},
           "processing_s": sum(hyp["timings"].values()),
           "processing_s_full": sum(hyp["timings"].values()) + sum(hyp.get("cached_stage_seconds", {}).values()),
           "timings": hyp["timings"]}
    if uem is not None:
        out["scored_s"] = sum(e - s for s, e in uem)
    timed = [(w["word"], w["start"], w["end"]) for w in words
             if w.get("start") is not None and w.get("end") is not None]
    if timed and word_times:
        ref_words = normalize_timed_words(((w.text, w.start, w.end) for w in ref.words), head, language)
        out["segmentation"] = word_segmentation(normalize_timed_words(timed, head, language), ref_words, collar)
    if timed:
        out["words_without_times"] = len(words) - len(timed)
    if hyp.get("diarization"):
        out["der"] = diarization_error(ref.turns(), [tuple(t) for t in hyp["diarization"]], ref.duration, uem=uem)
    if words and any(w.get("speaker") for w in words):
        out["cpwer"] = cp_wer(ref.speaker_transcripts(), words_by_speaker(words), head, language)
    if "chunks" in hyp:
        durs = [c["end"] - c["start"] for c in hyp["chunks"]]
        out["chunks"] = {"n": len(durs), "mean_s": sum(durs) / max(len(durs), 1), "max_s": max(durs, default=0.0),
                         "covered_s": sum(durs)}
    return out


def aggregate(per_meeting: dict[str, dict], ngram: int, normalizations=("standard", "verbatim")) -> dict:
    audio_s = sum(m["duration"] for m in per_meeting.values())
    metrics = {n: aggregate_text_metrics({k: m["text"][n] for k, m in per_meeting.items()}, ngram)
               for n in normalizations}
    metrics["audio_hours"] = audio_s / 3600
    metrics["rtf"] = sum(m["processing_s"] for m in per_meeting.values()) / audio_s
    metrics["rtf_full"] = sum(m["processing_s_full"] for m in per_meeting.values()) / audio_s
    stages: dict[str, float] = {}
    for m in per_meeting.values():
        for k, v in m["timings"].items():
            stages[k] = stages.get(k, 0.0) + v
    metrics["stage_rtf"] = {k: v / audio_s for k, v in stages.items()}
    for key, agg in (("segmentation", aggregate_segmentation), ("der", aggregate_der), ("cpwer", aggregate_cpwer)):
        if all(key in m for m in per_meeting.values()):
            metrics[key] = agg({k: m[key] for k, m in per_meeting.items()})
    if all("chunks" in m for m in per_meeting.values()):
        n = sum(m["chunks"]["n"] for m in per_meeting.values())
        metrics["chunks"] = {"n": n, "mean_s": sum(m["chunks"]["covered_s"] for m in per_meeting.values()) / n,
                             "max_s": max(m["chunks"]["max_s"] for m in per_meeting.values())}
    return metrics


# ----------------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = parse_args(argv)
    t_start = time.monotonic()
    deadline = t_start + args.time_budget_h * 3600 if args.time_budget_h else None
    if args.deadline_unix:
        remaining = args.deadline_unix - time.time()
        deadline = min(deadline or float("inf"), t_start + remaining)
    cfg = load_config(args.config, args.overrides)
    lf = cfg.data.longform
    data = LongformSet(cfg, args.meetings)
    all_meetings, meetings = data.all_ids, data.ids
    normalizations = list(cfg.text.normalizations)
    model_id = args.model or cfg.model.base
    batch_size = int(args.batch_size or cfg.decoding.batch_size)
    diarize = not args.no_diarize and bool(cfg.diarize.enabled)
    name = run_name(args.system, model_id, cfg, batch_size, len(meetings), len(all_meetings), args.tag, diarize)
    if not args.rerun and (rec := find_record(args.runs_dir, name)):
        log.info("%s: run record exists (%s), skipping", name, rec.name)
        return 0
    out_dir = args.runs_dir / "longform" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    refs = data.refs

    todo = [m for m in meetings if args.rerun or not (out_dir / f"{m}.json.gz").exists()]
    log.info("%s: %d/%d meetings to decode", name, len(todo), len(meetings))
    settings: dict = {"system": args.system, "model_id": model_id, "batch_size": batch_size}
    if todo and args.system in ("A", "B"):
        token = (os.environ.get("HF_TOKEN") or "").strip() or None
        if args.system == "B":
            from asrx.pipeline import WhisperXPipeline

            pipe = WhisperXPipeline(cfg, model_id=model_id, device=args.device, token=token,
                                    batch_size=batch_size, diarize=diarize)
            cache_dir = args.runs_dir / "longform" / "cache"
            need_vad = any(not (cache_dir / f"vad_{cfg.vad.backend}" / f"{m}.npz").exists() for m in todo)
            need_diar = diarize and any(
                not (cache_dir / f"diar_{cfg.diarize.model.split('/')[-1]}" / f"{m}.json").exists() for m in todo)
            _ = pipe.transcriber, pipe.aligner  # load models before timing
            if need_vad:
                _ = pipe.vad
            if need_diar:
                _ = pipe.diarizer
        else:
            from asrx.transcribe import WhisperTranscriber

            transcriber = WhisperTranscriber(model_id, language=cfg.language, task=cfg.task, device=args.device)
            # system A keeps transformers' own temperature fallback (LONGFORM_KWARGS); no extra loop guard

    for mid in meetings:
        path = out_dir / f"{mid}.json.gz"
        if mid not in todo:
            continue
        if deadline and time.monotonic() > deadline:
            log.info("time budget reached before %s; rerun to continue", mid)
            return EXIT_TIME_BUDGET
        if args.system == "C":
            hyp = load_meeting_c(args.whisperx_dir, mid)
        else:
            audio = load_audio(data.audio_path(mid))
            hyp = decode_meeting_b(pipe, audio, cache_dir, mid) if args.system == "B" else decode_meeting_a(transcriber, audio)
            hyp["meeting_id"], hyp["duration"] = mid, len(audio) / SAMPLE_RATE
        write_json_gz(path, hyp)
        log.info("%s %s: %.0f s audio, %.1f s processing", name, mid, hyp["duration"], sum(hyp["timings"].values()))

    per_meeting = {}
    for mid in meetings:
        hyp = read_json_gz(out_dir / f"{mid}.json.gz")
        settings.update(hyp.get("settings", {}))
        per_meeting[mid] = score_meeting(refs[mid], hyp, float(cfg.evaluate.segmentation_collar_s),
                                         int(cfg.evaluate.duplicate_ngram), normalizations, cfg.language,
                                         data.uems.get(mid), data.word_times)
    metrics = aggregate(per_meeting, int(cfg.evaluate.duplicate_ngram), normalizations)
    if data.uems:
        metrics["scored_hours"] = sum(m["scored_s"] for m in per_meeting.values()) / 3600
    metrics["per_meeting"] = per_meeting
    s = metrics[main_normalization(cfg.language)]
    log.info("%s: WER %.4f | IER %.4f | 5-dup %d | RTF %.4f", name, s["wer"], s["ier"], s["repeated_5grams"], metrics["rtf"])
    rec = write_run_record(
        name,
        config={**settings, "meetings": meetings, "audio_stream": lf.get("audio_stream"), "device": args.device,
                "vad": cfg.vad.to_dict(), "cut_merge": cfg.cut_merge.to_dict(), "decoding": cfg.decoding.to_dict(),
                "align": cfg.align.to_dict(), "diarize": {**cfg.diarize.to_dict(), "enabled": diarize},
                "collar_s": cfg.evaluate.segmentation_collar_s, "config_file": args.config,
                "overrides": args.overrides},
        model_id=model_id,
        dataset=data.dataset,
        metrics=metrics,
        runtime_s=time.monotonic() - t_start,
        extra={"hypotheses": f"longform/{name}/", "whisperx_dir": str(args.whisperx_dir) if args.whisperx_dir else None},
        runs_dir=args.runs_dir,
    )
    log.info("-> %s", rec.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
