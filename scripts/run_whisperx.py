"""Reference system C: the official ``whisperx`` package on the long-form test meetings.

Runs in its own virtual environment (``whisperx`` pins an older torch than ours), so this script imports
nothing from ``asrx``. It writes one ``<meeting>.json.gz`` per meeting; ``scripts/eval_longform.py --system C`` scores them.

Settings are matched to our pipeline where whisperx allows it: the same Whisper weights (converted to
CTranslate2 by ``scripts/export_ct2.py``), greedy decoding (beam 1), no previous-text conditioning,
the paper's VAD onset/offset (0.767/0.377), 30 s chunks, batch 16, the same alignment model
(WAV2VEC2_ASR_BASE_960H, whisperx's default for English) and the same diarization model.
Differences that remain (whisperx's choice): its VAD model is its own bundled pyannote segmentation
checkpoint, its min. on/off durations are fixed at 0.1 s, and the temperature fallback options stay at
their defaults.

    HF_TOKEN=... /path/to/wx-venv/bin/python scripts/run_whisperx.py \\
        --model ct2/whisper-small --audio-dir data/en/longform/audio --out-dir reports/runs/whisperx/<name>
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True, help="CTranslate2 model directory (or a faster-whisper model name)")
    p.add_argument("--audio-dir", type=Path, required=True)
    p.add_argument("--audio-stream", default="Mix-Headset")
    p.add_argument("--meetings", nargs="+", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="cuda")
    p.add_argument("--compute-type", default="float16")
    p.add_argument("--onset", type=float, default=0.767)
    p.add_argument("--offset", type=float, default=0.377)
    p.add_argument("--chunk-size", type=int, default=30)
    p.add_argument("--diarize-model", default="pyannote/speaker-diarization-3.1")
    p.add_argument("--deadline-unix", type=float, default=None, help="stop between meetings after this time")
    p.add_argument("--no-diarize", action="store_true", help="skip diarization (local smoke test without a token)")
    p.add_argument("--nltk-dir", type=Path, default=Path(tempfile.gettempdir()) / f"asrx_nltk_{os.getuid()}",
                   help="private directory for the NLTK sentence splitter whisperx's alignment needs")
    return p.parse_args()


def sync(device: str) -> None:
    import torch

    if device.startswith("cuda"):
        torch.cuda.synchronize()


def load_wav(path: Path, whisperx) -> "np.ndarray":
    """16 kHz mono float32; soundfile when available (no ffmpeg needed), else whisperx's ffmpeg loader."""
    try:
        import soundfile as sf
    except ImportError:
        return whisperx.load_audio(str(path))
    audio, sr = sf.read(str(path), dtype="float32")
    if sr != 16000 or audio.ndim != 1:
        return whisperx.load_audio(str(path))
    return audio


def ensure_punkt(directory: Path) -> None:
    """Put NLTK's punkt_tab (used by whisperx.align) in a private directory and search it first.

    Recent NLTK refuses data directories that other accounts can write to, so a shared or
    group-writable ``~/nltk_data`` may be rejected; a 0700 directory of our own always works.
    """
    import nltk

    old = os.umask(0o077)
    try:
        directory.mkdir(parents=True, exist_ok=True)
        os.chmod(directory, 0o700)
        nltk.data.path.insert(0, str(directory))
        try:
            nltk.data.find("tokenizers/punkt_tab/english/")
        except LookupError:
            nltk.download("punkt_tab", download_dir=str(directory), quiet=True)
    finally:
        os.umask(old)


def main() -> int:
    args = parse_args()
    # A Jupyter kernel exports MPLBACKEND=module://matplotlib_inline.backend_inline; this venv has no
    # matplotlib_inline, so matplotlib (imported by pyannote inside whisperx) refuses to load. Force a
    # non-interactive backend: nothing is plotted here.
    os.environ["MPLBACKEND"] = "Agg"
    import whisperx
    from whisperx.diarize import DiarizationPipeline

    token = os.environ.get("HF_TOKEN")
    if not token and not args.no_diarize:
        print(f"HF_TOKEN is not set; {args.diarize_model} is gated. Accept the conditions at "
              f"https://huggingface.co/{args.diarize_model} and set the token.", file=sys.stderr)
        return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ensure_punkt(args.nltk_dir)
    options = {"beam_size": 1, "best_of": 1, "condition_on_previous_text": False}
    vad_options = {"chunk_size": args.chunk_size, "vad_onset": args.onset, "vad_offset": args.offset}
    model = whisperx.load_model(args.model, args.device, compute_type=args.compute_type, language="en",
                                asr_options=options, vad_method="pyannote", vad_options=vad_options)
    align_model, metadata = whisperx.load_align_model("en", args.device)
    try:
        diarizer = None if args.no_diarize else DiarizationPipeline(
            model_name=args.diarize_model, token=token, device=args.device)
    except Exception as exc:
        print(f"Could not load {args.diarize_model}: accept the conditions at "
              f"https://huggingface.co/{args.diarize_model} with the token's account. ({type(exc).__name__})",
              file=sys.stderr)
        return 1

    settings = {"whisperx_version": version("whisperx"), "model": args.model, "batch_size": args.batch_size,
                "compute_type": args.compute_type, "asr_options": options, "vad_options": vad_options,
                "align_model": metadata.get("type", "") + ":" + str(metadata.get("language", "en")),
                "diarize_model": None if args.no_diarize else args.diarize_model}
    for mid in args.meetings:
        out_path = args.out_dir / f"{mid}.json.gz"
        if out_path.exists():
            print(f"{mid}: done already", flush=True)
            continue
        if args.deadline_unix and time.time() > args.deadline_unix:
            print(f"time budget reached before {mid}; rerun to continue", flush=True)
            return 3
        audio = load_wav(args.audio_dir / f"{mid}.{args.audio_stream}.wav", whisperx)
        timings = {}

        sync(args.device); t = time.perf_counter()
        result = model.transcribe(audio, batch_size=args.batch_size, language="en", chunk_size=args.chunk_size)
        sync(args.device); timings["transcribe"] = time.perf_counter() - t  # includes whisperx's VAD

        t = time.perf_counter()
        aligned = whisperx.align(result["segments"], align_model, metadata, audio, args.device,
                                 return_char_alignments=False)
        sync(args.device); timings["align"] = time.perf_counter() - t

        final, diarization = aligned, []
        if diarizer is not None:
            t = time.perf_counter()
            diar_df = diarizer(audio)
            sync(args.device); timings["diarize"] = time.perf_counter() - t

            t = time.perf_counter()
            final = whisperx.assign_word_speakers(diar_df, aligned)
            timings["assign"] = time.perf_counter() - t
            diarization = [[float(r.start), float(r.end), str(r.speaker)] for r in diar_df.itertuples()]

        words = [{"word": w["word"], "start": w.get("start"), "end": w.get("end"), "score": w.get("score"),
                  "speaker": w.get("speaker")} for seg in final["segments"] for w in seg.get("words", [])]
        out = {
            "meeting_id": mid,
            "duration": len(audio) / 16000,
            "text": " ".join(s["text"].strip() for s in result["segments"]),
            "segments": [{"start": s["start"], "end": s["end"], "text": s["text"].strip()} for s in result["segments"]],
            "words": words,
            "diarization": diarization,
            "timings": {k: round(v, 3) for k, v in timings.items()},
            "settings": settings,
        }
        tmp = out_path.with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False)
        tmp.replace(out_path)
        print(f"{mid}: {len(words)} words, {sum(timings.values()):.1f} s for {out['duration']:.0f} s of audio", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
