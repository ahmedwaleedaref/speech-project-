"""Minimal HTTP API around the asrx WhisperX pipeline (app/server.py).

Run from the repo root:
    uvicorn app.server:app --host 0.0.0.0 --port 8000 --workers 1

Jobs run one at a time on the GPU in a single background worker thread; clients
submit audio, receive a job id, and poll ``GET /v1/jobs/{job_id}``.

Environment variables:
  HF_TOKEN              Hugging Face read token (gated pyannote + private repos).
  ALLOWED_ORIGINS       comma-separated exact CORS origins (no trailing slash).
  ALLOWED_ORIGIN_REGEX  optional regex for CORS origins (e.g. Cloudflare Pages previews).
  MAX_UPLOAD_MB         maximum upload size in MB (default 95, under Cloudflare's 100 MB cap).
  MAX_DURATION_S        maximum audio duration in seconds (default 3600).
  JOB_TTL_S             seconds to retain finished jobs in memory (default 3600).
  MAX_FINISHED_JOBS     maximum finished jobs retained in memory (default 20).
  ASRX_OVERRIDES        optional config overrides for every language, ';'-separated.
  PRELOAD               comma-separated languages to preload at startup (default "en").
  FRONTEND_DIST         optional path to built static frontend (default "frontend/dist").
"""

from __future__ import annotations

import json
import math
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from asrx.audio import SAMPLE_RATE, load_audio
from asrx.config import load_config
from asrx.output import result_to_json, to_lines, to_srt
from asrx.pipeline import WhisperXPipeline

REPO_ROOT = Path(__file__).resolve().parents[1]
# Language routing: the only place that maps a language to its config. The ASR model is
# `model.hub_repo` in that file; a language whose hub_repo is null is "not_published" (501).
LANGUAGE_CONFIGS = {"en": "configs/en_ami.yaml", "ar": "configs/ar_sada.yaml"}

MAX_UPLOAD_MB = float(os.environ.get("MAX_UPLOAD_MB", 95))
MAX_DURATION_S = float(os.environ.get("MAX_DURATION_S", 3600))
MIN_DURATION_S = 0.5
JOB_TTL_S = float(os.environ.get("JOB_TTL_S", 3600))
MAX_FINISHED_JOBS = int(os.environ.get("MAX_FINISHED_JOBS", 20))
UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming chunks

OVERRIDES = [o for o in os.environ.get("ASRX_OVERRIDES", "").split(";") if o.strip()]

_configs = {lang: load_config(REPO_ROOT / path, OVERRIDES) for lang, path in LANGUAGE_CONFIGS.items()}
_pipelines: dict[str, WhisperXPipeline] = {}
_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()
_queue: "queue.Queue[Any]" = queue.Queue()
_STOP = object()
_worker_thread: threading.Thread | None = None
_worker_lock = threading.Lock()


class AudioDecodeError(Exception):
    """Raised when an uploaded file cannot be probed or decoded as audio."""


def _clean_number(value: float) -> int | float:
    return int(value) if float(value).is_integer() else value


def _unlink_quietly(path: Path | None) -> None:
    if path is None:
        return
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def asr_model(lang: str) -> str | None:
    return _configs[lang]["model"].get("hub_repo")


def pipeline_for(lang: str) -> WhisperXPipeline:
    if lang not in _pipelines:
        p = WhisperXPipeline(_configs[lang], model_id=asr_model(lang), token=os.environ.get("HF_TOKEN"))
        p.load_models()
        _pipelines[lang] = p
    return _pipelines[lang]


def _probe_with_ffprobe(path: Path) -> tuple[bool, float | None]:
    """Return ``(has_audio_stream, duration_s_or_none)`` via ffprobe, or raise AudioDecodeError."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return False, None
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v", "error",
                "-select_streams", "a:0",
                "-show_entries", "stream=duration:format=duration",
                "-of", "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except Exception as exc:
        raise AudioDecodeError(f"ffprobe failed: {type(exc).__name__}") from exc

    if proc.returncode != 0:
        raise AudioDecodeError("ffprobe rejected the file")

    try:
        meta = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise AudioDecodeError("ffprobe returned invalid JSON") from exc

    streams = meta.get("streams") or []
    if not streams:
        raise AudioDecodeError("no audio stream found")

    for raw in ((meta.get("format") or {}).get("duration"), streams[0].get("duration")):
        if raw is None:
            continue
        try:
            dur = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(dur) and dur > 0:
            return True, dur
    return True, None


def _probe_audio(path: Path) -> tuple[float, np.ndarray | None]:
    """Verify decodability and obtain duration without decoding when headers provide it.

    Returns ``(duration_s, predecoded_audio_or_none)``. When ``predecoded_audio`` is ``None``,
    the worker thread decodes ``path`` with ``load_audio`` and removes the temp file afterwards.
    """
    if shutil.which("ffprobe"):
        has_stream, dur = _probe_with_ffprobe(path)
        if has_stream and dur is not None:
            return dur, None
        # Valid audio stream whose container lacks duration metadata (e.g. streaming WebM)
        try:
            audio = load_audio(path)
        except Exception as exc:
            raise AudioDecodeError(type(exc).__name__) from exc
        return len(audio) / SAMPLE_RATE, audio

    # Fallback when ffprobe is not installed: fast header probe via soundfile (WAV/FLAC/OGG)
    try:
        info = sf.info(str(path))
        if info.samplerate > 0 and info.frames > 0:
            return float(info.frames) / float(info.samplerate), None
    except Exception:
        pass

    # Final fallback: decode directly off the event loop
    try:
        audio = load_audio(path)
    except Exception as exc:
        raise AudioDecodeError(type(exc).__name__) from exc
    return len(audio) / SAMPLE_RATE, audio


def _evict_finished_jobs(now: float | None = None) -> None:
    """Keep finished jobs for at most JOB_TTL_S seconds and at most MAX_FINISHED_JOBS entries."""
    now = time.time() if now is None else now
    with _jobs_lock:
        finished: list[tuple[float, str]] = []
        expired: list[str] = []
        for jid, job in _jobs.items():
            if job.get("status") not in ("done", "error"):
                continue
            fin = job.get("finished_at")
            if fin is None:
                continue
            if now - fin > JOB_TTL_S:
                expired.append(jid)
            else:
                finished.append((fin, jid))

        for jid in expired:
            _jobs.pop(jid, None)

        if len(finished) > MAX_FINISHED_JOBS:
            finished.sort(key=lambda item: item[0])
            for _, jid in finished[: len(finished) - MAX_FINISHED_JOBS]:
                _jobs.pop(jid, None)


def _clear_cuda_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _worker() -> None:
    while True:
        item = _queue.get()
        if item is _STOP:
            break

        job_id = item
        with _jobs_lock:
            job = _jobs.get(job_id)
            if job is None:
                continue
            job["status"] = "running"
            job["started_at"] = time.time()
            job["stage"] = None
            job["stages_done"] = []
            audio = job.pop("_audio", None)
            audio_path: Path | None = job.pop("_audio_path", None)

        def on_stage(name: str) -> None:
            with _jobs_lock:
                prev = job["stage"]
                if prev is not None and prev not in job["stages_done"]:
                    job["stages_done"] = [*job["stages_done"], prev]
                job["stage"] = name

        try:
            if audio is None:
                if audio_path is None:
                    raise RuntimeError("missing audio payload for job")
                audio = load_audio(audio_path)
            _unlink_quietly(audio_path)
            audio_path = None

            decoded_duration = len(audio) / SAMPLE_RATE
            if decoded_duration > MAX_DURATION_S:
                raise ValueError(f"audio is {decoded_duration:.0f} s long; the limit is {MAX_DURATION_S:g} s")
            if decoded_duration < MIN_DURATION_S:
                raise ValueError(f"audio is shorter than {MIN_DURATION_S:g} s")

            pipe = pipeline_for(job["language"])
            pipe.diarize = job["diarize"] and bool(_configs[job["language"]]["diarize"]["enabled"])
            raw = pipe.run(audio, on_stage=on_stage)
            result = result_to_json(raw)

            payload = {
                "language": job["language"],
                "duration_s": round(result["duration"], 3),
                "text": result["text"],
                "turns": result["turns"],
                "words": result["words"],
                "srt": to_srt(result),
                "lines": to_lines(result),
                "timings_s": result["timings"],
                "model_id": result["settings"]["model_id"],
            }
            with _jobs_lock:
                if job["stage"] is not None and job["stage"] not in job["stages_done"]:
                    job["stages_done"] = [*job["stages_done"], job["stage"]]
                job["stage"] = None
                job["duration_s"] = payload["duration_s"]
                job["result"] = payload
                job["status"] = "done"
        except Exception as exc:  # keep job["stage"] on the stage that failed; keep worker alive
            with _jobs_lock:
                job["status"] = "error"
                job["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            _unlink_quietly(audio_path)
            audio = None
            _clear_cuda_cache()
            with _jobs_lock:
                job["finished_at"] = time.time()
            _evict_finished_jobs()


def _start_worker() -> None:
    global _worker_thread
    with _worker_lock:
        if _worker_thread is None or not _worker_thread.is_alive():
            _worker_thread = threading.Thread(target=_worker, name="asrx-worker", daemon=True)
            _worker_thread.start()


def _stop_worker() -> None:
    global _worker_thread
    with _worker_lock:
        thread = _worker_thread
        if thread is not None and thread.is_alive():
            _queue.put(_STOP)
            thread.join(timeout=2.0)
        _worker_thread = None
    # Remove any temp files for jobs that were still queued at shutdown
    with _jobs_lock:
        for job in _jobs.values():
            _unlink_quietly(job.pop("_audio_path", None))
            job.pop("_audio", None)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _start_worker()
    preload_env = os.environ.get("PRELOAD", "en")
    for lang in [x.strip() for x in preload_env.split(",") if x.strip()]:
        if lang in _configs and asr_model(lang):
            # One language failing to load (a download hiccup, say) must not take the others down: its first job
            # tries again and reports the error on that job.
            try:
                pipeline_for(lang)
            except Exception as exc:  # noqa: BLE001
                print(f"PRELOAD: could not load '{lang}' ({type(exc).__name__}: {exc}); it will load on first use.",
                      flush=True)
    try:
        yield
    finally:
        _stop_worker()


def create_app(
    *,
    allowed_origins: list[str] | None = None,
    allowed_origin_regex: str | None = None,
    frontend_dist: Path | None = None,
) -> FastAPI:
    application = FastAPI(title="asrx API", version="0.1.0", lifespan=lifespan)

    if allowed_origins is None:
        allowed_origins = [
            o.strip().rstrip("/")
            for o in os.environ.get("ALLOWED_ORIGINS", "").split(",")
            if o.strip()
        ]
    if allowed_origin_regex is None:
        allowed_origin_regex = os.environ.get("ALLOWED_ORIGIN_REGEX", "").strip() or None

    application.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_origin_regex=allowed_origin_regex,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept", "ngrok-skip-browser-warning"],
    )

    @application.get("/health")
    def health() -> dict[str, Any]:
        import torch

        cuda = torch.cuda.is_available()
        return {
            "status": "ok",
            "cuda": cuda,
            "gpu": torch.cuda.get_device_name(0) if cuda else None,
            "languages": {
                lang: (
                    {"status": "ready" if lang in _pipelines else "available", "asr_model": asr_model(lang)}
                    if asr_model(lang)
                    else {"status": "not_published", "asr_model": None}
                )
                for lang in LANGUAGE_CONFIGS
            },
            "limits": {
                "max_upload_mb": _clean_number(MAX_UPLOAD_MB),
                "max_duration_s": _clean_number(MAX_DURATION_S),
            },
            "queue_length": _queue.qsize(),
        }

    @application.post("/v1/transcribe", status_code=202)
    async def transcribe(
        file: UploadFile = File(...),
        language: str = Form("en"),
        diarize: bool = Form(True),
    ) -> dict[str, Any]:
        if language not in LANGUAGE_CONFIGS:
            raise HTTPException(400, f"language must be one of {sorted(LANGUAGE_CONFIGS)}, got '{language}'")
        if not asr_model(language):
            raise HTTPException(
                501,
                f"The '{language}' models are not published yet; only "
                f"{[l for l in LANGUAGE_CONFIGS if asr_model(l)]} can be transcribed for now.",
            )

        suffix = Path(file.filename or "audio").suffix
        max_bytes = int(MAX_UPLOAD_MB * 1_000_000)
        tmp_path: Path | None = None
        handed_off = False

        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp_path = Path(tmp.name)
                total_bytes = 0
                while True:
                    chunk = await file.read(UPLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise HTTPException(413, f"file is larger than {MAX_UPLOAD_MB:g} MB")
                    await run_in_threadpool(tmp.write, chunk)

            if total_bytes == 0:
                raise HTTPException(422, "uploaded file is empty")

            try:
                duration, predecoded = await run_in_threadpool(_probe_audio, tmp_path)
            except AudioDecodeError as exc:
                raise HTTPException(415, f"could not decode the audio file: {exc}") from exc

            if duration > MAX_DURATION_S:
                raise HTTPException(413, f"audio is {duration:.0f} s long; the limit is {MAX_DURATION_S:g} s")
            if duration < MIN_DURATION_S:
                raise HTTPException(422, f"audio is shorter than {MIN_DURATION_S:g} s")

            if predecoded is not None:
                _unlink_quietly(tmp_path)
                tmp_path = None

            job_id = uuid.uuid4().hex
            rounded_duration = round(duration, 3)
            job: dict[str, Any] = {
                "job_id": job_id,
                "status": "queued",
                "stage": None,
                "stages_done": [],
                "language": language,
                "diarize": diarize,
                "duration_s": rounded_duration,
                "created_at": time.time(),
                "_audio": predecoded,
                "_audio_path": tmp_path,
            }
            with _jobs_lock:
                _jobs[job_id] = job
            _queue.put(job_id)
            handed_off = True
            return {"job_id": job_id, "status": "queued", "duration_s": rounded_duration}
        finally:
            await file.close()
            if not handed_off:
                _unlink_quietly(tmp_path)

    @application.get("/v1/jobs/{job_id}")
    def job_status(job_id: str) -> dict[str, Any]:
        _evict_finished_jobs()
        with _jobs_lock:
            job = _jobs.get(job_id)
            if job is None:
                raise HTTPException(404, "unknown job id (jobs are kept in memory and lost when the server restarts)")
            return {k: v for k, v in job.items() if not k.startswith("_")}

    # D6: optional single-link dev mode — mount built frontend last so API routes always win.
    if frontend_dist is None:
        dist_env = os.environ.get("FRONTEND_DIST", "").strip()
        frontend_dist = Path(dist_env) if dist_env else (REPO_ROOT / "frontend" / "dist")
    if frontend_dist.is_dir():
        application.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")

    return application


app = create_app()
