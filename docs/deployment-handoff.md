# Deployment handoff: asrx speech API (Colab backend + Cloudflare frontend)

> Received from the backend teammate's agent on 2026-12-21, written from commit `65ca481` (branch `main`), which is
> **not pushed**: `origin/main` ends at `1ddb982`. Kept here verbatim in substance so the server in Appendix A can be
> added to the repo exactly as tested. The agreed changes on top of it are in `docs/deployment-plan.md` (§4).

Short version:

- The English pipeline works.
- There is no API server and no frontend in the repo yet. You add the server (complete code in Appendix A; it was run
  locally against the real English model).
- Arabic is published (`WalledExodia1/whisper-small-sada-ar`) and served beside English.

## 1. Overview

`asrx` (`src/asrx/`) is our implementation of the WhisperX pipeline:

```
audio (any format → 16 kHz mono)
  → VAD (pyannote/segmentation-3.0)            speech regions
  → Cut & Merge                                 ≤ 30 s chunks
  → Whisper (batched, greedy)                   text per chunk     ← the fine-tuned model (en)
  → wav2vec2 CTC forced alignment              word start/end times
  → speaker diarization (pyannote 3.1)          who spoke when
  → word → speaker assignment                   turns: "SPEAKER_00 [12.40–15.10]: text"
```

Entry point: `asrx.pipeline.WhisperXPipeline(cfg, model_id=..., token=...).run(audio)`, with
`asrx.audio.load_audio(path)` for decoding and `asrx.output.to_srt` / `to_lines` for formats.

Architecture: browser → frontend on Cloudflare Pages (static) → `fetch(API_BASE_URL/v1/...)` → Cloudflare tunnel
(`*.trycloudflare.com` or a named hostname) → Colab GPU runtime running `uvicorn app.server:app` on
`http://localhost:8000`. Models download from the Hugging Face Hub (and the English aligner from download.pytorch.org)
on first start. The frontend calls the API directly, so the backend must send CORS headers for the frontend's origin.

Measured speed: on a Kaggle T4 the full English pipeline ran at 0.064 × real time (about 3.8 min per hour of audio);
diarization is 0.049 of that (`reports/runs/20261220T041257Z_longform_B_whisper-small_tau30_bs16.json`, zero-shot
whisper-small, same size and architecture as the fine-tuned model).

## 2. Prerequisites

| Account | Needed for | What to create |
|---|---|---|
| GitHub | Colab clones the repo | Nothing while the repo is public. If it becomes private, Colab needs a GitHub token. |
| Hugging Face | Gated pyannote models | An account and a **read** token. |
| Google Colab | GPU backend | Any account; free tier gives a T4 when available. |
| Cloudflare | Frontend hosting, tunnel | A free account; a domain only for a stable named tunnel (§9). |
| ngrok (fallback) | Tunnel if cloudflared fails | An account and authtoken. |

Accept the conditions, with the token's account, on:
`pyannote/segmentation-3.0`, `pyannote/speaker-diarization-3.1` and `pyannote/speaker-diarization-community-1`
(pyannote.audio 4 loads community-1's PLDA for every pipeline; commit 742733d). `python scripts/check_hf_access.py`
checks all three without downloading.

Tokens live in Colab Secrets only (`HF_TOKEN`, optional `TUNNEL_TOKEN`, `NGROK_AUTHTOKEN`). Never in a cell, file or
the repo. GPU runtime: T4 (free) or L4 (Pro); not CPU.

## 3. Model inventory

English (in use):

| Stage | Model | Revision (2026-12-21) | Gated | Size | Licence |
|---|---|---|---|---|---|
| ASR | `WalledExodia1/whisper-small-ami-en` | c8699320bf83c756ba9ee6b482128e948ff861c5 | No | 967 MB | apache-2.0 |
| VAD | `pyannote/segmentation-3.0` | e66f3d3b9eb0873085418a7b813d3b369bf160bb | Yes | 6 MB | MIT |
| Alignment | torchaudio `WAV2VEC2_ASR_BASE_960H` | torchaudio 2.11.1 | No | 378 MB | to check |
| Diarization | `pyannote/speaker-diarization-3.1` | 84fd25912480287da0247647c3d2b4853cb3ee5d | Yes | 11 MB | MIT |
| Diarization dep. | `pyannote/speaker-diarization-community-1` | 3533c8cf8e369892e6b79ff1bf80f7b0286a54ee | Yes | 34 MB | CC-BY-4.0 |
| Speaker embedding | `pyannote/wespeaker-voxceleb-resnet34-LM` | 837717ddb9ff5507820346191109dc79c958d614 | No | 27 MB | CC-BY-4.0 |

The fine-tuned model: 10.1 % WER vs 19.7 % zero-shot on AMI IHM test segments.

Arabic (published): ASR `WalledExodia1/whisper-small-sada-ar` (public on HF; training data CC BY-NC-SA 4.0, so
non-commercial); alignment `jonatasgrosman/wav2vec2-large-xlsr-53-arabic` (Hugging Face `Wav2Vec2ForCTC` in
`CTCAligner`); VAD and diarization as English. A language whose `hub_repo` is null still answers 501.

## 4. Colab setup (cells)

1. UI: Runtime → T4/L4 GPU; Secrets → `HF_TOKEN` with notebook access.
2. Settings: `REPO_URL`, `BRANCH`, `ALLOWED_ORIGINS`, `PORT = 8000`.
3. GPU check and clone (`git clone --depth 1 -b BRANCH`; `git pull --ff-only` if present).
4. Install, keeping Colab's PyTorch:
   ```
   !grep -vE '^(#|torch==|torchaudio==|torchvision==|torchcodec==|triton==|nvidia-|cuda-|setuptools==|pip==|wheel==)' requirements.txt > /tmp/req-colab.txt
   !pip list --format=freeze 2>/dev/null | grep -E '^(torch|torchaudio|torchvision)==' > /tmp/colab-torch.txt
   !pip install -q -r /tmp/req-colab.txt -c /tmp/colab-torch.txt
   !pip install -q -e . --no-deps
   ```
5. `os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN").strip()`, then `!python scripts/check_hf_access.py`.
6. Pre-download the English models in a subprocess with `MPLBACKEND=Agg` (editable install isn't importable in an
   already-running kernel; commit b3353d4; matplotlib backend fix, commit 3080227).
7. Start `uvicorn app.server:app --host 0.0.0.0 --port 8000` with `Popen`, env `MPLBACKEND=Agg`,
   `ALLOWED_ORIGINS`, `PYTHONUNBUFFERED=1`, logging to `/content/server.log`; poll `/health`.
8. Quick tunnel: download `cloudflared-linux-amd64` from the GitHub releases, run
   `cloudflared tunnel --url http://localhost:8000`, read `https://<id>.trycloudflare.com` from its log.
8b. Fallback ngrok (`ngrok http 8000`); on the free plan the browser must send `ngrok-skip-browser-warning: 1`.

## 5. API contract

`GET /health`:

```json
{"status": "ok", "cuda": true, "gpu": "Tesla T4",
 "languages": {"en": {"status": "ready", "asr_model": "WalledExodia1/whisper-small-ami-en"},
               "ar": {"status": "not_published", "asr_model": null}},
 "queue_length": 0}
```

Language status: `ready` (loaded), `available` (loads on first request), `not_published` (requests answer 501).

`POST /v1/transcribe` (multipart): `file` (required), `language` = `en`|`ar` (default `en`), `diarize` (default
`true`). Response 202: `{"job_id": "...", "status": "queued", "duration_s": 24.655}`.

`GET /v1/jobs/{job_id}`: `queued` | `running` while waiting; when done:

```json
{"job_id": "...", "status": "done", "language": "en", "diarize": true, "duration_s": 24.655,
 "created_at": 1797814123.4, "started_at": 1797814123.5, "finished_at": 1797814126.0,
 "result": {"language": "en", "duration_s": 24.655, "model_id": "WalledExodia1/whisper-small-ami-en",
   "text": "...", "turns": [{"speaker": "SPEAKER_00", "start": 0.592, "end": 23.728, "text": "...", "words": []}],
   "words": [{"word": "Mister", "start": 0.592, "end": 0.792, "score": 0.9829, "aligned": true, "speaker": "SPEAKER_00"}],
   "srt": "1\n00:00:00,592 --> 00:00:23,728\n...\n", "lines": "SPEAKER_00 [0.59–23.73]: ...\n",
   "timings_s": {"vad": 0.188, "cut_merge": 0.0, "transcribe": 1.901, "align": 0.291, "diarize": 2.1, "assign": 0.01}}}
```

`turns` and `words[].speaker` exist only when diarization ran; a new turn starts on a speaker change or after a gap
over 2 s. On failure: `{"status": "error", "error": "GatedModelError: ..."}`.

Errors: 400 language not in en/ar · 404 unknown job (in memory, lost on restart) · 413 over `MAX_UPLOAD_MB` (100) or
`MAX_DURATION_S` (3600) · 415 not decodable · 422 under 0.5 s or missing file · 501 language not published:
`{"detail": "The 'ar' models are not published yet; only ['en'] can be transcribed for now."}`.

## 6. Language routing

`LANGUAGE_CONFIGS = {"en": "configs/en_ami.yaml", "ar": "configs/ar_cv.yaml"}`. In each config: `model.hub_repo`
(English `WalledExodia1/whisper-small-ami-en`; Arabic `null` → 501), `align.model`, `vad.pyannote_model`,
`diarize.model`, `language`. Enabling Arabic = set its `hub_repo` and restart (plus the aligner code support).

## 7–10. Frontend, smoke tests, Colab limits, troubleshooting (summary)

- Frontend reads the API base URL (build-time variable in the handoff; replaced by runtime registration in our plan,
  D5), posts `FormData`, polls every 2–5 s, treats 501 as "Arabic not available yet", sends
  `ngrok-skip-browser-warning: 1` on the ngrok fallback.
- Smoke test: `curl $API/health`; submit `sample.wav` with `language=en`, poll the job; `language=ar` → 501.
- Colab: at most 12 h per session (24 h on Pro+), idle VMs are deleted, quick-tunnel hostname changes every start,
  at most 200 in-flight requests, no SSE. A named tunnel (`cloudflared tunnel run --token <TUNNEL_TOKEN>`) gives a
  stable hostname. Cold start downloads about 3.6 GB of English and Arabic models.
- Troubleshooting: gated-model errors → accept conditions on the named repo and restart; MPL backend → `MPLBACKEND=Agg`;
  `ModuleNotFoundError: asrx` in the kernel → run as subprocess; CORS → exact origin in `ALLOWED_ORIGINS`;
  530/1033 → tunnel down, restart it; 413 → compress or split; OOM → restart, lower `MAX_DURATION_S` or
  `ASRX_OVERRIDES="decoding.batch_size=8"`.

## Appendix A: `app/server.py` (as tested)

Ran locally on 2026-12-21 against `WalledExodia1/whisper-small-ami-en` with
`ASRX_OVERRIDES="vad.backend=silero;diarize.enabled=false"` (no HF token on that machine). Health, the English job
flow, 400, 404, 415, 501 and the CORS preflight behaved as documented; diarization through the server and the 413
limits were not exercised.

```python
"""Minimal HTTP API around the asrx WhisperX pipeline (app/server.py).

Run from the repo root:  uvicorn app.server:app --host 0.0.0.0 --port 8000

Jobs run one at a time on the GPU in a background thread; clients submit audio, get a job id, and poll.
Environment variables:
  HF_TOKEN         Hugging Face read token (gated pyannote models). Required for VAD/diarization.
  ALLOWED_ORIGINS  comma-separated CORS origins, e.g. "https://my-app.pages.dev" (default: none)
  MAX_UPLOAD_MB    default 100
  MAX_DURATION_S   default 3600
  ASRX_OVERRIDES   optional config overrides for every language, ';'-separated (e.g. "vad.backend=silero")
  PRELOAD          comma-separated languages to load at startup (default "en")
"""

from __future__ import annotations

import os
import queue
import tempfile
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from asrx.audio import SAMPLE_RATE, load_audio
from asrx.config import load_config
from asrx.output import result_to_json, to_lines, to_srt
from asrx.pipeline import WhisperXPipeline

REPO_ROOT = Path(__file__).resolve().parents[1]
# Language routing: the only place that maps a language to its config. The ASR model is `model.hub_repo` in that
# file; a language whose hub_repo is null is "not published" and answers 501.
LANGUAGE_CONFIGS = {"en": "configs/en_ami.yaml", "ar": "configs/ar_cv.yaml"}
MAX_UPLOAD_MB = float(os.environ.get("MAX_UPLOAD_MB", 100))
MAX_DURATION_S = float(os.environ.get("MAX_DURATION_S", 3600))
OVERRIDES = [o for o in os.environ.get("ASRX_OVERRIDES", "").split(";") if o.strip()]

app = FastAPI(title="asrx API", version="0.1.0")
origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                   allow_headers=["Content-Type", "ngrok-skip-browser-warning"])

_configs = {lang: load_config(REPO_ROOT / path, OVERRIDES) for lang, path in LANGUAGE_CONFIGS.items()}
_pipelines: dict[str, WhisperXPipeline] = {}
_jobs: dict[str, dict] = {}
_queue: "queue.Queue[str]" = queue.Queue()


def asr_model(lang: str) -> str | None:
    return _configs[lang]["model"].get("hub_repo")


def pipeline_for(lang: str) -> WhisperXPipeline:
    if lang not in _pipelines:
        p = WhisperXPipeline(_configs[lang], model_id=asr_model(lang), token=os.environ.get("HF_TOKEN"))
        p.load_models()
        _pipelines[lang] = p
    return _pipelines[lang]


def _worker() -> None:
    while True:
        job_id = _queue.get()
        job = _jobs[job_id]
        job["status"], job["started_at"] = "running", time.time()
        try:
            pipe = pipeline_for(job["language"])
            pipe.diarize = job["diarize"] and bool(_configs[job["language"]]["diarize"]["enabled"])
            result = result_to_json(pipe.run(job.pop("_audio")))
            job["result"] = {"language": job["language"], "duration_s": round(result["duration"], 3),
                             "text": result["text"], "turns": result["turns"], "words": result["words"],
                             "srt": to_srt(result), "lines": to_lines(result), "timings_s": result["timings"],
                             "model_id": result["settings"]["model_id"]}
            job["status"] = "done"
        except Exception as exc:  # report the failure on the job; the worker keeps serving
            job["status"], job["error"] = "error", f"{type(exc).__name__}: {exc}"
            job.pop("_audio", None)
        finally:
            job["finished_at"] = time.time()


@app.on_event("startup")
def _startup() -> None:
    threading.Thread(target=_worker, daemon=True).start()
    for lang in [x.strip() for x in os.environ.get("PRELOAD", "en").split(",") if x.strip()]:
        if lang in _configs and asr_model(lang):
            pipeline_for(lang)


@app.get("/health")
def health() -> dict:
    import torch

    return {"status": "ok", "cuda": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "languages": {lang: ({"status": "ready" if lang in _pipelines else "available", "asr_model": asr_model(lang)}
                                 if asr_model(lang) else {"status": "not_published", "asr_model": None})
                          for lang in LANGUAGE_CONFIGS},
            "queue_length": _queue.qsize()}


@app.post("/v1/transcribe", status_code=202)
async def transcribe(file: UploadFile = File(...), language: str = Form("en"), diarize: bool = Form(True)) -> dict:
    if language not in LANGUAGE_CONFIGS:
        raise HTTPException(400, f"language must be one of {sorted(LANGUAGE_CONFIGS)}, got '{language}'")
    if not asr_model(language):
        raise HTTPException(501, f"The '{language}' models are not published yet; only "
                                 f"{[l for l in LANGUAGE_CONFIGS if asr_model(l)]} can be transcribed for now.")
    data = await file.read()
    if len(data) > MAX_UPLOAD_MB * 1e6:
        raise HTTPException(413, f"file is larger than {MAX_UPLOAD_MB:g} MB")
    with tempfile.NamedTemporaryFile(suffix=Path(file.filename or "audio").suffix) as tmp:
        tmp.write(data)
        tmp.flush()
        try:
            audio = load_audio(tmp.name)
        except Exception as exc:
            raise HTTPException(415, f"could not decode the audio file: {type(exc).__name__}") from exc
    duration = len(audio) / SAMPLE_RATE
    if duration > MAX_DURATION_S:
        raise HTTPException(413, f"audio is {duration:.0f} s long; the limit is {MAX_DURATION_S:g} s")
    if duration < 0.5:
        raise HTTPException(422, "audio is shorter than 0.5 s")
    job_id = uuid.uuid4().hex
    _jobs[job_id] = {"job_id": job_id, "status": "queued", "language": language, "diarize": diarize,
                     "duration_s": round(duration, 3), "created_at": time.time(), "_audio": audio}
    _queue.put(job_id)
    return {"job_id": job_id, "status": "queued", "duration_s": round(duration, 3)}


@app.get("/v1/jobs/{job_id}")
def job_status(job_id: str) -> dict:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "unknown job id (jobs are kept in memory and lost when the server restarts)")
    return {k: v for k, v in job.items() if not k.startswith("_")}
```

Known limitations: jobs in memory never expire; no authentication; `@app.on_event("startup")` is the older style
(lifespan replaces it).
