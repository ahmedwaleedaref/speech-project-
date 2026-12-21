"""Unit tests for app/server.py (pipeline mocked, CPU-only, no network or HF token)."""

from __future__ import annotations

import io
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

# Ensure startup lifespan never attempts to download real models during test imports.
os.environ["PRELOAD"] = ""

import app.server as srv
from asrx.audio import SAMPLE_RATE


def _wav_bytes(duration_s: float = 1.0, sr: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    samples = np.zeros(int(round(duration_s * sr)), dtype=np.float32)
    sf.write(buf, samples, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class FakePipeline:
    """Deterministic fake WhisperXPipeline supporting stage pauses, silence, and failure injection."""

    def __init__(
        self,
        *,
        silence: bool = False,
        fail_stage: str | None = None,
        pause_at_stage: str | None = None,
        reached_event: threading.Event | None = None,
        release_event: threading.Event | None = None,
    ) -> None:
        self.diarize = True
        self.silence = silence
        self.fail_stage = fail_stage
        self.pause_at_stage = pause_at_stage
        self.reached_event = reached_event
        self.release_event = release_event

    def load_models(self) -> None:
        return None

    def run(self, audio: np.ndarray, vad_scores=None, diarization=None, on_stage=None) -> dict:
        stages = ["vad", "cut_merge", "transcribe", "align"]
        if self.diarize:
            stages += ["diarize", "assign"]
        for st in stages:
            if on_stage is not None:
                on_stage(st)
            if self.pause_at_stage == st and self.reached_event is not None:
                self.reached_event.set()
                assert self.release_event is not None
                self.release_event.wait(timeout=5.0)
            if self.fail_stage == st:
                raise RuntimeError(f"boom during {st}")

        duration = len(audio) / SAMPLE_RATE
        timings = {st: 0.01 for st in stages}
        settings = {"model_id": "WalledExodia1/whisper-small-ami-en"}

        if self.silence:
            return {
                "duration": duration,
                "text": "",
                "words": [],
                "turns": [],
                "chunks": [],
                "diarization": [],
                "vad_scores": None,
                "timings": timings,
                "cached_stages": [],
                "settings": settings,
            }

        word = {"word": "hello", "start": 0.1, "end": 0.4, "score": 0.95, "aligned": True}
        if self.diarize:
            word["speaker"] = "SPEAKER_00"
            turns = [{"speaker": "SPEAKER_00", "start": 0.1, "end": 0.4, "text": "hello", "words": [word]}]
        else:
            turns = []
        return {
            "duration": duration,
            "text": "hello",
            "words": [word],
            "turns": turns,
            "chunks": [{"start": 0.1, "end": 0.4, "text": "hello", "avg_logprob": -0.1}],
            "diarization": [[0.0, duration, "SPEAKER_00"]] if self.diarize else [],
            "vad_scores": None,
            "timings": timings,
            "cached_stages": [],
            "settings": settings,
        }


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setenv("PRELOAD", "")
    srv._pipelines.clear()
    with srv._jobs_lock:
        srv._jobs.clear()
    while not srv._queue.empty():
        try:
            srv._queue.get_nowait()
        except Exception:
            break

    # Decode WAV bytes with soundfile directly so tests don't depend on librosa/ffmpeg binaries.
    def _fast_load_audio(path, target_sr=SAMPLE_RATE):
        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        return data.astype(np.float32)

    monkeypatch.setattr(srv, "load_audio", _fast_load_audio)
    srv._pipelines["en"] = FakePipeline()

    app = srv.create_app(frontend_dist=Path("__nonexistent_dist__"))
    with TestClient(app) as tc:
        yield tc

    srv._pipelines.clear()
    with srv._jobs_lock:
        srv._jobs.clear()


def _wait_job(client: TestClient, job_id: str, timeout: float = 5.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/v1/jobs/{job_id}")
        assert r.status_code == 200
        body = r.json()
        if body["status"] in ("done", "error"):
            return body
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} did not finish within {timeout}s")


def test_health_shape_and_limits(client):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert isinstance(data["cuda"], bool)
    assert data["languages"]["en"]["status"] == "ready"
    assert data["languages"]["en"]["asr_model"] == "WalledExodia1/whisper-small-ami-en"
    assert data["languages"]["ar"] == {"status": "available", "asr_model": "WalledExodia1/whisper-small-sada-ar"}
    assert data["limits"] == {"max_upload_mb": 95, "max_duration_s": 3600}
    assert data["queue_length"] == 0


def test_error_codes_400_404_415_422_501(client, monkeypatch):
    wav = _wav_bytes(1.0)

    # 400: unsupported language code
    r = client.post("/v1/transcribe", files={"file": ("a.wav", wav, "audio/wav")}, data={"language": "fr"})
    assert r.status_code == 400

    # 501: a language whose hub_repo is null is not published
    monkeypatch.setitem(srv._configs["ar"]["model"], "hub_repo", None)
    r = client.post("/v1/transcribe", files={"file": ("a.wav", wav, "audio/wav")}, data={"language": "ar"})
    assert r.status_code == 501
    assert "not published yet" in r.json()["detail"]
    assert client.get("/health").json()["languages"]["ar"] == {"status": "not_published", "asr_model": None}

    # 404: unknown job id
    r = client.get("/v1/jobs/does-not-exist")
    assert r.status_code == 404

    # 415: undecodable bytes
    r = client.post("/v1/transcribe", files={"file": ("bad.wav", b"not audio at all", "audio/wav")})
    assert r.status_code == 415

    # 422: shorter than 0.5 s
    r = client.post("/v1/transcribe", files={"file": ("short.wav", _wav_bytes(0.1), "audio/wav")})
    assert r.status_code == 422

    # 422: empty upload
    r = client.post("/v1/transcribe", files={"file": ("empty.wav", b"", "audio/wav")})
    assert r.status_code == 422


def test_413_upload_size_and_ffprobe_duration_before_decode(client, monkeypatch):
    # Upload byte limit
    monkeypatch.setattr(srv, "MAX_UPLOAD_MB", 0.001)
    r = client.post("/v1/transcribe", files={"file": ("big.wav", _wav_bytes(1.0), "audio/wav")})
    assert r.status_code == 413
    monkeypatch.setattr(srv, "MAX_UPLOAD_MB", 95.0)

    # Duration limit checked via ffprobe BEFORE full decoding
    decode_called = False

    def _boom_decode(_path):
        nonlocal decode_called
        decode_called = True
        raise AssertionError("load_audio should not be called when ffprobe rejects duration")

    monkeypatch.setattr(srv, "load_audio", _boom_decode)
    monkeypatch.setattr(srv.shutil, "which", lambda name: "/usr/bin/ffprobe" if name == "ffprobe" else None)

    def _fake_ffprobe(*_args, **_kwargs):
        out = json.dumps({"streams": [{"duration": "7200.0"}], "format": {"duration": "7200.0"}})
        return subprocess.CompletedProcess(args=[], returncode=0, stdout=out, stderr="")

    monkeypatch.setattr(srv.subprocess, "run", _fake_ffprobe)
    r = client.post("/v1/transcribe", files={"file": ("long.mp3", b"fake-mp3-bytes", "audio/mpeg")})
    assert r.status_code == 413
    assert not decode_called


def test_live_stages_and_done_result(client):
    reached = threading.Event()
    release = threading.Event()
    srv._pipelines["en"] = FakePipeline(
        pause_at_stage="transcribe", reached_event=reached, release_event=release
    )

    r = client.post("/v1/transcribe", files={"file": ("meeting.wav", _wav_bytes(1.2), "audio/wav")})
    assert r.status_code == 202
    sub = r.json()
    assert sub["status"] == "queued" and sub["duration_s"] == 1.2
    job_id = sub["job_id"]

    assert reached.wait(timeout=3.0)
    mid = client.get(f"/v1/jobs/{job_id}").json()
    assert mid["status"] == "running"
    assert mid["stage"] == "transcribe"
    assert mid["stages_done"] == ["vad", "cut_merge"]
    assert "_audio" not in mid and "_audio_path" not in mid

    release.set()
    final = _wait_job(client, job_id)
    assert final["status"] == "done"
    assert final["stage"] is None
    assert final["stages_done"] == ["vad", "cut_merge", "transcribe", "align", "diarize", "assign"]
    res = final["result"]
    assert res["language"] == "en"
    assert res["model_id"] == "WalledExodia1/whisper-small-ami-en"
    assert res["text"] == "hello"
    assert len(res["turns"]) == 1 and res["turns"][0]["speaker"] == "SPEAKER_00"
    assert len(res["words"]) == 1 and res["words"][0]["word"] == "hello"
    assert "00:00:00,100 --> 00:00:00,400" in res["srt"]
    assert "SPEAKER_00 [0.10–0.40]: hello" in res["lines"]
    assert set(res["timings_s"]) == {"vad", "cut_merge", "transcribe", "align", "diarize", "assign"}


def test_silence_returns_done_with_empty_fields(client):
    srv._pipelines["en"] = FakePipeline(silence=True)
    r = client.post("/v1/transcribe", files={"file": ("quiet.wav", _wav_bytes(1.0), "audio/wav")})
    assert r.status_code == 202
    final = _wait_job(client, r.json()["job_id"])
    assert final["status"] == "done"
    assert final["stage"] is None
    res = final["result"]
    assert res["text"] == ""
    assert res["words"] == []
    assert res["turns"] == []
    assert res["srt"] == ""
    assert res["lines"] == ""


def test_error_preserves_failed_stage_and_worker_recovers(client):
    srv._pipelines["en"] = FakePipeline(fail_stage="align")
    r1 = client.post("/v1/transcribe", files={"file": ("fail.wav", _wav_bytes(1.0), "audio/wav")})
    assert r1.status_code == 202
    failed = _wait_job(client, r1.json()["job_id"])
    assert failed["status"] == "error"
    assert failed["stage"] == "align"
    assert failed["stages_done"] == ["vad", "cut_merge", "transcribe"]
    assert "RuntimeError: boom during align" in failed["error"]

    # Worker thread must still be alive and handle the next job
    srv._pipelines["en"] = FakePipeline()
    r2 = client.post("/v1/transcribe", files={"file": ("ok.wav", _wav_bytes(1.0), "audio/wav")})
    assert r2.status_code == 202
    ok = _wait_job(client, r2.json()["job_id"])
    assert ok["status"] == "done" and ok["result"]["text"] == "hello"


def test_finished_job_eviction_by_count_and_ttl(client, monkeypatch):
    monkeypatch.setattr(srv, "MAX_FINISHED_JOBS", 2)
    monkeypatch.setattr(srv, "JOB_TTL_S", 3600.0)

    ids = []
    for i in range(3):
        r = client.post("/v1/transcribe", files={"file": (f"m{i}.wav", _wav_bytes(1.0), "audio/wav")})
        jid = r.json()["job_id"]
        _wait_job(client, jid)
        ids.append(jid)

    # Oldest finished job evicted; two newest kept
    assert client.get(f"/v1/jobs/{ids[0]}").status_code == 404
    assert client.get(f"/v1/jobs/{ids[1]}").status_code == 200
    assert client.get(f"/v1/jobs/{ids[2]}").status_code == 200

    # Expire ids[1] by TTL
    with srv._jobs_lock:
        srv._jobs[ids[1]]["finished_at"] = time.time() - 7200.0
    assert client.get(f"/v1/jobs/{ids[1]}").status_code == 404
    assert client.get(f"/v1/jobs/{ids[2]}").status_code == 200


def test_static_frontend_mount_and_cors_regex(tmp_path, monkeypatch):
    monkeypatch.setenv("PRELOAD", "")
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<!doctype html><title>Onrecord</title>", encoding="utf-8")

    app = srv.create_app(
        allowed_origins=["https://onrecord.pages.dev"],
        allowed_origin_regex=r"https://[a-z0-9-]+\.onrecord\.pages\.dev",
        frontend_dist=dist,
    )
    with TestClient(app) as tc:
        # Static root served
        r_index = tc.get("/")
        assert r_index.status_code == 200 and "Onrecord" in r_index.text
        # API routes take precedence over the static mount
        r_health = tc.get("/health")
        assert r_health.status_code == 200 and r_health.json()["status"] == "ok"

        # Exact production origin allowed
        pre_prod = tc.options(
            "/v1/transcribe",
            headers={"Origin": "https://onrecord.pages.dev", "Access-Control-Request-Method": "POST"},
        )
        assert pre_prod.headers.get("access-control-allow-origin") == "https://onrecord.pages.dev"

        # Preview subdomain matched by regex allowed
        pre_prev = tc.options(
            "/v1/transcribe",
            headers={"Origin": "https://abc123.onrecord.pages.dev", "Access-Control-Request-Method": "POST"},
        )
        assert pre_prev.headers.get("access-control-allow-origin") == "https://abc123.onrecord.pages.dev"

        # Unrelated origin rejected
        pre_evil = tc.options(
            "/v1/transcribe",
            headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
        )
        assert "access-control-allow-origin" not in pre_evil.headers


def test_colab_notebook_is_valid_json():
    nb_path = srv.REPO_ROOT / "notebooks" / "colab_serve.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    joined = "\n".join("".join(c["source"]) for c in nb["cells"])
    # The notebook is thin: it pulls the repo and calls scripts/colab_serve.py, which does the work.
    assert "importlib.reload(colab_serve)" in joined
    for step in ("colab_serve.setup(", "colab_serve.serve(", "colab_serve.stop("):
        assert step in joined
    script = (srv.REPO_ROOT / "scripts" / "colab_serve.py").read_text(encoding="utf-8")
    for needle in ("app.server:app", "cloudflared", "/api/backend", "REGISTER_SECRET", "proxyPort", "ffprobe",
                   "User-Agent"):
        assert needle in script


def test_arabic_job_uses_the_arabic_pipeline(client):
    srv._pipelines["ar"] = FakePipeline()
    r = client.post("/v1/transcribe", files={"file": ("a.wav", _wav_bytes(1.0), "audio/wav")}, data={"language": "ar"})
    assert r.status_code == 202
    done = _wait_job(client, r.json()["job_id"])
    assert done["status"] == "done"
    assert done["result"]["language"] == "ar"
    assert client.get("/health").json()["languages"]["ar"]["status"] == "ready"
