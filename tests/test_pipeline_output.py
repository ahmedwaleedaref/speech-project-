"""Pipeline wiring with fake models (no downloads), stage caching, and the output writers."""

import json

import numpy as np

from asrx.align import WordTiming
from asrx.config import load_config
from asrx.diarize import Turn
from asrx.output import srt_time, to_lines, to_srt, write_all
from asrx.pipeline import WhisperXPipeline
from asrx.transcribe import Transcription
from asrx.vad import FrameScores

SR = 16000


class FakeVAD:
    calls = 0

    def __call__(self, audio):
        FakeVAD.calls += 1
        t = 0.01 + 0.02 * np.arange(len(audio) // 320)
        p = (((t > 1) & (t < 4)) | ((t > 40) & (t < 45))).astype(np.float32)  # two speech regions
        return FrameScores(probs=p, step=0.02, offset=0.01)


class FakeTranscriber:
    def __init__(self):
        self.batches = []

    def transcribe_batch(self, pieces, num_beams=1, max_new_tokens=225):
        self.batches.append(len(pieces))
        return [Transcription(text=f"hello world {i}", avg_logprob=-0.1, n_tokens=3) for i in range(len(pieces))]


class FakeAligner:
    def align_chunk(self, audio, words, offset):
        step = len(audio) / SR / len(words)
        return [WordTiming(w, offset + i * step, offset + (i + 1) * step, 0.9, True) for i, w in enumerate(words)]


class FakeDiarizer:
    def __call__(self, audio):
        return [Turn(0.0, 10.0, "SPEAKER_00"), Turn(39.0, 50.0, "SPEAKER_01")]


def make_pipeline(batch_size=1):
    cfg = load_config("configs/en_ami.yaml")
    p = WhisperXPipeline(cfg, device="cpu", batch_size=batch_size, diarize=True)
    p._vad, p._transcriber, p._aligner, p._diarizer = FakeVAD(), FakeTranscriber(), FakeAligner(), FakeDiarizer()
    return p


def test_pipeline_runs_all_stages():
    p = make_pipeline(batch_size=1)
    result = p.run(np.zeros(60 * SR, dtype=np.float32))
    assert len(result["chunks"]) == 2  # 1-4 s and 40-45 s are 41 s apart: not merged under tau = 30
    assert p._transcriber.batches == [1, 1]
    assert [t["speaker"] for t in result["turns"]] == ["SPEAKER_00", "SPEAKER_01"]
    assert all(w["speaker"] for w in result["words"]) and len(result["words"]) == 6
    assert set(result["timings"]) == {"vad", "cut_merge", "transcribe", "align", "diarize", "assign"}
    assert result["cached_stages"] == []


def test_cached_stages_are_not_recomputed():
    p = make_pipeline(batch_size=16)
    first = p.run(np.zeros(60 * SR, dtype=np.float32))
    calls = FakeVAD.calls
    p._diarizer = None  # would try to load pyannote if diarization were not reused
    again = p.run(np.zeros(60 * SR, dtype=np.float32), vad_scores=first["vad_scores"],
                  diarization=[Turn(*t) for t in first["diarization"]])
    assert FakeVAD.calls == calls and again["cached_stages"] == ["vad", "diarize"]
    assert again["timings"]["vad"] == 0.0 and p._transcriber.batches[-1] == 2
    assert again["words"] == first["words"]


def test_writers(tmp_path):
    result = make_pipeline().run(np.zeros(60 * SR, dtype=np.float32))
    lines = to_lines(result).splitlines()
    assert lines[0].startswith("SPEAKER_00 [") and "–" in lines[0] and lines[0].endswith(": hello world 0")
    srt = to_srt(result)
    assert srt.startswith("1\n00:00:01,0") and "[SPEAKER_01] hello world 0" in srt
    paths = write_all(result, tmp_path / "meeting")
    assert [p.suffix for p in paths] == [".json", ".srt", ".txt"]
    assert "vad_scores" not in json.loads(paths[0].read_text())


def test_srt_time():
    assert srt_time(3723.4567) == "01:02:03,457"
    assert srt_time(0) == "00:00:00,000"


def test_on_stage_reports_all_stages_including_cached():
    p = make_pipeline(batch_size=16)
    seen: list[str] = []
    first = p.run(np.zeros(60 * SR, dtype=np.float32), on_stage=seen.append)
    assert seen == ["vad", "cut_merge", "transcribe", "align", "diarize", "assign"]

    cached_seen: list[str] = []
    p.run(np.zeros(60 * SR, dtype=np.float32), vad_scores=first["vad_scores"],
          diarization=[Turn(*t) for t in first["diarization"]], on_stage=cached_seen.append)
    assert cached_seen == ["vad", "cut_merge", "transcribe", "align", "diarize", "assign"]

    p.diarize = False
    no_diarize_seen: list[str] = []
    p.run(np.zeros(60 * SR, dtype=np.float32), on_stage=no_diarize_seen.append)
    assert no_diarize_seen == ["vad", "cut_merge", "transcribe", "align"]
