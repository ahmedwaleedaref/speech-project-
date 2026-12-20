"""scripts/eval_longform.py end to end with a fake pipeline and two tiny fake meetings."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from asrx.data.ami import MeetingReference, RefWord
from asrx.vad import FrameScores

_SPEC = importlib.util.spec_from_file_location(
    "eval_longform", Path(__file__).resolve().parents[1] / "scripts" / "eval_longform.py")
ev = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ev)

SR = 16000


def write_gz(path, obj):
    import gzip

    with gzip.open(path, "wt") as fh:
        json.dump(obj, fh)
REF_WORDS = [RefWord("HELLO", 0.5, 0.9, "A"), RefWord("THERE", 1.0, 1.4, "A"), RefWord("YES", 2.0, 2.3, "B")]


def setup_data(tmp_path, meetings=("M1", "M2")):
    data = tmp_path / "data"
    (data / "longform" / "refs").mkdir(parents=True)
    (data / "longform" / "audio").mkdir(parents=True)
    for m in meetings:
        ref = MeetingReference(m, 3.0, REF_WORDS)
        (data / "longform" / "refs" / f"{m}.json").write_text(json.dumps(ref.to_dict()))
        sf.write(data / "longform" / "audio" / f"{m}.Mix-Headset.wav", np.zeros(3 * SR, dtype=np.float32), SR)
    return data


class FakePipeline:
    instances = []

    def __init__(self, cfg, **kw):
        self.cfg, self.kw, self.diarize, self.runs = cfg, kw, kw["diarize"], []
        self.vad = type("V", (), {"model_id": "fake-vad"})()
        self.transcriber = self.aligner = self.diarizer = object()
        FakePipeline.instances.append(self)

    def run(self, audio, vad_scores=None, diarization=None):
        self.runs.append((vad_scores is not None, diarization is not None))
        words = [{"word": "hello", "start": 0.55, "end": 0.95, "score": 0.9, "aligned": True, "speaker": "S0"},
                 {"word": "there", "start": 1.0, "end": 1.4, "score": 0.9, "aligned": True, "speaker": "S0"},
                 {"word": "yes", "start": 2.0, "end": 2.3, "score": 0.9, "aligned": True, "speaker": "S1"}]
        return {"duration": 3.0, "text": "hello there yes", "words": words, "turns": [],
                "chunks": [{"start": 0.5, "end": 2.3, "segments": [], "text": "hello there yes", "avg_logprob": -0.1}],
                "diarization": [[0.5, 1.4, "S0"], [2.0, 2.3, "S1"]],
                "vad_scores": vad_scores or FrameScores(np.zeros(10, np.float32), 0.3, 0.15),
                "timings": {"vad": 0.0 if vad_scores else 0.2, "cut_merge": 0.01, "transcribe": 0.5, "align": 0.1,
                            "diarize": 0.0 if diarization else 0.3, "assign": 0.01},
                "cached_stages": [], "settings": {"merge_tau": self.cfg.cut_merge.merge_tau}}


def test_system_b_scores_resumes_and_reuses_cache(tmp_path, monkeypatch):
    import asrx.pipeline

    monkeypatch.setattr(asrx.pipeline, "WhisperXPipeline", FakePipeline)
    data = setup_data(tmp_path)
    runs = tmp_path / "runs"
    common = ["--system", "B", "--runs-dir", str(runs), f"paths.data_dir={data}",
              "data.longform.meetings=[M1, M2]"]
    assert ev.main(common) == 0
    rec_path = next(runs.glob("*_longform_B_whisper-small_tau30_bs16.json"))
    rec = json.loads(rec_path.read_text())
    m = rec["metrics"]
    assert m["standard"]["wer"] == 0.0 and m["standard"]["ref_words"] == 6
    assert m["segmentation"]["precision"] == 1.0 and m["cpwer"]["cpwer"] == 0.0
    # reference turns keep the 0.1 s gap between HELLO and THERE; the hypothesis covers it (false alarm)
    assert abs(m["der"]["der"] - 0.1 / 1.1) < 1e-6
    assert abs(m["rtf"] - 2 * 1.12 / 6.0) < 1e-6
    assert FakePipeline.instances[-1].runs == [(False, False), (False, False)]

    # chunk-size ablation: same meetings, VAD and diarization come from the cache
    assert ev.main(common + ["cut_merge.merge_tau=15"]) == 0
    assert FakePipeline.instances[-1].runs == [(True, True), (True, True)]
    rec15 = json.loads(next(runs.glob("*_longform_B_whisper-small_tau15_bs16.json")).read_text())
    assert rec15["metrics"]["rtf_full"] > rec15["metrics"]["rtf"]
    assert abs(rec15["metrics"]["rtf_full"] - m["rtf"]) < 1e-6

    # the finished run is skipped, not redone
    n = len(FakePipeline.instances)
    assert ev.main(common) == 0 and len(FakePipeline.instances) == n


def test_system_c_reads_whisperx_outputs(tmp_path):
    data = setup_data(tmp_path, meetings=("M1",))
    wx = tmp_path / "wx"
    wx.mkdir()
    write_gz(wx / "M1.json.gz", {
        "meeting_id": "M1", "duration": 3.0, "text": "hello there yes 2",
        "words": [{"word": "hello", "start": 0.5, "end": 0.9, "speaker": "S0"},
                  {"word": "there", "start": 1.0, "end": 1.4, "speaker": "S0"},
                  {"word": "yes", "start": 2.0, "end": 2.3, "speaker": "S1"},
                  {"word": "2", "start": None, "end": None, "speaker": None}],
        "diarization": [[0.5, 1.4, "S0"], [2.0, 2.3, "S1"]],
        "timings": {"transcribe": 0.3, "align": 0.1, "diarize": 0.2, "assign": 0.0},
        "settings": {"whisperx_version": "x"}})
    runs = tmp_path / "runs"
    assert ev.main(["--system", "C", "--whisperx-dir", str(wx), "--runs-dir", str(runs),
                    f"paths.data_dir={data}", "data.longform.meetings=[M1]"]) == 0
    rec = json.loads(next(runs.glob("*_longform_C_whisper-small_bs16.json")).read_text())
    assert rec["metrics"]["standard"]["insertions"] == 1  # the "2"
    assert rec["metrics"]["per_meeting"]["M1"]["words_without_times"] == 1
    assert rec["config"]["whisperx_version"] == "x"


def test_time_budget_stops_between_meetings(tmp_path, monkeypatch):
    import asrx.pipeline

    monkeypatch.setattr(asrx.pipeline, "WhisperXPipeline", FakePipeline)
    data = setup_data(tmp_path)
    runs = tmp_path / "runs"
    args = ["--system", "B", "--runs-dir", str(runs), "--time-budget-h", "1e-9", f"paths.data_dir={data}",
            "data.longform.meetings=[M1, M2]"]
    assert ev.main(args) == ev.EXIT_TIME_BUDGET
    assert not list(runs.glob("*.json"))


def test_run_names():
    from asrx.config import load_config

    cfg = load_config("configs/en_ami.yaml")
    assert ev.run_name("B", "openai/whisper-small", cfg, 1, 4, 16, "") == "longform_B_whisper-small_tau30_bs1_4mtg"
    assert ev.run_name("A", "openai/whisper-small", cfg, 16, 16, 16, "") == "longform_A_whisper-small"


def test_shared_deadline_in_the_past_stops_before_decoding(tmp_path, monkeypatch):
    import time

    import asrx.pipeline

    monkeypatch.setattr(asrx.pipeline, "WhisperXPipeline", FakePipeline)
    data = setup_data(tmp_path)
    args = ["--system", "B", "--runs-dir", str(tmp_path / "runs"), "--deadline-unix", str(time.time() - 1),
            f"paths.data_dir={data}", "data.longform.meetings=[M1, M2]"]
    assert ev.main(args) == ev.EXIT_TIME_BUDGET
