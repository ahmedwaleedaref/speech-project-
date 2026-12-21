"""Resume, out-of-memory and time-budget behaviour of scripts/eval_shortform.py (no model needed)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from asrx.transcribe import Transcription

_SPEC = importlib.util.spec_from_file_location(
    "eval_shortform", Path(__file__).resolve().parents[1] / "scripts" / "eval_shortform.py")
ev = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ev)


class FakeTranscriber:
    """Deterministic stand-in: text = audio_id; can fail on a given call or above a batch size."""

    device = "cpu"

    def __init__(self, fail_on_call=None, oom_above=None):
        self.calls, self.seen = 0, []
        self.fail_on_call, self.oom_above = fail_on_call, oom_above

    def transcribe_batch(self, audios, num_beams=1, max_new_tokens=225):
        self.calls += 1
        if self.fail_on_call is not None and self.calls == self.fail_on_call:
            raise KeyboardInterrupt("simulated kill")
        if self.oom_above is not None and len(audios) > self.oom_above:
            raise torch.cuda.OutOfMemoryError("simulated OOM")
        ids = [a.item() for a in audios]
        self.seen += ids
        return [Transcription(f"utt{i}", -0.1 * (i % 3), 3) for i in ids]


@pytest.fixture
def rows(monkeypatch):
    # The "audio" of row i is a 1-element array holding i, so the fake can recover the id.
    monkeypatch.setattr(ev, "decode_segment_audio", lambda r: np.array(r["idx"]))
    return [{"audio_id": f"a{i}", "idx": i, "duration": 1.0} for i in range(10)]


def test_full_run_matches_rows(rows, tmp_path):
    results, elapsed, bs = ev.decode_all(FakeTranscriber(), rows, 1, 4, 225, tmp_path / "p.jsonl")
    assert [r.text for r in results] == [f"utt{i}" for i in range(10)]
    assert bs == 4 and elapsed >= 0


def test_interrupted_run_resumes_to_same_result(rows, tmp_path):
    partial = tmp_path / "p.jsonl"
    reference, _, _ = ev.decode_all(FakeTranscriber(), rows, 1, 3, 225)
    # call 1 is the warm-up; calls 2-3 decode two batches (6 rows); call 4 is "killed"
    with pytest.raises(KeyboardInterrupt):
        ev.decode_all(FakeTranscriber(fail_on_call=4), rows, 1, 3, 225, partial)
    done, elapsed_before, _ = ev.load_partial(partial)
    assert len(done) == 6
    second = FakeTranscriber()
    results, elapsed, _ = ev.decode_all(second, rows, 1, 3, 225, partial)
    assert [r.text for r in results] == [r.text for r in reference]
    assert sorted(second.seen[1:]) == [6, 7, 8, 9]  # only the missing rows (after the warm-up)
    assert elapsed >= elapsed_before


def test_oom_halves_batch_and_keeps_it(rows, tmp_path):
    fake = FakeTranscriber(oom_above=2)
    results, _, bs = ev.decode_all(fake, rows, 5, 8, 225, tmp_path / "p.jsonl")
    assert bs == 2 and len(results) == 10
    _, _, saved_bs = ev.load_partial(tmp_path / "p.jsonl")
    assert saved_bs == 2  # a resumed run starts at the reduced size


def test_truncated_last_line_is_ignored(rows, tmp_path):
    partial = tmp_path / "p.jsonl"
    ev.decode_all(FakeTranscriber(), rows[:4], 1, 2, 225, partial)
    with partial.open("a") as fh:
        fh.write('{"elapsed": 9.9, "batch_size": 2, "items": [{"audio_id": "a8"')  # killed mid-write
    done, elapsed, _ = ev.load_partial(partial)
    assert sorted(done) == ["a0", "a1", "a2", "a3"] and elapsed < 9.9


def test_time_budget_stops_and_keeps_progress(rows, tmp_path):
    partial = tmp_path / "p.jsonl"
    with pytest.raises(ev.TimeBudgetExceeded):
        ev.decode_all(FakeTranscriber(), rows, 1, 4, 225, partial, deadline=0.0)
    results, _, _ = ev.decode_all(FakeTranscriber(), rows, 1, 4, 225, partial)
    assert len(results) == 10


def test_run_name_and_find_record(tmp_path):
    name = ev.run_name("openai/whisper-large-v3", "sdm", "test", "beam", "", None)
    assert name == "shortform_whisper-large-v3_sdm_test_beam"
    assert ev.run_name("openai/whisper-tiny", "ihm", "test", "greedy", "smoke", 50).endswith("_n50_smoke")
    assert ev.find_record(tmp_path, name) is None
    (tmp_path / f"20260101T000000Z_{name}.json").write_text(json.dumps({}))
    assert ev.find_record(tmp_path, name) is not None
    assert ev.find_record(tmp_path, name.replace("beam", "greedy")) is None


def test_multiref_scores_each_annotator_and_averages():
    refs = [["قال لي", "قال لي", "", "قالي"], ["رحت السوق", "روحت السوق", "رحت السوق", "رحت السوق"]]
    hyps = ["قال لي", "رحت السوق"]
    m = ev.compute_multiref_metrics(refs, hyps, ["normalized"], "ar")["normalized"]
    per = [r["wer"] for r in m["per_reference"]]
    assert per == pytest.approx([0.0, 0.25, 0.0, 2 / 3])  # annotator 3's empty text is skipped
    assert m["per_reference"][2]["n_segments"] == 1
    assert m["wer"] == pytest.approx(sum(per) / 4) and m["wer_min"] == 0.0 and m["wer_max"] == pytest.approx(2 / 3)
