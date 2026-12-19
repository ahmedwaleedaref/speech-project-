"""Repetition counting and the loop analysis of scripts/analyze_shortform.py."""

import gzip
import importlib.util
import json
from pathlib import Path

from asrx.evaluate.metrics import repeated_ngrams

_SPEC = importlib.util.spec_from_file_location(
    "analyze_shortform", Path(__file__).resolve().parents[1] / "scripts" / "analyze_shortform.py")
an = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(an)


def test_repeated_ngrams():
    assert repeated_ngrams("the cat sat on the mat today".split()) == 0
    assert repeated_ngrams("ha ha ha ha".split()) == 0  # 4 words: no 5-gram at all
    assert repeated_ngrams(["ha"] * 10) == 5  # six 5-grams, all identical
    assert repeated_ngrams("or a like or a like or a like".split()) == 2


def test_bucket():
    assert an.bucket(1.0, [2, 5, 15]) == "0-2s"
    assert an.bucket(2.0, [2, 5, 15]) == "2-5s"
    assert an.bucket(20.0, [2, 5, 15]) == ">15s"


def _row(i, ref, hyp, dur=1.0):
    return {"audio_id": f"s{i}", "duration": dur, "ref": ref, "hyp": hyp}


def test_analyze_pair_excludes_loops_from_both():
    refs = ["yeah", "i think so", "okay then"]
    greedy = {r["audio_id"]: r for r in [_row(0, refs[0], "yeah"), _row(1, refs[1], "i think so"),
                                         _row(2, refs[2], "okay", dur=3.0)]}
    beam = {r["audio_id"]: r for r in [_row(0, refs[0], " ".join(["ha"] * 20)), _row(1, refs[1], "i think so"),
                                       _row(2, refs[2], "okay then", dur=3.0)]}
    out = an.analyze_pair(greedy, beam, min_repeats=5, edges=[2, 5, 15], normalization="standard")
    assert out["beam"]["looping_segments"] == 1 and out["greedy"]["looping_segments"] == 0
    assert out["beam"]["looping_by_duration"] == {"0-2s": 1}
    assert out["excluded_segments"] == 1
    # without s0: greedy misses "then" (1 of 5 words), beam is perfect
    assert abs(out["greedy"]["without_loops"]["wer"] - 0.2) < 1e-9
    assert out["beam"]["without_loops"]["wer"] == 0.0


def test_main_writes_record(tmp_path):
    preds = tmp_path / "predictions"
    preds.mkdir()
    for dec, hyp in (("greedy", "yeah"), ("beam", " ".join(["ha"] * 20))):
        name = f"shortform_whisper-small_ihm_test_{dec}"
        with gzip.open(preds / f"{name}.jsonl.gz", "wt") as fh:
            fh.write(json.dumps(_row(0, "yeah", hyp)) + "\n" + json.dumps(_row(1, "no", "no")) + "\n")
        (tmp_path / f"20260101T000000Z_{name}.json").write_text(json.dumps({
            "name": name, "model_id": "openai/whisper-small", "dataset": {"config": "ihm", "subset": "full"},
            "config": {"decoding": dec}, "extra": {"predictions": f"{name}.jsonl.gz"}}))
    assert an.main(["--runs-dir", str(tmp_path)]) == 0
    rec = json.loads(next(tmp_path.glob("*_shortform_loop_analysis.json")).read_text())
    assert rec["metrics"]["whisper-small_ihm"]["beam"]["looping_segments"] == 1
    assert len(rec["extra"]["sources"]) == 2
