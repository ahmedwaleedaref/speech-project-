import json

import numpy as np
import soundfile as sf

from asrx.audio import load_audio
from asrx.runs import write_run_record


def test_run_record_contents(tmp_path):
    path = write_run_record(
        "unit", model_id="m", metrics={"wer": 0.1}, config={"k": 1}, runtime_s=1.5, runs_dir=tmp_path
    )
    record = json.loads(path.read_text())
    assert path.parent == tmp_path and path.name.endswith("_unit.json")
    assert record["metrics"] == {"wer": 0.1}
    assert record["model_id"] == "m"
    assert "git_commit" in record and "environment" in record
    assert record["environment"]["packages"]["torch"]


def test_load_audio_roundtrip(tmp_path):
    sr = 44100
    wav = (0.1 * np.random.default_rng(0).standard_normal(sr)).astype(np.float32)
    path = tmp_path / "x.wav"
    sf.write(path, wav, sr)
    out = load_audio(path)
    assert abs(len(out) - 16000) <= 1
