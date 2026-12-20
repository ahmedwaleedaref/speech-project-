"""VAD frame scores: powerset conversion, sliding-window aggregation, gated-model errors (no model download)."""

import numpy as np
import pytest
import torch

from asrx import vad
from asrx.audio import SAMPLE_RATE

FRAME = 1600  # 0.1 s frames for the fake model


def fake_forward(x: torch.Tensor) -> torch.Tensor:
    """Speech = mean |sample| of the frame above 0.25 (stands in for a neural VAD)."""
    b, _, n = x.shape
    frames = x[:, 0, : n // FRAME * FRAME].reshape(b, -1, FRAME).abs().mean(-1)
    return (frames > 0.25).float()


def make_audio(duration_s: float, speech: list[tuple[float, float]]) -> np.ndarray:
    audio = np.zeros(int(duration_s * SAMPLE_RATE), dtype=np.float32)
    for s, e in speech:
        audio[int(s * SAMPLE_RATE) : int(e * SAMPLE_RATE)] = 0.5
    return audio


def test_powerset_speech_probability():
    p = torch.tensor([[0.2, 0.5, 0.1, 0.1, 0.05, 0.03, 0.02], [0.9, 0.1, 0, 0, 0, 0, 0]])
    out = vad.powerset_speech_probability(torch.log(p + 1e-12))
    assert torch.allclose(out, torch.tensor([0.8, 0.1]), atol=1e-5)


def test_window_starts_cover_the_end():
    assert vad.window_starts(5, 10, 2) == [0]
    assert vad.window_starts(25, 10, 4) == [0, 4, 8, 12, 15]
    assert vad.window_starts(18, 10, 4) == [0, 4, 8]


def test_sliding_window_aggregation_recovers_speech_regions():
    audio = make_audio(25.0, [(5.0, 12.0), (18.0, 20.0)])
    scores = vad.sliding_window_scores(audio, fake_forward, frame_step=0.1, frame_offset=0.05,
                                       window_s=10.0, step_s=1.0, batch_size=4)
    t = scores.times()
    assert len(scores.probs) == 250 and abs(t[-1] - 24.95) < 1e-9
    speech = (t > 5.0) & (t < 12.0) | (t > 18.0) & (t < 20.0)
    assert np.all(scores.probs[speech] > 0.99)
    assert np.all(scores.probs[~speech] < 0.01)


def test_short_audio_is_padded_then_trimmed():
    audio = make_audio(3.0, [(1.0, 2.0)])
    scores = vad.sliding_window_scores(audio, fake_forward, frame_step=0.1, frame_offset=0.05)
    assert len(scores.probs) == 30
    assert scores.probs[15] > 0.99 and scores.probs[5] < 0.01


def test_frame_scores_roundtrip(tmp_path):
    s = vad.FrameScores(probs=np.array([0.1, 0.9, 0.5], dtype=np.float32), step=0.017, offset=0.01)
    s.save(tmp_path / "x.npz")
    r = vad.FrameScores.load(tmp_path / "x.npz")
    assert np.allclose(r.probs, s.probs, atol=1e-3) and r.step == s.step and r.offset == s.offset


def test_gated_model_failure_names_the_model_page(monkeypatch):
    import pyannote.audio

    def refuse(*a, **k):
        raise OSError("401 Client Error: gated repo")

    monkeypatch.setattr(pyannote.audio.Model, "from_pretrained", staticmethod(refuse))
    with pytest.raises(vad.GatedModelError, match=r"https://huggingface.co/pyannote/segmentation-3.0"):
        vad.PyannoteVAD("pyannote/segmentation-3.0", token="hf_dummy")
    with pytest.raises(vad.GatedModelError, match="HF_TOKEN is not set"):
        vad.PyannoteVAD("pyannote/segmentation-3.0", token=None)


def test_silero_backend_runs_offline():
    audio = make_audio(2.0, [])
    scores = vad.load_vad({"backend": "silero"})(audio)
    assert scores.step == 512 / SAMPLE_RATE and len(scores.probs) == -(-len(audio) // 512)  # last partial frame is padded
    assert np.all((scores.probs >= 0) & (scores.probs <= 1))
