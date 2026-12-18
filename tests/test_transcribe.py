"""Decoder tests. The tiny-model test downloads openai/whisper-tiny (public, no token): marked `network`."""

import numpy as np
import pytest

from asrx.transcribe import Transcription


def test_confidence_is_geometric_mean_probability():
    t = Transcription("hi", avg_logprob=np.log(0.5), n_tokens=3)
    assert t.confidence == pytest.approx(0.5)


@pytest.mark.network
def test_whisper_tiny_batch_greedy_and_beam():
    from asrx.transcribe import WhisperTranscriber

    tr = WhisperTranscriber("openai/whisper-tiny", device="cpu")
    sr = 16000
    t = np.arange(2 * sr) / sr
    audios = [np.zeros(sr, dtype=np.float32), (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)]
    gc = tr.generation_config(num_beams=1, max_new_tokens=20)
    assert gc.return_timestamps is False and gc.condition_on_prev_tokens is False
    assert gc.language == "en" and gc.task == "transcribe"
    for beams in (1, 2):
        out = tr.transcribe_batch(audios, num_beams=beams, max_new_tokens=20)
        assert len(out) == 2
        for r in out:
            assert isinstance(r.text, str)
            assert r.avg_logprob <= 0.0 and 0.0 < r.confidence <= 1.0
            assert 1 <= r.n_tokens <= 20
