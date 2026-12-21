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


@pytest.mark.network
def test_whisper_tiny_sequential_longform():
    import io

    from datasets import Audio, load_dataset

    from asrx.audio import load_audio
    from asrx.transcribe import WhisperTranscriber

    ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation") \
        .cast_column("audio", Audio(decode=False))
    audio = np.concatenate([load_audio(io.BytesIO(ds[i]["audio"]["bytes"])) for i in range(6)])
    assert len(audio) > 30 * 16000
    out = WhisperTranscriber("openai/whisper-tiny", device="cpu").transcribe_longform(audio)
    segs = out["segments"]
    assert len(segs) >= 2 and "quilter" in out["text"].lower()
    assert all(s["start"] <= s["end"] for s in segs)
    assert all(a["start"] <= b["start"] for a, b in zip(segs, segs[1:]))
    assert segs[-1]["end"] <= len(audio) / 16000 + 1.0


def test_compression_ratio_flags_loops():
    from asrx.transcribe import compression_ratio

    assert compression_ratio("") == 0.0
    assert compression_ratio("the meeting starts at nine") < 2.4
    assert compression_ratio("يعني " * 40) > 3.0


def test_loop_guard_from_config():
    from asrx.transcribe import LoopGuard

    assert LoopGuard.from_config(None) is None
    assert LoopGuard.from_config({"enabled": False, "compression_ratio_threshold": 3.0}) is None
    g = LoopGuard.from_config({"enabled": True, "compression_ratio_threshold": 3.0, "temperatures": [0.5, 1]})
    assert g == LoopGuard(threshold=3.0, temperatures=(0.5, 1.0), seed=0)


@pytest.mark.network
def test_loop_guard_redecodes_flagged_items_reproducibly():
    """Threshold -1 flags every output, so every temperature runs. Sampling must really happen (Whisper's
    generate() ignores a temperature set only on the generation config), results never get more repetitive,
    and two runs give the same output."""
    import io

    from datasets import Audio, load_dataset

    from asrx.audio import load_audio
    from asrx.transcribe import LoopGuard, WhisperTranscriber, compression_ratio

    ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation") \
        .cast_column("audio", Audio(decode=False))
    audios = [load_audio(io.BytesIO(ds[i]["audio"]["bytes"])) for i in range(4)]
    plain = WhisperTranscriber("openai/whisper-tiny", device="cpu").transcribe_batch(audios, max_new_tokens=60)
    guarded = WhisperTranscriber("openai/whisper-tiny", device="cpu",
                                 loop_guard=LoopGuard(threshold=-1.0, temperatures=(1.0,), seed=3))
    sampled: list[str] = []
    generate = guarded.model.generate

    def spy(*args, **kwargs):
        seqs = generate(*args, **kwargs)
        if kwargs.get("temperature"):
            sampled.extend(guarded.processor.batch_decode(guarded._strip_prefix(seqs), skip_special_tokens=True))
        return seqs

    guarded.model.generate = spy
    a = guarded.transcribe_batch(audios, max_new_tokens=60)
    first_sampled = list(sampled)
    b = guarded.transcribe_batch(audios, max_new_tokens=60)
    assert len(a) == len(audios) and len(first_sampled) == len(audios)
    assert [s.strip() for s in first_sampled] != [p.text for p in plain], "temperature 1.0 changed nothing"
    assert [x.text for x in a] == [x.text for x in b]
    for p, g in zip(plain, a):
        assert compression_ratio(g.text) <= compression_ratio(p.text)
        assert g.fallback_temperature in (None, 1.0)
