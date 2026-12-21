"""Forced alignment on synthetic CTC emissions (no wav2vec2 download)."""

import torch

from asrx.align import align_words, word_tokens

LABELS = ["-", "|", "A", "B", "C", "'"]
DICT = {c: i for i, c in enumerate(LABELS)}
FRAME = 0.02


def emissions(n_frames: int, peaks: dict[int, str]) -> torch.Tensor:
    """Log-probs that strongly prefer blank, except label ``peaks[f]`` at frame ``f``."""
    p = torch.full((n_frames, len(LABELS)), 0.01)
    p[:, 0] = 0.95
    for f, c in peaks.items():
        p[f] = 0.01
        p[f, DICT[c]] = 0.95
    return torch.log(p / p.sum(-1, keepdim=True))


def test_word_tokens_drop_unknown_characters():
    assert word_tokens("ab,", DICT) == [2, 3]
    assert word_tokens("a-b", DICT) == [2, 3]  # hyphen is CTC blank in this vocabulary
    assert word_tokens("42%", DICT) == []


def test_word_times_from_character_spans():
    em = emissions(30, {2: "A", 3: "A", 5: "B", 10: "C", 11: "C"})
    out = align_words(em, FRAME, ["ab", "c."], DICT, offset=100.0)
    assert [w.word for w in out] == ["ab", "c."]
    assert abs(out[0].start - (100 + 2 * FRAME)) < 1e-9 and abs(out[0].end - (100 + 6 * FRAME)) < 1e-9
    assert abs(out[1].start - (100 + 10 * FRAME)) < 1e-9 and abs(out[1].end - (100 + 12 * FRAME)) < 1e-9
    assert all(w.aligned and w.score > 0.5 for w in out)


def test_word_without_known_characters_takes_the_gap_between_neighbours():
    em = emissions(30, {2: "A", 10: "C"})
    out = align_words(em, FRAME, ["a", "2020", "c"], DICT)
    assert not out[1].aligned and out[1].score is None
    assert abs(out[1].start - out[0].end) < 1e-9 and abs(out[1].end - out[2].start) < 1e-9


def test_repeated_letters_need_a_blank_between_them():
    em = emissions(30, {4: "A", 6: "A"})
    (w,) = align_words(em, FRAME, ["aa"], DICT)
    assert abs(w.start - 4 * FRAME) < 1e-9 and abs(w.end - 7 * FRAME) < 1e-9


def test_too_few_frames_spreads_words_over_the_chunk():
    em = emissions(2, {})
    out = align_words(em, FRAME, ["abcabc", "abc"], DICT, offset=1.0, chunk_duration=0.04)
    assert not any(w.aligned for w in out)
    assert abs(out[0].start - 1.0) < 1e-9 and abs(out[-1].end - 1.04) < 1e-9
    assert out[0].end - out[0].start > out[1].end - out[1].start


def test_only_unknown_words_fill_the_whole_chunk():
    out = align_words(emissions(10, {}), FRAME, ["42"], DICT, offset=5.0)
    assert out[0].start == 5.0 and abs(out[0].end - 5.2) < 1e-9


@__import__("pytest").mark.network
def test_real_wav2vec2_aligns_a_librispeech_clip():
    import io

    from datasets import Audio, load_dataset

    from asrx.align import CTCAligner
    from asrx.audio import load_audio

    row = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation") \
        .cast_column("audio", Audio(decode=False))[0]
    audio = load_audio(io.BytesIO(row["audio"]["bytes"]))
    words = row["text"].lower().split()
    out = CTCAligner().align_chunk(audio, words, offset=10.0)
    dur = len(audio) / 16000
    assert len(out) == len(words) and all(w.aligned for w in out)
    assert all(10.0 <= w.start < w.end <= 10.0 + dur + 1e-6 for w in out)
    assert all(a.end <= b.start + 1e-6 for a, b in zip(out, out[1:]))
    assert sum(w.score for w in out) / len(out) > 0.5


def test_word_tokens_fall_back_to_uppercase_for_uppercase_vocabularies():
    upper = {"-": 0, "|": 1, "A": 2, "B": 3}
    assert word_tokens("ab", upper) == word_tokens("AB", upper)
    arabic = {"<pad>": 0, "|": 1, "ب": 2, "ا": 3}
    assert word_tokens("باب", arabic) == [2, 3, 2]


@__import__("pytest").mark.network
def test_hf_arabic_aligner_loads_and_aligns():
    """The Hugging Face branch: blank = pad id, Arabic letters in the vocabulary, times inside the chunk."""
    import numpy as np

    from asrx.align import CTCAligner

    al = CTCAligner("jonatasgrosman/wav2vec2-large-xlsr-53-arabic")
    assert al.blank == al.processor.tokenizer.pad_token_id and "|" in al.dictionary
    assert all(c in al.dictionary for c in "مرحبا")
    audio = (0.01 * np.random.default_rng(0).standard_normal(2 * 16000)).astype(np.float32)
    log_probs, frame_s = al.emissions(audio)
    assert log_probs.shape[1] == len(al.dictionary) and abs(frame_s - 0.02) < 0.001
    out = al.align_chunk(audio, ["مرحبا", "بكم"], offset=5.0)
    assert len(out) == 2 and all(5.0 <= w.start <= w.end <= 7.0 + 1e-6 for w in out)
