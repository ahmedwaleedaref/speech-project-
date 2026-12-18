import math

import pytest

from asrx.evaluate.metrics import backchannel_recall, score, score_normalized, word_error_counts
from asrx.text.normalize_en import canonicalize_fillers, normalize, normalize_vocabulary


# ---------------- normalization ----------------

@pytest.mark.parametrize(
    "ami, whisper",
    [
        ("MM-HMM YEAH WE'RE GONNA MEET UP", "Mm-hmm. Yeah, we're gonna meet up."),
        ("UM I THINK IT'S THREE HUNDRED AND TWENTY", "Um, I think it's 320."),
        ("OKAY THE COLOUR", "OK, the color."),
    ],
)
def test_ami_and_whisper_styles_meet_under_verbatim(ami, whisper):
    assert normalize(ami, "verbatim") == normalize(whisper, "verbatim")


def test_standard_removes_fillers_verbatim_keeps_them():
    assert normalize("UM HMM YEAH", "standard") == "yeah"
    assert normalize("UM HMM YEAH", "verbatim") == "um hmm yeah"
    assert normalize("HMM", "standard") == ""


@pytest.mark.parametrize("variant", ["Mm-hmm", "mhm", "MMHMM", "mm-hm", "Mmm-hmm"])
def test_mmhmm_variants_canonical(variant):
    assert canonicalize_fillers(variant) == "mmhmm"


def test_filler_canon_does_not_touch_real_words():
    assert normalize("the human hum of a mummy", "verbatim") == "the human hum of a mummy"
    assert normalize("look at this book", "verbatim") == "look at this book"


def test_backchannel_vocabulary_in_token_space():
    assert normalize_vocabulary(["uh", "um", "yeah", "mm-hmm", "right", "okay"]) == {
        "uh", "um", "yeah", "mmhmm", "right", "okay"}


def test_unknown_normalization():
    with pytest.raises(ValueError):
        normalize("x", "nope")


# ---------------- metrics ----------------

def test_word_error_counts_known_example():
    m = word_error_counts(["a b c d", "x y"], ["a z c", "x y w"])
    assert (m["substitutions"], m["deletions"], m["insertions"], m["ref_words"]) == (1, 1, 1, 6)
    assert m["wer"] == pytest.approx(3 / 6)


def test_score_empty_reference_handling():
    m = score(["a b", ""], ["a b", "noise word"])
    assert m["insertions"] == 2 and m["insertions_on_empty_refs"] == 2
    assert m["wer"] == pytest.approx(1.0)
    assert m["wer_nonempty"] == pytest.approx(0.0)
    assert m["n_empty_refs"] == 1


def test_cer():
    assert score(["abcd"], ["abxd"])["cer"] == pytest.approx(0.25)


def test_backchannel_recall():
    refs = ["yeah i agree mmhmm", "okay right"]
    hyps = ["yeah i agree", "okay alright"]
    r = backchannel_recall(refs, hyps, {"yeah", "mmhmm", "okay", "right"})
    assert r["ref_count"] == 4 and r["matched"] == 2
    assert r["per_token"]["mmhmm"]["recall"] == 0.0
    assert r["per_token"]["yeah"]["recall"] == 1.0


def test_backchannel_recall_none_present():
    r = backchannel_recall(["hello"], ["hello"], {"yeah"})
    assert math.isnan(r["recall"]) and r["ref_count"] == 0


def test_score_normalized_end_to_end():
    m, refs, hyps = score_normalized(["MM-HMM YEAH"], ["Mm-hmm, yeah."], lambda s: normalize(s, "verbatim"))
    assert m["wer"] == 0.0 and refs == hyps == ["mmhmm yeah"]


def test_length_mismatch():
    with pytest.raises(ValueError):
        score(["a"], [])
