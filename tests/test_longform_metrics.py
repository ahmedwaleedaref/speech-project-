"""Long-form and speaker metrics on hand-checked toy examples."""

import pytest

from asrx.evaluate.longform import (aggregate_segmentation, aggregate_text_metrics, normalize_timed_words,
                                    text_metrics, word_segmentation)
from asrx.evaluate.speaker import aggregate_der, cp_wer, diarization_error, words_by_speaker


def test_word_segmentation_collar_on_both_boundaries():
    ref = [("hello", 1.0, 1.4), ("world", 1.5, 2.0), ("again", 3.0, 3.5)]
    hyp = [("hello", 1.1, 1.5),   # both boundaries within 0.2: TP
           ("world", 1.5, 2.3),   # end off by 0.3: not a TP
           ("again", 3.15, 3.6),  # TP
           ("extra", 4.0, 4.2)]   # no reference word
    r = word_segmentation(hyp, ref, collar=0.2)
    assert r["true_positives"] == 2 and r["precision"] == 0.5 and r["recall"] == pytest.approx(2 / 3)


def test_word_segmentation_is_one_to_one():
    ref = [("yeah", 1.0, 1.2)]
    hyp = [("yeah", 1.0, 1.2), ("yeah", 1.05, 1.25)]
    assert word_segmentation(hyp, ref)["true_positives"] == 1


def test_word_segmentation_text_must_match_exactly():
    assert word_segmentation([("hello", 1.0, 1.4)], [("hallo", 1.0, 1.4)])["true_positives"] == 0


def test_timed_word_normalization_drops_fillers_and_expands():
    words = normalize_timed_words([("UM", 0, 1), ("Hello,", 1, 2), ("DON'T", 2, 3)], "standard")
    assert words == [("hello", 1.0, 2.0), ("do not", 2.0, 3.0)]


def test_text_metrics_and_aggregation():
    m1 = text_metrics("THE CAT SAT ON THE MAT", "the cat sat on the the mat")
    assert m1["ier"] == pytest.approx(1 / 6) and m1["wer"] == pytest.approx(1 / 6)
    loop = " ".join(["or a like"] * 4)
    m2 = text_metrics("OR A LIKE", loop)
    assert m2["repeated_5grams"] == 5 and m2["ref_repeated_5grams"] == 0
    agg = aggregate_text_metrics({"a": m1, "b": m2})
    assert agg["ref_words"] == 9 and agg["insertions"] == 1 + 9
    assert agg["wer"] == pytest.approx(10 / 9)


def test_der_components():
    ref = [(0.0, 10.0, "A"), (10.0, 20.0, "B")]
    hyp = [(0.0, 10.0, "x"), (10.0, 15.0, "y"), (15.0, 20.0, "x")]  # 5 s confused
    d = diarization_error(ref, hyp, duration=20.0)
    assert d["der"] == pytest.approx(0.25) and d["confusion"] == pytest.approx(5.0)
    d2 = diarization_error(ref, [(0.0, 10.0, "x")], duration=20.0)  # B missed entirely
    assert d2["missed"] == pytest.approx(10.0)
    agg = aggregate_der({"m1": d, "m2": d2})
    assert agg["der"] == pytest.approx(15 / 40)


def test_cpwer_counts_speaker_errors():
    ref = {"A": "hello there", "B": "yes please"}
    assert cp_wer(ref, {"s1": "hello there", "s2": "yes please"})["cpwer"] == 0
    swapped = cp_wer(ref, {"s1": "hello please", "s2": "yes there"})
    assert swapped["errors"] == 2 and swapped["length"] == 4


def test_words_by_speaker_orders_by_time():
    words = [{"word": "b", "start": 2, "speaker": "S1"}, {"word": "a", "start": 1, "speaker": "S1"},
             {"word": "c", "start": 1.5, "speaker": None}]
    assert words_by_speaker(words) == {"S1": "a b", "UNKNOWN": "c"}


def test_aggregate_segmentation():
    agg = aggregate_segmentation({"a": {"true_positives": 1, "hyp_words": 2, "ref_words": 4},
                                  "b": {"true_positives": 3, "hyp_words": 3, "ref_words": 4}})
    assert agg["precision"] == 0.8 and agg["recall"] == 0.5


def test_words_without_times_keep_their_place():
    words = [{"word": "in", "start": 1.0, "speaker": "S1"}, {"word": "2020", "start": None, "speaker": "S1"},
             {"word": "we", "start": 2.0, "speaker": "S1"}]
    assert words_by_speaker(words) == {"S1": "in 2020 we"}


def test_uem_interval_helpers_and_word_filter():
    from asrx.evaluate.longform import in_intervals, merge_intervals, subtract_intervals, words_in_uem

    assert merge_intervals([(5, 6), (0, 2), (1, 3), (4, 4)]) == [(0, 3), (5, 6)]
    assert subtract_intervals([(0, 10)], [(2, 3), (9, 12)]) == [(0, 2), (3, 9)]
    uem = [(0.0, 2.0), (3.0, 9.0)]
    assert in_intervals(1.0, uem) and not in_intervals(2.5, uem) and not in_intervals(9.5, uem)
    words = [{"word": "a", "start": 0.5, "end": 1.0}, {"word": "b", "start": 2.2, "end": 2.6},
             {"word": "c", "start": None, "end": None}, {"word": "d", "start": 3.5, "end": 4.0}]
    assert [w["word"] for w in words_in_uem(words, uem)] == ["a", "d"]  # c inherits b's time (outside)


def test_sada_longform_references_and_uem_scoring():
    import pandas as pd

    from asrx.data.sada import longform_references
    from asrx.evaluate.speaker import diarization_error

    test = pd.DataFrame([
        dict(FileName="batch_1/f1.wav", FullFileLength=30.0, SegmentStart=0.0, SegmentEnd=4.0, Speaker="S1",
             GroundTruthText="مرحبا بكم"),
        dict(FileName="batch_1/f1.wav", FullFileLength=30.0, SegmentStart=5.0, SegmentEnd=8.0, Speaker="S2",
             GroundTruthText="#غير_واضح كلام"),
        dict(FileName="batch_1/f1.wav", FullFileLength=30.0, SegmentStart=10.0, SegmentEnd=12.0, Speaker="S2",
             GroundTruthText="أهلا"),
    ])
    f = longform_references(test)["f1"]
    assert f.path == "batch_1/f1.wav" and f.uem == [(0.0, 4.0), (10.0, 12.0)] and f.excluded_s == 3.0
    assert f.reference.transcript() == "مرحبا بكم أهلا"
    assert f.reference.turns() == [(0.0, 4.0, "S1"), (10.0, 12.0, "S2")]
    # speech outside the UEM (e.g. untranscribed 20-30 s) is not a false alarm
    d = diarization_error(f.reference.turns(), [(0.0, 4.0, "a"), (10.0, 12.0, "b"), (20.0, 30.0, "c")], 30.0,
                          uem=f.uem)
    assert d["der"] == 0.0
