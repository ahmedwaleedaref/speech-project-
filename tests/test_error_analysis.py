"""Tests for the two-system error analysis."""

from __future__ import annotations

import pytest

from asrx.evaluate.error_analysis import compare_systems, confusions, group_wer, segment_changes, segment_errors


def test_confusions_counts_each_error_type() -> None:
    c = confusions(["the cat sat", "a b c"], ["the bat sat on", "a c"])
    assert c["substitutions"] == {("cat", "bat"): 1}
    assert c["insertions"] == {"on": 1}
    assert c["deletions"] == {"b": 1}


def test_group_wer_skips_groups_without_reference_words() -> None:
    out = group_wer(["m1", "m1", "m2"], ["a b", "c d", ""], ["a x", "c d", "uh"])
    assert list(out) == ["m1"]
    assert out["m1"]["wer"] == pytest.approx(0.25)
    assert out["m1"]["segments"] == 2


def test_segment_errors_and_changes() -> None:
    refs = ["a b c", "a b c", "a b c"]
    ea = segment_errors(refs, ["a b c", "x y z", "a b"])
    eb = segment_errors(refs, ["a b c d", "a b c", "a b"])
    assert ea == [0, 3, 1] and eb == [1, 0, 1]
    ch = segment_changes(ea, eb)
    assert (ch["better"], ch["worse"], ch["equal"]) == (1, 1, 1)
    assert ch["errors_removed_in_better"] == 3 and ch["errors_added_in_worse"] == 1


def test_compare_systems_on_same_segments() -> None:
    rows_a = {"s1": {"ref": "A B", "hyp": "a x", "m": "M1"}, "s2": {"ref": "C D", "hyp": "c d", "m": "M2"}}
    rows_b = {"s1": {"ref": "A B", "hyp": "a b"}, "s2": {"ref": "C D", "hyp": "c d"}}
    out = compare_systems(rows_a, rows_b, str.lower, {"meeting": lambda r: r["m"]})
    assert out["a"]["overall"]["wer"] == pytest.approx(0.25)
    assert out["b"]["overall"]["wer"] == 0
    assert out["a"]["top_substitutions"] == [["b -> x", 1]]
    assert out["changes_a_to_b"]["better"] == 1
    with pytest.raises(ValueError):
        compare_systems(rows_a, {"s1": rows_b["s1"]}, str.lower, {})
