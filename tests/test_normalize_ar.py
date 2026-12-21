"""Arabic normalizer tests: the three levels, and the language dispatcher."""

import pytest

from asrx.text import get_normalizer, main_normalization
from asrx.text.normalize_ar import NORMALIZATIONS, normalize, strip_diacritics


def test_strip_diacritics_removes_tashkeel_and_keeps_letters():
    assert strip_diacritics("مُحَمَّدٌ") == "محمد"
    assert strip_diacritics("سَأَلَ") == "سأل"  # hamza on alef is a letter, not a diacritic


def test_raw_only_collapses_whitespace():
    assert normalize("  الكِتابُ   هنا. ", "raw") == "الكِتابُ هنا."


def test_no_diacritics_removes_marks_punctuation_and_tatweel():
    assert normalize("الكِتـــابُ، هنا؟", "no_diacritics") == "الكتاب هنا"
    assert normalize("أنا قلت: OK!", "no_diacritics") == "أنا قلت ok"


def test_normalized_unifies_alef_and_digits_but_not_taa_or_yaa():
    assert normalize("أحمد وإبراهيم وآمنة", "normalized") == "احمد وابراهيم وامنة"
    assert normalize("٣ أيام و۴", "normalized") == "3 ايام و4"
    # ة/ه and ى/ي are kept apart; ؤ and ئ are kept
    assert normalize("مدرسة على مسؤول شئ", "normalized") == "مدرسة على مسؤول شئ"


def test_levels_are_monotone():
    text = "قالَ: إنَّ الـمدرسةَ ٣ أبواب!"
    raw, nd, full = (normalize(text, n) for n in NORMALIZATIONS)
    assert len(full) <= len(nd) <= len(raw)
    assert normalize(nd, "no_diacritics") == nd and normalize(full, "normalized") == full


def test_dispatcher():
    assert main_normalization("ar") == "normalized" and main_normalization("en") == "standard"
    assert get_normalizer("ar", "normalized")("أَنا") == "انا"
    with pytest.raises(ValueError):
        normalize("x", "basic")
