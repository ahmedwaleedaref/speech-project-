"""Arabic text normalizations for scoring: ``raw``, ``no_diacritics`` and ``normalized``.

Three levels, each a superset of the previous one, so the effect of each step on WER can be reported
(the course's diacritics requirement):

* ``raw``: the text as written; only whitespace is collapsed. Punctuation and diacritics count as errors.
* ``no_diacritics``: Unicode NFKC, tashkeel (harakat, tanween, shadda, sukun, dagger alef, Quranic marks) and
  tatweel removed, punctuation and symbols replaced by spaces, Latin lowercased.
* ``normalized``: additionally the alef forms أ إ آ ٱ become ا, and Arabic-Indic / Persian digits become
  0–9. This follows the convention of the Open Universal Arabic ASR Leaderboard. Taa marbuta (ة) and
  alef maqsura (ى) are **not** merged with ه / ي; hamza on waw/ya (ؤ ئ) is kept.

Latin words are kept in every level, so code-switched English still counts.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import Callable

NORMALIZATIONS = ("raw", "no_diacritics", "normalized")

# Harakat, tanween, shadda, sukun (U+064B–U+065F), dagger alef (U+0670), Quranic annotation marks.
_TASHKEEL = re.compile("[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06dc\u06df-\u06e8\u06ea-\u06ed]")
_TATWEEL = "\u0640"
_ALEF = re.compile("[\u0622\u0623\u0625\u0671]")  # آ أ إ ٱ
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "0123456789" * 2)


def _collapse(text: str) -> str:
    return " ".join(text.split())


def strip_diacritics(text: str) -> str:
    """Remove tashkeel and tatweel only (letters, hamza forms and punctuation unchanged)."""
    return _TASHKEEL.sub("", text).replace(_TATWEEL, "")


def _strip_punctuation(text: str) -> str:
    # Unicode categories P* (punctuation) and S* (symbols) become spaces: covers ، ؛ ؟ « » and ASCII.
    return "".join(" " if unicodedata.category(ch)[0] in "PS" else ch for ch in text)


def normalize_raw(text: str) -> str:
    return _collapse(text)


def normalize_no_diacritics(text: str) -> str:
    text = strip_diacritics(unicodedata.normalize("NFKC", text))
    return _collapse(_strip_punctuation(text).lower())


def normalize_full(text: str) -> str:
    text = normalize_no_diacritics(text)
    return _collapse(_ALEF.sub("\u0627", text).translate(_DIGITS))


@lru_cache(maxsize=None)
def get_normalizer(name: str) -> Callable[[str], str]:
    """Return the Arabic normalizer called ``name`` (see the module docstring)."""
    table = {"raw": normalize_raw, "no_diacritics": normalize_no_diacritics, "normalized": normalize_full}
    if name not in table:
        raise ValueError(f"unknown Arabic normalization '{name}', expected one of {NORMALIZATIONS}")
    return table[name]


def normalize(text: str, name: str) -> str:
    return get_normalizer(name)(text)
