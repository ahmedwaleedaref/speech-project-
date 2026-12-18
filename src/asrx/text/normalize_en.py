"""English text normalization for scoring. Always apply the same one to reference and hypothesis.

* ``standard``: Whisper's ``EnglishTextNormalizer`` unchanged (lowercase, expand contractions,
  numbers to digits, British→American spelling, strip punctuation, **remove** the fillers
  hmm/mm/mhm/mmm/uh/um). Comparable to published Whisper numbers.
* ``verbatim``: the same pipeline with filler removal **disabled**, and filler/backchannel spelling
  variants mapped to one canonical token first (``Mm-hmm``/``mhm`` → ``mmhmm``, ``OK`` → ``okay``, …),
  so a filler is only an error when it is missing or extra, not when it is spelt differently.

The English spelling map (``english_spelling.json``) is vendored from OpenAI Whisper (MIT licence).
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from importlib import resources
from typing import Callable, Iterable

from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

NORMALIZATIONS = ("standard", "verbatim")

# Applied in order to lowercased text, before the Whisper pipeline (which turns hyphens into spaces).
FILLER_CANON: tuple[tuple[str, str], ...] = (
    (r"\b(?:mm+-?hm+|m+-hm+|mhm+|mmhm+)\b", "mmhmm"),
    (r"\buh+-?huh\b", "uhhuh"),
    (r"\bhm+\b", "hmm"),
    (r"\bmm+\b", "mm"),
    (r"\bum+\b", "um"),
    (r"\buh+\b", "uh"),
    (r"\b(?:o\.k\.?|ok|o k)(?=\W|$)", "okay"),
)


@lru_cache(maxsize=1)
def _spelling_map() -> dict[str, str]:
    text = resources.files("asrx.text").joinpath("english_spelling.json").read_text(encoding="utf-8")
    return json.loads(text)


def canonicalize_fillers(text: str) -> str:
    """Lowercase ``text`` and map filler/backchannel spelling variants to canonical tokens."""
    text = text.lower()
    for pattern, repl in FILLER_CANON:
        text = re.sub(pattern, repl, text)
    return text


class VerbatimEnglishNormalizer(EnglishTextNormalizer):
    """Whisper's English normalizer that keeps fillers (with canonical spellings)."""

    def __init__(self, english_spelling_mapping: dict[str, str]) -> None:
        super().__init__(english_spelling_mapping)
        self.ignore_patterns = r"(?!x)x"  # matches nothing: keep every filler

    def __call__(self, s: str) -> str:
        return super().__call__(canonicalize_fillers(s))


@lru_cache(maxsize=None)
def get_normalizer(name: str) -> Callable[[str], str]:
    """Return the normalizer called ``name`` (``"standard"`` or ``"verbatim"``)."""
    if name == "standard":
        return EnglishTextNormalizer(_spelling_map())
    if name == "verbatim":
        return VerbatimEnglishNormalizer(_spelling_map())
    raise ValueError(f"unknown normalization '{name}', expected one of {NORMALIZATIONS}")


def normalize(text: str, name: str) -> str:
    """Normalize one string with the named normalization."""
    return get_normalizer(name)(text)


def normalize_vocabulary(words: Iterable[str], name: str = "verbatim") -> set[str]:
    """Normalize a word list (e.g. the backchannel list) into the scoring token space."""
    out: set[str] = set()
    for word in words:
        out.update(normalize(word, name).split())
    return out
