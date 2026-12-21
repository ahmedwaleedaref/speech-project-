"""asrx.text subpackage: per-language normalizers behind one entry point."""

from __future__ import annotations

from typing import Callable


def get_normalizer(language: str, name: str) -> Callable[[str], str]:
    """The scoring normalizer ``name`` for ``language`` (``en``: standard/verbatim; ``ar``: raw/no_diacritics/normalized)."""
    if language == "en":
        from asrx.text.normalize_en import get_normalizer as en

        return en(name)
    if language == "ar":
        from asrx.text.normalize_ar import get_normalizer as ar

        return ar(name)
    raise ValueError(f"no normalizers for language '{language}'")


def main_normalization(language: str) -> str:
    """The normalization the headline WER uses."""
    return {"en": "standard", "ar": "normalized"}[language]
