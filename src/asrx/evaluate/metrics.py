"""WER, CER, substitution/deletion/insertion breakdown and backchannel recall (jiwer).

All functions take *already normalized* texts unless stated otherwise; :func:`score_normalized`
applies a named normalization to both sides first. Rates are corpus-level (errors summed over
segments, divided by total reference words), not means of per-segment rates.

Segments whose normalized reference is empty (e.g. "HMM" under ``standard``) are kept in the main
numbers: anything the model outputs there is an insertion. ``wer_nonempty`` excludes them, which
matches how e.g. the Hugging Face Open ASR leaderboard filters references.
"""

from __future__ import annotations

from collections import Counter
from typing import Callable, Iterable, Sequence

import jiwer


def _check(refs: Sequence[str], hyps: Sequence[str]) -> None:
    if len(refs) != len(hyps):
        raise ValueError(f"{len(refs)} references but {len(hyps)} hypotheses")
    if not refs:
        raise ValueError("no segments to score")


def word_error_counts(refs: Sequence[str], hyps: Sequence[str]) -> dict[str, int | float]:
    """Corpus-level word error counts and rates for normalized texts."""
    _check(refs, hyps)
    out = jiwer.process_words(list(refs), list(hyps))
    n_ref = out.hits + out.substitutions + out.deletions
    errors = out.substitutions + out.deletions + out.insertions
    return {
        "wer": errors / n_ref if n_ref else float("nan"),
        "sub_rate": out.substitutions / n_ref if n_ref else float("nan"),
        "del_rate": out.deletions / n_ref if n_ref else float("nan"),
        "ins_rate": out.insertions / n_ref if n_ref else float("nan"),
        "hits": out.hits,
        "substitutions": out.substitutions,
        "deletions": out.deletions,
        "insertions": out.insertions,
        "ref_words": n_ref,
    }


def character_error_rate(refs: Sequence[str], hyps: Sequence[str]) -> float:
    """Corpus-level CER (spaces count as characters) for normalized texts."""
    _check(refs, hyps)
    out = jiwer.process_characters(list(refs), list(hyps))
    n_ref = out.hits + out.substitutions + out.deletions
    return (out.substitutions + out.deletions + out.insertions) / n_ref if n_ref else float("nan")


def score(refs: Sequence[str], hyps: Sequence[str]) -> dict[str, int | float]:
    """WER with S/D/I breakdown, CER, and WER over non-empty references only."""
    result = word_error_counts(refs, hyps)
    result["cer"] = character_error_rate(refs, hyps)
    keep = [i for i, r in enumerate(refs) if r.strip()]
    result["n_segments"] = len(refs)
    result["n_empty_refs"] = len(refs) - len(keep)
    result["insertions_on_empty_refs"] = sum(len(hyps[i].split()) for i in range(len(refs)) if not refs[i].strip())
    result["wer_nonempty"] = (
        word_error_counts([refs[i] for i in keep], [hyps[i] for i in keep])["wer"] if keep else float("nan")
    )
    return result


def backchannel_recall(
    refs: Sequence[str], hyps: Sequence[str], vocabulary: Iterable[str]
) -> dict[str, object]:
    """Fraction of reference backchannel tokens matched by an identical aligned hypothesis token.

    Texts must be normalized with a normalization that keeps fillers (``verbatim``), and
    ``vocabulary`` must be in the same token space (see ``normalize_vocabulary``).

    Returns:
        ``{"recall": float, "ref_count": int, "matched": int, "per_token": {token: {...}}}``
    """
    _check(refs, hyps)
    vocab = set(vocabulary)
    ref_count: Counter[str] = Counter()
    matched: Counter[str] = Counter()
    out = jiwer.process_words(list(refs), list(hyps))
    for ref, chunks in zip(out.references, out.alignments):
        for chunk in chunks:
            for idx in range(chunk.ref_start_idx, chunk.ref_end_idx):
                token = ref[idx]
                if token in vocab:
                    ref_count[token] += 1
                    if chunk.type == "equal":
                        matched[token] += 1
    total = sum(ref_count.values())
    per_token = {
        t: {"ref_count": ref_count[t], "matched": matched[t], "recall": matched[t] / ref_count[t]}
        for t in sorted(ref_count)
    }
    return {
        "recall": sum(matched.values()) / total if total else float("nan"),
        "ref_count": total,
        "matched": sum(matched.values()),
        "per_token": per_token,
    }


def score_normalized(
    refs_raw: Sequence[str], hyps_raw: Sequence[str], normalizer: Callable[[str], str]
) -> tuple[dict[str, int | float], list[str], list[str]]:
    """Normalize both sides with ``normalizer`` and :func:`score` them.

    Returns:
        (metrics, normalized references, normalized hypotheses)
    """
    refs = [normalizer(r) for r in refs_raw]
    hyps = [normalizer(h) for h in hyps_raw]
    return score(refs, hyps), refs, hyps


def repeated_ngrams(words: Sequence[str], n: int = 5) -> int:
    """Number of word n-grams in ``words`` that repeat an earlier n-gram of the same text.

    A hallucination loop ("or a like or a like or a like ...") scores high; normal speech scores
    0 or close to it. ``n`` = 5 follows the WhisperX paper's repetition measure.
    """
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return len(grams) - len(set(grams))
