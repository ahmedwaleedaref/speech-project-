"""Long-form metrics for one meeting: WER/IER, repeated 5-grams, word-segmentation precision/recall.

* **WER / IER** — the hypothesis (all words in time order) against the turn-ordered meeting reference,
  both normalized; IER is the insertion rate (insertions / reference words), as in the paper's tables.
* **5-Dup** — repeated word 5-grams in the normalized hypothesis (paper: "the number of 5-gram word
  duplicates within the predicted transcript"). The reference's own count is reported next to it, since
  conversation repeats itself too ("yeah yeah yeah yeah yeah").
* **Word segmentation P/R** — paper: a true positive is a predicted word that matches a reference word
  exactly and lies within a 200 ms collar of it. We read "within a collar" as both boundaries:
  ``|start_hyp - start_ref| <= collar`` and ``|end_hyp - end_ref| <= collar``. Words are normalized one
  by one (a word the normalizer deletes, e.g. a filler under ``standard``, is left out on both sides);
  matching is one-to-one, each hypothesis word taking the unmatched reference word with the closest start.
* **UEM** — for references that transcribe only part of a recording (SADA), scoring is limited to the
  transcribed regions: hypothesis words count only if their midpoint lies inside a scored interval
  (:func:`words_in_uem`), and DER is computed over the same intervals (DESIGN decision 53).
"""

from __future__ import annotations

import bisect
from collections import defaultdict
from typing import Iterable, Sequence

from asrx.evaluate.metrics import repeated_ngrams, score
from asrx.text import get_normalizer

TimedWord = tuple[str, float, float]
Interval = tuple[float, float]


def normalize(text: str, normalization: str = "standard", language: str = "en") -> str:
    return get_normalizer(language, normalization)(text)


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Sorted union of intervals (touching or overlapping ones are merged; empty ones dropped)."""
    out: list[list[float]] = []
    for s, e in sorted((float(s), float(e)) for s, e in intervals if e > s):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def subtract_intervals(keep: Iterable[Interval], remove: Iterable[Interval]) -> list[Interval]:
    """``keep`` minus ``remove`` (both any intervals), as a sorted list of disjoint intervals."""
    out = merge_intervals(keep)
    for rs, re_ in merge_intervals(remove):
        nxt = []
        for s, e in out:
            if re_ <= s or rs >= e:
                nxt.append((s, e))
                continue
            if s < rs:
                nxt.append((s, rs))
            if re_ < e:
                nxt.append((re_, e))
        out = nxt
    return out


def in_intervals(t: float, intervals: Sequence[Interval]) -> bool:
    """Whether time ``t`` lies in one of the sorted, disjoint ``intervals``."""
    i = bisect.bisect_right([s for s, _ in intervals], t) - 1
    return i >= 0 and t <= intervals[i][1]


def words_in_uem(words: Sequence[dict], uem: Sequence[Interval]) -> list[dict]:
    """Hypothesis words (dicts with ``start``/``end``) whose midpoint lies inside the UEM. A word without times
    takes the previous word's time (as in :func:`asrx.evaluate.speaker.words_by_speaker`)."""
    out, last = [], 0.0
    for w in words:
        if w.get("start") is not None:
            last = (w["start"] + (w["end"] if w.get("end") is not None else w["start"])) / 2
        if in_intervals(last, uem):
            out.append(w)
    return out


def normalize_timed_words(words: Iterable[TimedWord], normalization: str = "standard",
                          language: str = "en") -> list[TimedWord]:
    """Normalize each word on its own and drop the ones that normalize to nothing."""
    out = []
    for text, start, end in words:
        norm = normalize(text, normalization, language)
        if norm:
            out.append((norm, float(start), float(end)))
    return out


def word_segmentation(hyp: Sequence[TimedWord], ref: Sequence[TimedWord], collar: float = 0.2) -> dict:
    """Precision/recall of normalized timed words; see the module docstring for the matching rule."""
    index: dict[str, list[tuple[float, float, int]]] = defaultdict(list)
    for i, (text, start, end) in enumerate(ref):
        index[text].append((start, end, i))
    for entries in index.values():
        entries.sort()
    starts = {text: [e[0] for e in entries] for text, entries in index.items()}

    used: set[int] = set()
    tp = 0
    for text, start, end in sorted(hyp, key=lambda w: w[1]):
        entries = index.get(text)
        if not entries:
            continue
        lo = bisect.bisect_left(starts[text], start - collar)
        hi = bisect.bisect_right(starts[text], start + collar)
        best = None
        for r_start, r_end, i in entries[lo:hi]:
            if i in used or abs(r_end - end) > collar:
                continue
            if best is None or abs(r_start - start) < abs(best[0] - start):
                best = (r_start, i)
        if best is not None:
            used.add(best[1])
            tp += 1
    n_hyp, n_ref = len(hyp), len(ref)
    precision = tp / n_hyp if n_hyp else float("nan")
    recall = tp / n_ref if n_ref else float("nan")
    return {"precision": precision, "recall": recall, "true_positives": tp, "hyp_words": n_hyp, "ref_words": n_ref}


def text_metrics(ref_text: str, hyp_text: str, normalization: str = "standard", ngram: int = 5,
                 language: str = "en") -> dict:
    """WER, S/D/I rates (IER = ``ins_rate``), CER and repeated n-grams for one meeting."""
    ref, hyp = normalize(ref_text, normalization, language), normalize(hyp_text, normalization, language)
    s = score([ref], [hyp])
    return {
        "wer": s["wer"], "ier": s["ins_rate"], "sub_rate": s["sub_rate"], "del_rate": s["del_rate"],
        "cer": s["cer"], "hits": s["hits"], "substitutions": s["substitutions"], "deletions": s["deletions"],
        "insertions": s["insertions"], "ref_words": s["ref_words"], "hyp_words": len(hyp.split()),
        f"repeated_{ngram}grams": repeated_ngrams(hyp.split(), ngram),
        f"ref_repeated_{ngram}grams": repeated_ngrams(ref.split(), ngram),
    }


def aggregate_text_metrics(per_meeting: dict[str, dict], ngram: int = 5) -> dict:
    """Corpus-level rates over meetings (errors summed, divided by total reference words)."""
    total = {k: sum(m[k] for m in per_meeting.values())
             for k in ("hits", "substitutions", "deletions", "insertions", "ref_words", "hyp_words",
                       f"repeated_{ngram}grams", f"ref_repeated_{ngram}grams")}
    n = total["ref_words"]
    total["wer"] = (total["substitutions"] + total["deletions"] + total["insertions"]) / n
    total["ier"] = total["insertions"] / n
    total["sub_rate"] = total["substitutions"] / n
    total["del_rate"] = total["deletions"] / n
    return total


def aggregate_segmentation(per_meeting: dict[str, dict]) -> dict:
    tp = sum(m["true_positives"] for m in per_meeting.values())
    n_hyp = sum(m["hyp_words"] for m in per_meeting.values())
    n_ref = sum(m["ref_words"] for m in per_meeting.values())
    return {"precision": tp / n_hyp if n_hyp else float("nan"), "recall": tp / n_ref if n_ref else float("nan"),
            "true_positives": tp, "hyp_words": n_hyp, "ref_words": n_ref}
