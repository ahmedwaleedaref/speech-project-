"""Error analysis of two systems on the same segments: confusions, per-group WER, loops, segment changes.

All functions take *normalized* texts (see :mod:`asrx.text.normalize_en`). Used to compare the zero-shot
baseline with the fine-tuned model on the AMI test segments (Phase 3).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Callable, Iterable, Mapping, Sequence

import jiwer

from asrx.evaluate.metrics import repeated_ngrams, word_error_counts


def confusions(refs: Sequence[str], hyps: Sequence[str]) -> dict[str, Counter]:
    """Count substitution pairs, deleted words and inserted words over all segments.

    Substitution chunks of unequal length cannot happen in a Levenshtein alignment, so each
    substituted reference word pairs with the hypothesis word at the same offset.

    Returns:
        ``{"substitutions": Counter[(ref, hyp)], "deletions": Counter[word], "insertions": Counter[word]}``
    """
    subs: Counter = Counter()
    dels: Counter = Counter()
    ins: Counter = Counter()
    out = jiwer.process_words(list(refs), list(hyps))
    for ref, hyp, chunks in zip(out.references, out.hypotheses, out.alignments):
        for c in chunks:
            if c.type == "substitute":
                for i, j in zip(range(c.ref_start_idx, c.ref_end_idx), range(c.hyp_start_idx, c.hyp_end_idx)):
                    subs[(ref[i], hyp[j])] += 1
            elif c.type == "delete":
                dels.update(ref[c.ref_start_idx : c.ref_end_idx])
            elif c.type == "insert":
                ins.update(hyp[c.hyp_start_idx : c.hyp_end_idx])
    return {"substitutions": subs, "deletions": dels, "insertions": ins}


def top(counter: Counter, n: int) -> list[list]:
    """The ``n`` most common entries as JSON-friendly ``[item, count]`` lists (pairs joined by ' -> ')."""
    return [[" -> ".join(k) if isinstance(k, tuple) else k, v] for k, v in counter.most_common(n)]


def group_wer(keys: Sequence[str], refs: Sequence[str], hyps: Sequence[str]) -> dict[str, dict]:
    """Corpus-level WER and S/D/I rates per group (segments sharing a key)."""
    idx: dict[str, list[int]] = defaultdict(list)
    for i, k in enumerate(keys):
        idx[k].append(i)
    out = {}
    for k in sorted(idx):
        r = [refs[i] for i in idx[k]]
        if not any(x.strip() for x in r):
            continue  # no reference words: WER undefined
        s = word_error_counts(r, [hyps[i] for i in idx[k]])
        out[k] = {"segments": len(idx[k]), "ref_words": s["ref_words"],
                  **{m: s[m] for m in ("wer", "sub_rate", "del_rate", "ins_rate")}}
    return out


def segment_errors(refs: Sequence[str], hyps: Sequence[str]) -> list[int]:
    """Word errors (S + D + I) of each segment."""
    out = jiwer.process_words(list(refs), list(hyps))
    return [sum(c.ref_end_idx - c.ref_start_idx if c.type in ("substitute", "delete") else
                c.hyp_end_idx - c.hyp_start_idx if c.type == "insert" else 0 for c in chunks)
            for chunks in out.alignments]


def segment_changes(errors_a: Sequence[int], errors_b: Sequence[int]) -> dict[str, int]:
    """How many segments got better, worse or stayed equal going from system A to system B."""
    better = sum(b < a for a, b in zip(errors_a, errors_b))
    worse = sum(b > a for a, b in zip(errors_a, errors_b))
    return {"better": better, "worse": worse, "equal": len(errors_a) - better - worse,
            "errors_removed_in_better": sum(a - b for a, b in zip(errors_a, errors_b) if b < a),
            "errors_added_in_worse": sum(b - a for a, b in zip(errors_a, errors_b) if b > a)}


def looping(hyps_raw: Iterable[str], min_repeats: int) -> list[bool]:
    """Whether each raw hypothesis is a repetition loop (at least ``min_repeats`` repeated 5-grams)."""
    return [repeated_ngrams(h.split()) >= min_repeats for h in hyps_raw]


def compare_systems(rows_a: Mapping[str, dict], rows_b: Mapping[str, dict], normalizer: Callable[[str], str],
                    group_fns: Mapping[str, Callable[[dict], str]], min_repeats: int = 5, n_top: int = 20) -> dict:
    """Full comparison of system A (baseline) and B on the same segments (rows keyed by audio id).

    Each row needs ``ref``, ``hyp`` and whatever ``group_fns`` read. Returns per-system confusions,
    per-group WER, loop counts, plus segment-level changes from A to B.
    """
    if rows_a.keys() != rows_b.keys():
        raise ValueError("the two systems cover different segments")
    ids = sorted(rows_a)
    refs = [normalizer(rows_a[k]["ref"]) for k in ids]
    out: dict[str, object] = {"segments": len(ids)}
    errors = {}
    for name, rows in (("a", rows_a), ("b", rows_b)):
        hyps = [normalizer(rows[k]["hyp"]) for k in ids]
        conf = confusions(refs, hyps)
        loops = looping([rows[k]["hyp"] for k in ids], min_repeats)
        errors[name] = segment_errors(refs, hyps)
        out[name] = {
            "overall": {m: v for m, v in word_error_counts(refs, hyps).items()},
            "top_substitutions": top(conf["substitutions"], n_top),
            "top_deletions": top(conf["deletions"], n_top),
            "top_insertions": top(conf["insertions"], n_top),
            "distinct_substitution_pairs": len(conf["substitutions"]),
            "looping_segments": sum(loops),
            "words_in_looping_segments": sum(len(rows[k]["hyp"].split()) for k, l in zip(ids, loops) if l),
            "by_group": {g: group_wer([fn(rows_a[k]) for k in ids], refs, hyps) for g, fn in group_fns.items()},
        }
    out["changes_a_to_b"] = segment_changes(errors["a"], errors["b"])
    return out
