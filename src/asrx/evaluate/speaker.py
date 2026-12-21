"""Speaker metrics: DER (pyannote.metrics) and cpWER (meeteval).

* **DER** — diarization error rate of the diarization turns against the reference turns (union of each
  speaker's word intervals, DESIGN decision 12), scored over the whole recording, no collar, overlap
  included (the strict setting). Components are summed over meetings for the corpus figure.
* **cpWER** — concatenated minimum-permutation WER: all words of each reference speaker and of each
  hypothesis speaker are concatenated, hypothesis speakers are mapped to reference speakers to minimize
  errors, and the WER is computed under that mapping. Words attributed to the wrong speaker count as errors.
"""

from __future__ import annotations

from typing import Iterable

from asrx.text import get_normalizer

Turn = tuple[float, float, str]


def diarization_error(ref_turns: Iterable[Turn], hyp_turns: Iterable[Turn], duration: float,
                      collar: float = 0.0, skip_overlap: bool = False,
                      uem: Iterable[tuple[float, float]] | None = None) -> dict:
    """DER components (seconds) for one recording, over ``uem`` intervals if given (else the whole recording)."""
    from pyannote.core import Annotation, Segment, Timeline
    from pyannote.metrics.diarization import DiarizationErrorRate

    def annotation(turns: Iterable[Turn]) -> Annotation:
        ann = Annotation()
        for i, (s, e, spk) in enumerate(turns):
            if e > s:
                ann[Segment(s, e), i] = spk
        return ann

    metric = DiarizationErrorRate(collar=collar, skip_overlap=skip_overlap)
    scored = Timeline([Segment(s, e) for s, e in uem]) if uem is not None else Timeline([Segment(0, duration)])
    d = metric(annotation(ref_turns), annotation(hyp_turns), uem=scored, detailed=True)
    return {"der": d["diarization error rate"], "missed": d["missed detection"],
            "false_alarm": d["false alarm"], "confusion": d["confusion"], "total": d["total"]}


def aggregate_der(per_meeting: dict[str, dict]) -> dict:
    keys = ("missed", "false_alarm", "confusion", "total")
    s = {k: sum(m[k] for m in per_meeting.values()) for k in keys}
    s["der"] = (s["missed"] + s["false_alarm"] + s["confusion"]) / s["total"]
    for k in ("missed", "false_alarm", "confusion"):
        s[f"{k}_rate"] = s[k] / s["total"]
    return s


def cp_wer(ref_by_speaker: dict[str, str], hyp_by_speaker: dict[str, str], normalization: str = "standard",
           language: str = "en") -> dict:
    """cpWER for one recording; texts are normalized per speaker before scoring."""
    from meeteval.wer import cp_word_error_rate

    norm = get_normalizer(language, normalization)
    ref = {s: norm(t) for s, t in ref_by_speaker.items()}
    hyp = {s: norm(t) for s, t in hyp_by_speaker.items()} or {"none": ""}
    r = cp_word_error_rate(ref, hyp)
    return {"cpwer": r.error_rate, "errors": r.errors, "length": r.length, "insertions": r.insertions,
            "deletions": r.deletions, "substitutions": r.substitutions, "missed_speaker": r.missed_speaker,
            "falarm_speaker": r.falarm_speaker, "scored_speaker": r.scored_speaker}


def aggregate_cpwer(per_meeting: dict[str, dict]) -> dict:
    errors = sum(m["errors"] for m in per_meeting.values())
    length = sum(m["length"] for m in per_meeting.values())
    return {"cpwer": errors / length, "errors": errors, "length": length}


def words_by_speaker(words: Iterable[dict]) -> dict[str, str]:
    """Concatenate hypothesis words (dicts with ``word`` and ``speaker``) per speaker, in time order.

    A word without a start time (whisperx leaves digits unaligned) keeps its place by taking the
    previous word's start.
    """
    keyed, last = [], 0.0
    for i, w in enumerate(words):
        last = w["start"] if w.get("start") is not None else last
        keyed.append((last, i, w))
    out: dict[str, list[str]] = {}
    for _, _, w in sorted(keyed, key=lambda x: (x[0], x[1])):
        out.setdefault(w.get("speaker") or "UNKNOWN", []).append(w["word"])
    return {s: " ".join(ws) for s, ws in out.items()}
