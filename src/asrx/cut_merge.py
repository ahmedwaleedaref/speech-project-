"""VAD Cut & Merge (paper §2.2): speech probabilities -> chunks of at most ~30 s for batched Whisper.

1. **Binarize with hysteresis** (smoothing stage). A segment starts when the speech probability rises
   above ``onset`` and ends when it falls below ``offset`` (onset > offset, so brief dips do not split it).
2. **Min-cut.** Once an active segment reaches ``max_dur``, it is cut at the frame with the lowest speech
   probability between ``start + max_dur/2`` and ``start + max_dur``, and a new segment starts there.
   This follows the paper's text; its Listing 1 searches ``[i + max_len//2, i + max_len]`` from the
   current frame ``i`` instead of from ``start`` (see DESIGN.md).
3. **Decision stage.** Gaps shorter than ``min_duration_off`` are filled (unless that would make a
   segment longer than ``max_dur``), then segments shorter than ``min_duration_on`` are dropped.
4. **Merge.** Consecutive segments are merged into one chunk while the chunk's span (first start to
   last end, gaps included) stays at most ``tau``. The chunk's audio is the continuous span.

``max_dur`` and ``tau`` are independent, as in the paper: with ``tau`` = 15 a single segment can
still be up to ``max_dur`` = 30 s long and forms a chunk of its own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from asrx.audio import SAMPLE_RATE
from asrx.vad import FrameScores


@dataclass(frozen=True)
class Segment:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Chunk:
    """A span of audio sent to Whisper as one input; ``segments`` are the VAD segments inside it."""

    start: float
    end: float
    segments: list[Segment] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict:
        return {"start": round(self.start, 3), "end": round(self.end, 3),
                "segments": [[round(s.start, 3), round(s.end, 3)] for s in self.segments]}


def hysteresis_with_min_cut(probs: np.ndarray, onset: float, offset: float, max_len: int) -> list[tuple[int, int]]:
    """Active regions as ``(start_frame, end_frame)`` pairs, none longer than ``max_len`` frames.

    ``end_frame`` is the first frame below ``offset`` (pyannote's convention), or the cut frame.
    """
    regions: list[tuple[int, int]] = []
    if len(probs) == 0:
        return regions
    active = bool(probs[0] > onset)
    start = 0
    for i in range(1, len(probs)):
        if active:
            if i - start >= max_len:
                lo, hi = start + max_len // 2, start + max_len
                cut = lo + int(np.argmin(probs[lo:hi]))
                regions.append((start, cut))
                start = cut
            elif probs[i] < offset:
                regions.append((start, i))
                active = False
        elif probs[i] > onset:
            start = i
            active = True
    if active:
        regions.append((start, len(probs) - 1))
    return regions


def binarize(scores: FrameScores, onset: float = 0.767, offset: float = 0.377,
             min_duration_on: float = 0.136, min_duration_off: float = 0.067,
             max_dur: float = 30.0) -> list[Segment]:
    """Speech segments (seconds) from frame scores: hysteresis, min-cut, gap filling, short-segment removal."""
    max_len = max(2, int(round(max_dur / scores.step)))
    t = scores.times()
    segs = [Segment(float(t[a]), float(t[b])) for a, b in hysteresis_with_min_cut(scores.probs, onset, offset, max_len)]

    filled: list[Segment] = []
    for seg in segs:
        if filled and seg.start - filled[-1].end < min_duration_off and seg.end - filled[-1].start <= max_dur:
            filled[-1] = Segment(filled[-1].start, seg.end)
        else:
            filled.append(seg)
    return [s for s in filled if s.duration >= min_duration_on]


def merge(segments: list[Segment], tau: float = 30.0) -> list[Chunk]:
    """Greedily group consecutive segments into chunks whose span (gaps included) is at most ``tau``."""
    chunks: list[Chunk] = []
    for seg in segments:
        if chunks and seg.end - chunks[-1].start <= tau:
            chunks[-1].end = seg.end
            chunks[-1].segments.append(seg)
        else:
            chunks.append(Chunk(seg.start, seg.end, [seg]))
    return chunks


def cut_and_merge(scores: FrameScores, vad_cfg: Mapping[str, Any], cm_cfg: Mapping[str, Any]) -> list[Chunk]:
    """Binarize with the VAD thresholds from ``vad_cfg`` and merge with ``cm_cfg`` (``max_dur``, ``merge_tau``)."""
    segments = binarize(scores, onset=float(vad_cfg["onset"]), offset=float(vad_cfg["offset"]),
                        min_duration_on=float(vad_cfg["min_duration_on"]),
                        min_duration_off=float(vad_cfg["min_duration_off"]),
                        max_dur=float(cm_cfg["max_dur"]))
    return merge(segments, tau=float(cm_cfg["merge_tau"]))


def chunk_audio(audio: np.ndarray, chunks: list[Chunk], sr: int = SAMPLE_RATE) -> list[np.ndarray]:
    """The audio of each chunk (continuous span from its start to its end)."""
    return [audio[max(0, int(round(c.start * sr))) : int(round(c.end * sr))] for c in chunks]
