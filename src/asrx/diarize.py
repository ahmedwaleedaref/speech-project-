"""Speaker diarization (pyannote/speaker-diarization-3.1), word-to-speaker assignment and turns.

The paper does not specify the assignment; we follow the usual WhisperX approach: a word gets the
speaker whose diarization turns overlap it the most. A word that overlaps no turn (diarization missed
that stretch) gets the speaker of the nearest turn. Consecutive words of the same speaker form a turn,
split where the pause between words exceeds ``max_gap_s``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from asrx.audio import SAMPLE_RATE
from asrx.vad import GatedModelError, gated_model_message


@dataclass(frozen=True)
class Turn:
    start: float
    end: float
    speaker: str

    def to_list(self) -> list:
        return [round(self.start, 3), round(self.end, 3), self.speaker]


class PyannoteDiarizer:
    def __init__(self, model_id: str = "pyannote/speaker-diarization-3.1", token: str | None = None,
                 device: str | torch.device = "cpu", min_speakers: int | None = None,
                 max_speakers: int | None = None) -> None:
        from pyannote.audio import Pipeline

        try:
            pipeline = Pipeline.from_pretrained(model_id, token=token)
        except Exception as exc:  # gated repo or bad token: report, never work around
            raise GatedModelError(gated_model_message(model_id, token, exc)) from exc
        if pipeline is None:
            raise GatedModelError(gated_model_message(model_id, token))
        self.pipeline = pipeline.to(torch.device(device))
        self.model_id = model_id
        self.kwargs = {k: v for k, v in (("min_speakers", min_speakers), ("max_speakers", max_speakers)) if v}

    def __call__(self, audio: np.ndarray) -> list[Turn]:
        waveform = torch.from_numpy(audio.astype(np.float32))[None]
        out = self.pipeline({"waveform": waveform, "sample_rate": SAMPLE_RATE}, **self.kwargs)
        annotation = getattr(out, "speaker_diarization", out)  # pyannote 4 returns a DiarizeOutput
        return [Turn(float(seg.start), float(seg.end), str(spk))
                for seg, _, spk in annotation.itertracks(yield_label=True)]


def assign_speakers(words: Sequence[Any], turns: Sequence[Turn]) -> list[str | None]:
    """Speaker label for each word (objects with ``start``/``end``): largest overlap, else nearest turn."""
    if not turns:
        return [None] * len(words)
    speakers = sorted({t.speaker for t in turns})
    idx = {s: i for i, s in enumerate(speakers)}
    starts = np.array([t.start for t in turns])
    ends = np.array([t.end for t in turns])
    spk = np.array([idx[t.speaker] for t in turns])
    out: list[str | None] = []
    for w in words:
        overlap = np.minimum(ends, w.end) - np.maximum(starts, w.start)
        per_speaker = np.bincount(spk, weights=np.clip(overlap, 0, None), minlength=len(speakers))
        if per_speaker.max() > 0:
            out.append(speakers[int(per_speaker.argmax())])
        else:
            distance = np.maximum(starts - w.end, w.start - ends)  # gap between word and each turn
            out.append(speakers[int(spk[np.argmin(distance)])])
    return out


def group_turns(words: Sequence[dict], max_gap_s: float = 2.0) -> list[dict]:
    """Group consecutive words (dicts with word/start/end/speaker) into speaker turns."""
    turns: list[dict] = []
    for w in words:
        if turns and turns[-1]["speaker"] == w["speaker"] and w["start"] - turns[-1]["end"] <= max_gap_s:
            t = turns[-1]
            t["end"] = max(t["end"], w["end"])
            t["words"].append(w)
        else:
            turns.append({"speaker": w["speaker"], "start": w["start"], "end": w["end"], "words": [w]})
    for t in turns:
        t["text"] = " ".join(w["word"] for w in t["words"])
    return turns
