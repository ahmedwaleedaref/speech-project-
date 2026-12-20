"""Word timestamps by CTC forced alignment (paper §2.4) with torchaudio's wav2vec2 and ``forced_align``.

For every chunk:

1. The wav2vec2 model (``WAV2VEC2_ASR_BASE_960H``, letters A–Z and the apostrophe) gives per-frame
   log-probabilities over its characters (one frame per 20 ms).
2. Each Whisper word is reduced to the characters the model knows (uppercased; punctuation, digits and
   hyphens dropped). The characters of all words form the target sequence.
3. ``torchaudio.functional.forced_align`` finds the most likely frame path (Viterbi) through the targets;
   ``merge_tokens`` turns it into one span per character.
4. A word's start/end are the start of its first and the end of its last character; its score is the
   mean probability of its characters.

Words with no known character (e.g. "2020", "%") cannot be aligned. The paper gives such characters
"the timestamp from the next nearest phoneme"; we give such a word the gap between its aligned
neighbours (previous word's end to next word's start, or the chunk edge), flagged ``aligned=False``.
If the chunk is too short for its characters (the alignment is impossible), all its words are spread
over the chunk in proportion to their length, also flagged ``aligned=False``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torchaudio
import torchaudio.functional as F

from asrx.audio import SAMPLE_RATE


@dataclass
class WordTiming:
    word: str
    start: float
    end: float
    score: float | None
    aligned: bool

    def to_dict(self) -> dict:
        d = asdict(self)
        d["start"], d["end"] = round(self.start, 3), round(self.end, 3)
        d["score"] = None if self.score is None else round(self.score, 4)
        return d


def word_tokens(word: str, dictionary: dict[str, int], skip: tuple[str, ...] = ("-", "|")) -> list[int]:
    """Token ids of the characters of ``word`` that the CTC model knows."""
    return [dictionary[c] for c in word.upper() if c in dictionary and c not in skip]


def _fill_unaligned(timings: list[WordTiming | None], words: list[str], chunk_start: float,
                    chunk_end: float) -> list[WordTiming]:
    """Give each unaligned word the gap between its aligned neighbours (or the chunk edges)."""
    out: list[WordTiming] = []
    for i, t in enumerate(timings):
        if t is not None:
            out.append(t)
            continue
        prev_end = next((timings[j].end for j in range(i - 1, -1, -1) if timings[j] is not None), chunk_start)
        next_start = next((timings[j].start for j in range(i + 1, len(timings)) if timings[j] is not None), chunk_end)
        out.append(WordTiming(words[i], prev_end, max(prev_end, next_start), None, False))
    return out


def _proportional(words: list[str], chunk_start: float, chunk_end: float) -> list[WordTiming]:
    lengths = np.array([max(len(w), 1) for w in words], dtype=float)
    edges = chunk_start + (chunk_end - chunk_start) * np.concatenate([[0], np.cumsum(lengths)]) / lengths.sum()
    return [WordTiming(w, float(edges[i]), float(edges[i + 1]), None, False) for i, w in enumerate(words)]


def align_words(log_probs: torch.Tensor, frame_s: float, words: list[str], dictionary: dict[str, int],
                blank: int = 0, offset: float = 0.0, chunk_duration: float | None = None) -> list[WordTiming]:
    """Align ``words`` to a chunk's CTC log-probabilities ``(frames, classes)``.

    Args:
        frame_s: seconds per emission frame.
        offset: chunk start time in the recording; all returned times include it.
        chunk_duration: chunk length in seconds (default ``frames * frame_s``).
    """
    if not words:
        return []
    chunk_end = offset + (chunk_duration if chunk_duration is not None else log_probs.shape[0] * frame_s)
    per_word = [word_tokens(w, dictionary) for w in words]
    targets = [t for toks in per_word for t in toks]
    if not targets:
        return _fill_unaligned([None] * len(words), words, offset, chunk_end)
    try:
        path, scores = F.forced_align(log_probs[None].float().cpu(), torch.tensor([targets], dtype=torch.int32),
                                      blank=blank)
    except RuntimeError:  # fewer frames than the targets need
        return _proportional(words, offset, chunk_end)
    spans = F.merge_tokens(path[0], scores[0].exp())
    if len(spans) != len(targets):
        return _proportional(words, offset, chunk_end)

    timings: list[WordTiming | None] = []
    k = 0
    for w, toks in zip(words, per_word):
        if not toks:
            timings.append(None)
            continue
        ws = spans[k : k + len(toks)]
        k += len(toks)
        timings.append(WordTiming(w, offset + ws[0].start * frame_s, offset + ws[-1].end * frame_s,
                                  float(np.mean([s.score for s in ws])), True))
    return _fill_unaligned(timings, words, offset, chunk_end)


class CTCAligner:
    """wav2vec2 CTC model from a torchaudio pipeline bundle."""

    def __init__(self, bundle: str = "WAV2VEC2_ASR_BASE_960H", device: str | torch.device = "cpu") -> None:
        b = getattr(torchaudio.pipelines, bundle)
        if b.sample_rate != SAMPLE_RATE:
            raise ValueError(f"{bundle} expects {b.sample_rate} Hz audio")
        self.device = torch.device(device)
        self.model = b.get_model().to(self.device).eval()
        labels = b.get_labels()
        self.dictionary = {c: i for i, c in enumerate(labels)}
        self.blank = 0
        self.bundle = bundle

    @torch.inference_mode()
    def emissions(self, audio: np.ndarray) -> tuple[torch.Tensor, float]:
        """``(frames, classes)`` log-probabilities on CPU and the seconds per frame."""
        wave = torch.from_numpy(audio.astype(np.float32))[None].to(self.device)
        logits, _ = self.model(wave)
        log_probs = torch.log_softmax(logits[0].float(), dim=-1).cpu()
        return log_probs, len(audio) / SAMPLE_RATE / log_probs.shape[0]

    def align_chunk(self, audio: np.ndarray, words: list[str], offset: float) -> list[WordTiming]:
        if not words:
            return []
        log_probs, frame_s = self.emissions(audio)
        return align_words(log_probs, frame_s, words, self.dictionary, self.blank, offset,
                           chunk_duration=len(audio) / SAMPLE_RATE)
