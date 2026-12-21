"""End-to-end WhisperX pipeline (system B): audio -> word-timed, speaker-attributed transcript.

    audio -> VAD frame scores -> Cut & Merge chunks -> batched Whisper (no previous text, no timestamps)
          -> CTC forced alignment per chunk -> diarization -> word->speaker -> turns

Every stage is timed. VAD scores and diarization turns can be passed in (cached from an earlier run on
the same recording), so the chunk-size and batch-size ablations redo only Cut & Merge, decoding and
alignment; the timings of reused stages are then reported as ``0`` with ``cached`` listing them.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Mapping

import numpy as np
import torch

from asrx.align import CTCAligner
from asrx.audio import SAMPLE_RATE
from asrx.cut_merge import chunk_audio, cut_and_merge
from asrx.diarize import PyannoteDiarizer, Turn, assign_speakers, group_turns
from asrx.transcribe import LoopGuard, WhisperTranscriber, default_device
from asrx.vad import FrameScores, load_vad


def _sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


class WhisperXPipeline:
    """Loads each model on first use and runs the stages on one recording at a time."""

    def __init__(self, cfg: Mapping[str, Any], model_id: str | None = None, device: str | None = None,
                 token: str | None = None, batch_size: int | None = None, diarize: bool | None = None) -> None:
        self.cfg = cfg
        self.model_id = model_id or cfg["model"]["base"]
        self.device = device or default_device()
        self.token = token
        self.batch_size = int(batch_size or cfg["decoding"]["batch_size"])
        self.diarize = bool(cfg["diarize"]["enabled"] if diarize is None else diarize)
        self._vad = self._transcriber = self._aligner = self._diarizer = None

    # models are loaded lazily so cached stages never load theirs
    @property
    def vad(self):
        if self._vad is None:
            self._vad = load_vad(self.cfg["vad"], device=self.device, token=self.token)
        return self._vad

    @property
    def transcriber(self) -> WhisperTranscriber:
        if self._transcriber is None:
            guard = LoopGuard.from_config(self.cfg["decoding"].get("loop_guard"))
            self._transcriber = WhisperTranscriber(self.model_id, language=self.cfg["language"],
                                                   task=self.cfg["task"], device=self.device, loop_guard=guard)
        return self._transcriber

    @property
    def aligner(self) -> CTCAligner:
        if self._aligner is None:
            self._aligner = CTCAligner(self.cfg["align"]["model"], device=self.device)
        return self._aligner

    @property
    def diarizer(self) -> PyannoteDiarizer:
        if self._diarizer is None:
            d = self.cfg["diarize"]
            self._diarizer = PyannoteDiarizer(d["model"], token=self.token, device=self.device,
                                              min_speakers=d.get("min_speakers"), max_speakers=d.get("max_speakers"))
        return self._diarizer

    def load_models(self) -> None:
        """Load every model now, so that model loading is not counted in the stage timings."""
        _ = self.vad, self.transcriber, self.aligner
        if self.diarize:
            _ = self.diarizer

    def run(self, audio: np.ndarray, vad_scores: FrameScores | None = None,
            diarization: list[Turn] | None = None,
            on_stage: Callable[[str], None] | None = None) -> dict:
        """Transcribe one recording. Returns words, turns, chunks, VAD scores, diarization and timings."""
        timings: dict[str, float] = {}
        cached: list[str] = []

        def notify(name: str) -> None:
            if on_stage is not None:
                on_stage(name)

        def timed(name, fn):
            notify(name)
            _sync(self.device)
            t0 = time.perf_counter()
            out = fn()
            _sync(self.device)
            timings[name] = time.perf_counter() - t0
            return out

        if vad_scores is None:
            vad_scores = timed("vad", lambda: self.vad(audio))
        else:
            notify("vad")
            timings["vad"], cached = 0.0, cached + ["vad"]
        chunks = timed("cut_merge", lambda: cut_and_merge(vad_scores, self.cfg["vad"], self.cfg["cut_merge"]))
        pieces = chunk_audio(audio, chunks)

        dec = self.cfg["decoding"]
        num_beams = 1 if dec["strategy"] == "greedy" else int(dec["num_beams"])

        def transcribe():
            out = []
            for i in range(0, len(pieces), self.batch_size):
                out += self.transcriber.transcribe_batch(pieces[i : i + self.batch_size], num_beams=num_beams,
                                                         max_new_tokens=int(dec["max_new_tokens"]))
            return out

        texts = timed("transcribe", transcribe)

        def align():
            words = []
            for c, piece, tr in zip(chunks, pieces, texts):
                for w in self.aligner.align_chunk(piece, tr.text.split(), offset=c.start):
                    words.append(w.to_dict())
            return words

        words = timed("align", align)

        turns_out: list[dict] = []
        if self.diarize:
            if diarization is None:
                diarization = timed("diarize", lambda: self.diarizer(audio))
            else:
                notify("diarize")
                timings["diarize"], cached = 0.0, cached + ["diarize"]

            def assign():
                class _W:  # light view with attribute access for assign_speakers
                    __slots__ = ("start", "end")

                    def __init__(self, d):
                        self.start, self.end = d["start"], d["end"]

                for w, spk in zip(words, assign_speakers([_W(w) for w in words], diarization)):
                    w["speaker"] = spk
                return group_turns(words)

            turns_out = timed("assign", assign)

        duration = len(audio) / SAMPLE_RATE
        return {
            "duration": duration,
            "text": " ".join(t.text for t in texts if t.text),
            "words": words,
            "turns": turns_out,
            "chunks": [dict(c.to_dict(), text=t.text, avg_logprob=round(t.avg_logprob, 4))
                       for c, t in zip(chunks, texts)],
            "diarization": [t.to_list() for t in diarization] if diarization else [],
            "vad_scores": vad_scores,
            "timings": {k: round(v, 3) for k, v in timings.items()},
            "cached_stages": cached,
            "settings": {"model_id": self.model_id, "batch_size": self.batch_size, "num_beams": num_beams,
                         "vad_backend": self.cfg["vad"]["backend"], "max_dur": self.cfg["cut_merge"]["max_dur"],
                         "merge_tau": self.cfg["cut_merge"]["merge_tau"], "align_model": self.cfg["align"]["model"],
                         "diarize": self.diarize},
        }
