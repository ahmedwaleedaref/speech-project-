"""Frame-level speech probability (paper §2.1): pyannote/segmentation-3.0, or Silero VAD.

pyannote/segmentation-3.0 is a *powerset* model: for every ~17 ms frame it outputs log-probabilities
over 7 classes, {no speaker, spk1, spk2, spk3, spk1+2, spk1+3, spk2+3}. Class 0 is the empty set, so
the speech probability is ``1 - P(class 0)``, whatever the number of speakers.

The model sees 10 s windows. We slide the window over the whole recording (1 s step) and average the
overlapping frame scores with Hamming weights (frames near a window's edge have less context, so they
count less). This windowing and aggregation is our own code; pyannote is used only for the forward pass.

The Silero backend (ONNX model, 32 ms frames) is used only when ``vad.backend: silero`` is configured.
It is not an automatic fallback: if the gated pyannote model cannot be loaded, we stop and say which
model page to accept.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import torch

from asrx.audio import SAMPLE_RATE


class GatedModelError(RuntimeError):
    """A gated Hugging Face model could not be loaded (token missing or conditions not accepted)."""


def refused_repo(exc: BaseException | None) -> str | None:
    """The Hugging Face repo named in a download error (or its causes), e.g. a dependency of a pipeline."""
    import re

    seen = 0
    while exc is not None and seen < 10:
        m = re.search(r"huggingface\.co/([\w.-]+/[\w.-]+)/resolve/", str(exc))
        if m:
            return m.group(1)
        exc, seen = exc.__cause__ or exc.__context__, seen + 1
    return None


def gated_model_message(model_id: str, token: str | None, exc: BaseException | None = None) -> str:
    repo = refused_repo(exc)
    if repo and repo != model_id and token:
        return (f"Could not load {model_id}: it needs files from the gated repo {repo}, which the token in "
                f"HF_TOKEN cannot access. Accept the user conditions at https://huggingface.co/{repo} with the "
                f"same Hugging Face account, then retry.")
    if not token:
        return (f"{model_id} is gated and HF_TOKEN is not set. Accept the conditions at "
                f"https://huggingface.co/{model_id}, create a read token and export it as HF_TOKEN.")
    return (f"Could not load {model_id} with the token in HF_TOKEN. Accept the user conditions at "
            f"https://huggingface.co/{model_id} with the same Hugging Face account, then retry.")


@dataclass
class FrameScores:
    """Speech probability per frame. Frame ``i`` is centred at ``offset + i * step`` seconds."""

    probs: np.ndarray
    step: float
    offset: float

    def times(self) -> np.ndarray:
        return self.offset + self.step * np.arange(len(self.probs))

    def save(self, path: Path) -> None:
        np.savez_compressed(path, probs=self.probs.astype(np.float16), step=self.step, offset=self.offset)

    @classmethod
    def load(cls, path: Path) -> "FrameScores":
        d = np.load(path)
        return cls(probs=d["probs"].astype(np.float32), step=float(d["step"]), offset=float(d["offset"]))


def powerset_speech_probability(log_probs: torch.Tensor) -> torch.Tensor:
    """``(..., frames, classes)`` powerset log-probabilities -> ``(..., frames)`` speech probability."""
    return 1.0 - log_probs[..., 0].exp()


def window_starts(n_samples: int, window: int, hop: int) -> list[int]:
    """Start samples of the sliding windows; the last window ends exactly at the end of the audio."""
    if n_samples <= window:
        return [0]
    starts = list(range(0, n_samples - window + 1, hop))
    if starts[-1] + window < n_samples:
        starts.append(n_samples - window)
    return starts


def sliding_window_scores(
    audio: np.ndarray,
    forward: Callable[[torch.Tensor], torch.Tensor],
    *,
    frame_step: float,
    frame_offset: float,
    window_s: float = 10.0,
    step_s: float = 1.0,
    batch_size: int = 32,
    sr: int = SAMPLE_RATE,
) -> FrameScores:
    """Run ``forward`` on overlapping windows and aggregate to one speech probability per frame.

    Args:
        audio: 16 kHz mono samples.
        forward: maps a ``(batch, 1, window samples)`` tensor to ``(batch, frames)`` speech probabilities.
        frame_step: seconds between output frames.
        frame_offset: centre of frame 0 within a window, in seconds.
        window_s, step_s: window length and hop in seconds.
    """
    window, hop = int(round(window_s * sr)), int(round(step_s * sr))
    n = len(audio)
    padded = np.pad(audio, (0, max(0, window - n))).astype(np.float32)
    starts = window_starts(len(padded), window, hop)

    total = np.zeros(0, dtype=np.float64)
    weight = np.zeros(0, dtype=np.float64)
    for b in range(0, len(starts), batch_size):
        batch_starts = starts[b : b + batch_size]
        x = torch.from_numpy(np.stack([padded[s : s + window] for s in batch_starts]))[:, None, :]
        probs = forward(x).detach().float().cpu().numpy()
        n_frames = probs.shape[1]
        hamming = np.hamming(n_frames)
        for s, p in zip(batch_starts, probs):
            first = int(round(s / sr / frame_step))  # global index of this window's frame 0
            last = first + n_frames
            if last > len(total):
                total = np.pad(total, (0, last - len(total)))
                weight = np.pad(weight, (0, last - len(weight)))
            total[first:last] += hamming * p
            weight[first:last] += hamming
    probs = (total / np.maximum(weight, 1e-8)).astype(np.float32)
    # drop frames centred after the end of the real (unpadded) audio
    n_keep = int(np.floor((n / sr - frame_offset) / frame_step)) + 1
    return FrameScores(probs=probs[: max(n_keep, 0)], step=frame_step, offset=frame_offset)


class PyannoteVAD:
    """Speech probability from the pyannote powerset segmentation model."""

    def __init__(self, model_id: str = "pyannote/segmentation-3.0", token: str | None = None,
                 device: str | torch.device = "cpu", window_s: float = 10.0, step_s: float = 1.0,
                 batch_size: int = 32) -> None:
        from pyannote.audio import Model

        try:
            model = Model.from_pretrained(model_id, token=token)
        except Exception as exc:  # gated repo, bad token, no network: report, never work around
            raise GatedModelError(gated_model_message(model_id, token, exc)) from exc
        if model is None:
            raise GatedModelError(gated_model_message(model_id, token))
        self.model = model.to(torch.device(device)).eval()
        self.device = torch.device(device)
        self.model_id = model_id
        self.window_s, self.step_s, self.batch_size = window_s, step_s, batch_size
        rf = self.model.receptive_field
        self.frame_step = float(rf.step)
        self.frame_offset = float(rf.start + rf.duration / 2)

    @torch.inference_mode()
    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        return powerset_speech_probability(self.model(x.to(self.device)))

    def __call__(self, audio: np.ndarray) -> FrameScores:
        return sliding_window_scores(audio, self._forward, frame_step=self.frame_step,
                                     frame_offset=self.frame_offset, window_s=self.window_s,
                                     step_s=self.step_s, batch_size=self.batch_size)


class SileroVAD:
    """Speech probability from Silero VAD (ONNX model, 512-sample = 32 ms frames, CPU)."""

    frame_samples = 512

    def __init__(self) -> None:
        from silero_vad import load_silero_vad

        self.model = load_silero_vad(onnx=True)
        self.model_id = "silero-vad (onnx)"

    def __call__(self, audio: np.ndarray) -> FrameScores:
        probs = self.model.audio_forward(torch.from_numpy(audio.astype(np.float32)), SAMPLE_RATE)
        step = self.frame_samples / SAMPLE_RATE
        return FrameScores(probs=probs.squeeze(0).numpy().astype(np.float32), step=step, offset=step / 2)


def load_vad(cfg: Mapping[str, Any], device: str | torch.device = "cpu", token: str | None = None):
    """Build the VAD named by ``cfg['backend']`` (``pyannote`` or ``silero``)."""
    backend = cfg.get("backend", "pyannote")
    if backend == "pyannote":
        return PyannoteVAD(cfg.get("pyannote_model", "pyannote/segmentation-3.0"), token=token, device=device)
    if backend == "silero":
        return SileroVAD()
    raise ValueError(f"unknown VAD backend {backend!r}")
