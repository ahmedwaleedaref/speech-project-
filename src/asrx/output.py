"""Writers for a pipeline result: JSON, SRT and plain lines ``SPEAKER_00 [12.40–15.10]: text``."""

from __future__ import annotations

import json
from pathlib import Path


def result_to_json(result: dict) -> dict:
    """JSON-serializable copy of a pipeline result (drops the raw VAD frame scores)."""
    return {k: v for k, v in result.items() if k != "vad_scores"}


def write_json(result: dict, path: Path) -> None:
    path.write_text(json.dumps(result_to_json(result), ensure_ascii=False, indent=1))


def _segments(result: dict) -> list[dict]:
    """Speaker turns if diarization ran, otherwise one segment per chunk."""
    if result.get("turns"):
        return result["turns"]
    return [{"speaker": None, "start": c["start"], "end": c["end"], "text": c["text"]}
            for c in result["chunks"] if c["text"]]


def srt_time(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def to_srt(result: dict) -> str:
    cues = []
    for i, seg in enumerate(_segments(result), 1):
        who = f"[{seg['speaker']}] " if seg.get("speaker") else ""
        cues.append(f"{i}\n{srt_time(seg['start'])} --> {srt_time(seg['end'])}\n{who}{seg['text']}\n")
    return "\n".join(cues)


def to_lines(result: dict) -> str:
    lines = []
    for seg in _segments(result):
        who = seg.get("speaker") or "SPEAKER_?"
        lines.append(f"{who} [{seg['start']:.2f}–{seg['end']:.2f}]: {seg['text']}")
    return "\n".join(lines) + ("\n" if lines else "")


def write_all(result: dict, stem: Path) -> list[Path]:
    """Write ``<stem>.json``, ``<stem>.srt`` and ``<stem>.txt``; return the paths."""
    paths = [stem.with_suffix(".json"), stem.with_suffix(".srt"), stem.with_suffix(".txt")]
    write_json(result, paths[0])
    paths[1].write_text(to_srt(result), encoding="utf-8")
    paths[2].write_text(to_lines(result), encoding="utf-8")
    return paths
