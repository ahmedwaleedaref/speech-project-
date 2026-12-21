"""MGB-3 (Egyptian Arabic YouTube, ``ArabicSpeech/MGB-3`` on the Hugging Face Hub, ungated).

Three parquet files: ``data/train.parquet`` (the 4.6 h "adapt" set, one transcript per segment, column ``text``),
``data/dev.parquet`` and ``data/test.parquet`` (four annotators per segment, ``text_annotater_1..4``). Audio is
16 kHz WAV bytes; segment ids end in ``_<start>_<end>`` (seconds within the source video).

Annotation marks removed by :func:`clean_text`: ``#`` after a hesitation or cut-off word (the fragment is kept),
``غير_واضح`` (unclear speech; flagged), ``...`` (pause), parentheses around English words (the words are kept).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from asrx.text.normalize_ar import strip_diacritics

HF_DATASET = "ArabicSpeech/MGB-3"
SPLIT_FILES = {"train": "data/train.parquet", "dev": "data/dev.parquet", "test": "data/test.parquet"}
ANNOTATORS = tuple(f"text_annotater_{i}" for i in range(1, 5))

_UNCLEAR = re.compile(r"غير[_ ]واضح")
_TIMES = re.compile(r"_(\d+(?:\.\d+)?)_(\d+(?:\.\d+)?)$")


@dataclass(frozen=True)
class CleanText:
    text: str
    unclear: bool


def clean_text(text: str | None) -> CleanText:
    text = text or ""
    unclear = bool(_UNCLEAR.search(text))
    out = _UNCLEAR.sub(" ", text).replace("#", " ").replace("(", " ").replace(")", " ")
    out = re.sub(r"\.{2,}|…", " ", out)
    out = strip_diacritics(out)
    out = re.sub(r"\s+([.،؟!,?])", r"\1", " ".join(out.split()))
    return CleanText(out.strip(), unclear)


def segment_times(segment_id: str) -> tuple[float, float]:
    m = _TIMES.search(segment_id)
    if not m:
        raise ValueError(f"no _<start>_<end> suffix in MGB-3 id '{segment_id}'")
    return float(m.group(1)), float(m.group(2))


def download_split(split: str, root: Path) -> Path:
    """Download one split's parquet (train ~0.5 GB, test ~0.6 GB) into ``root``; cached."""
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(HF_DATASET, SPLIT_FILES[split], repo_type="dataset", local_dir=str(root)))


def segment_rows(parquet_path: Path, split: str, drop_unclear: bool) -> Iterable[dict]:
    """Rows in the common segment schema. ``text`` is the (first) cleaned transcript; ``refs`` holds every
    annotator's cleaned transcript (one for train, four for dev/test)."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(parquet_path)
    for batch in pf.iter_batches(batch_size=64):
        for r in batch.to_pylist():
            raw = [r["text"]] if "text" in r else [r[c] for c in ANNOTATORS]
            cleaned = [clean_text(t) for t in raw]
            if drop_unclear and any(c.unclear for c in cleaned):
                continue
            refs = [c.text for c in cleaned]
            if not refs[0]:
                continue
            start, end = segment_times(r["id"])
            yield {
                "audio_id": r["id"], "audio": {"bytes": r["audio"]["bytes"], "path": None}, "text": refs[0],
                "begin_time": start, "end_time": end, "source": "mgb3", "file": r["id"].rsplit("_", 2)[0],
                "show": r["id"].rsplit("_", 2)[0], "speaker": "", "dialect": "Egyptian", "gender": "Unknown",
                "age": "Unknown", "environment": "Unknown", "refs": refs, "split": split,
            }
