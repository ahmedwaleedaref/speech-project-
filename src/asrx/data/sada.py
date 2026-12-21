"""SADA (Saudi Audio Dataset for Arabic): metadata, text cleaning, a show-disjoint training sample, audio cutting.

Source: the official Kaggle release ``sdaiancai/sada2022`` (version 23, CC BY-NC-SA 4.0). Its files download one
by one without a Kaggle login from ``https://www.kaggle.com/api/v1/datasets/download/sdaiancai/sada2022/<path>``
(each file arrives as a one-member zip). The release holds 4,563 full recordings of about 10 min (16 kHz mono
WAV, ``batch_*/...``) and three CSVs (``train.csv``, ``valid.csv``, ``test.csv``) with one row per transcribed
segment: file, show, timing, speaker (unique within a file only), dialect, gender, age, environment.

The official splits are disjoint by file but **not by show**: 31 of the 33 test shows also occur in train
(DESIGN decision 46). :func:`sample_training` therefore draws training segments only from shows that never appear
in the test split.
"""

from __future__ import annotations

import io
import logging
import random
import re
import time
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping
from urllib.parse import quote

import numpy as np

from asrx.data.download import download
from asrx.text.normalize_ar import strip_diacritics

log = logging.getLogger(__name__)

KAGGLE_DATASET = "sdaiancai/sada2022"
KAGGLE_VERSION = 23
SPLITS = ("train", "valid", "test")
SAMPLE_RATE = 16_000


def file_url(path: str) -> str:
    """Download URL of one file of the Kaggle release (the path's '/' must be percent-encoded)."""
    return f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_DATASET}/{quote(path, safe='')}"


def _unzip_single(zip_path: Path, expected_name: str, dest: Path) -> Path:
    """Extract the single member of a downloaded zip to ``dest`` (rejects unexpected names)."""
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        if names != [expected_name]:
            raise RuntimeError(f"{zip_path.name}: expected one member '{expected_name}', got {names[:5]}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_bytes(z.read(names[0]))
        tmp.replace(dest)
    return dest


def _is_complete_wav(path: Path) -> bool:
    """Whether ``path`` holds a whole RIFF/WAVE file (header present, RIFF size field = file size - 8)."""
    with open(path, "rb") as fh:
        head = fh.read(12)
    return (len(head) == 12 and head[:4] == b"RIFF" and head[8:12] == b"WAVE"
            and int.from_bytes(head[4:8], "little") + 8 == path.stat().st_size)


def fetch_file(path: str, root: Path, attempts: int = 6, backoff_s: float = 5.0) -> Path:
    """Download one release file (e.g. ``train.csv`` or ``batch_1/6k_SBA_100_0.wav``) to ``root/path``; cached.

    Kaggle wraps each file in a one-member zip, except short recordings, which it sends as the bare WAV; a reply
    that is a complete WAV (RIFF/WAVE header whose size field matches the bytes received) is kept as it is. Any
    other reply that is not a zip is deleted and the download retried after a growing pause; if every attempt
    fails, the error quotes the start of what the server sent.
    """
    dest = root / path
    if dest.exists():
        return dest
    zip_path = dest.with_suffix(dest.suffix + ".zip")
    for attempt in range(1, attempts + 1):
        download(file_url(path), zip_path)
        if zipfile.is_zipfile(zip_path):
            break
        if path.endswith(".wav") and _is_complete_wav(zip_path):
            zip_path.replace(dest)
            return dest
        size, head = zip_path.stat().st_size, zip_path.read_bytes()[:300]
        zip_path.unlink()
        if attempt == attempts:
            raise RuntimeError(f"{path}: the server sent {size} bytes that are not a zip, {attempts} times; "
                               f"they start with {head!r}")
        delay = backoff_s * 2 ** (attempt - 1)
        log.warning("%s: reply is not a zip (%d bytes, starts %r); retrying in %.0f s", path, size, head[:80], delay)
        time.sleep(delay)
    _unzip_single(zip_path, Path(path).name, dest)
    zip_path.unlink()
    return dest


# ----------------------------------------------------------------------------- metadata

def _label(value) -> str:
    """'Music -- موسيقى' → 'Music'; 'More than 1 speaker اكثر من متحدث' → 'More than 1 speaker'."""
    text = str(value).split(" -- ")[0].strip()
    return "More than 1 speaker" if text.startswith("More than 1 speaker") else text


def read_split(meta_dir: Path, split: str):
    """One split's CSV as a DataFrame with English labels and a ``split`` column."""
    import pandas as pd

    df = pd.read_csv(meta_dir / f"{split}.csv")
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    for col in ("SpeakerAge", "SpeakerGender", "SpeakerDialect", "Environment"):
        df[col] = df[col].map(_label)
    df["GroundTruthText"] = df["GroundTruthText"].fillna("").astype(str)
    df["split"] = split
    return df


def split_overlap(frames: Mapping[str, "object"]) -> dict:
    """Shows and files shared between splits (the official split shares shows, not files)."""
    shows = {s: set(df["ShowName"]) for s, df in frames.items()}
    files = {s: set(df["FileName"]) for s, df in frames.items()}
    pairs = [("train", "test"), ("train", "valid"), ("valid", "test")]
    return {"shows": {f"{a}&{b}": len(shows[a] & shows[b]) for a, b in pairs},
            "files": {f"{a}&{b}": len(files[a] & files[b]) for a, b in pairs},
            "n_shows": {s: len(v) for s, v in shows.items()}, "n_files": {s: len(v) for s, v in files.items()}}


# ----------------------------------------------------------------------------- text

_UNCLEAR = re.compile(r"#\s*غير[_ ]?واضح")
_CENSORED = re.compile(r"\*+")


@dataclass(frozen=True)
class CleanText:
    text: str
    unclear: bool     # contained the #غير_واضح ("unclear") tag
    censored: bool    # contained *** (bleeped words)


def clean_text(ground_truth: str) -> CleanText:
    """SADA ground-truth text → training target / reference.

    The annotation marks are removed: ``#غير_واضح`` (unclear speech; flagged), ``#`` before fillers (the
    filler word is kept), ``***`` (bleeped; flagged), ``--`` (cut-off word; the fragment is kept), ``/``
    (interruption) and ``_``. Diacritics and tatweel are removed (they are used inconsistently); hamza forms,
    taa marbuta and Arabic punctuation are kept.
    """
    unclear = bool(_UNCLEAR.search(ground_truth))
    censored = bool(_CENSORED.search(ground_truth))
    text = _UNCLEAR.sub(" ", ground_truth)
    text = _CENSORED.sub(" ", text)
    text = text.replace("#", " ").replace("--", " ").replace("/", " ").replace("_", " ")
    text = re.sub(r"(?<=\S)-(?=\s|$)", " ", text)  # a single trailing dash after a fragment
    text = strip_diacritics(text)
    text = re.sub(r"\s+([.،؟!,?])", r"\1", " ".join(text.split()))  # no space before punctuation
    return CleanText(text.strip(), unclear, censored)


# ----------------------------------------------------------------------------- long-form references

@dataclass
class LongformFile:
    """One SADA test recording as a long-form reference.

    SADA gives segment times, not word times, so every word of a segment carries the segment's span: speaker
    turns and the turn-ordered transcript are exact, word-timing precision/recall cannot be computed. ``uem`` is
    the scored region: transcribed segments minus those flagged unclear or bleeped (their speech has no usable
    text), DESIGN decision 53.
    """

    file_id: str
    path: str
    reference: "object"           # asrx.data.ami.MeetingReference
    uem: list[tuple[float, float]]
    excluded_s: float
    segments: int


def longform_references(test, files: Iterable[str] | None = None) -> dict[str, LongformFile]:
    """``{file id: LongformFile}`` from the SADA test CSV (``files``: file ids to keep, default all)."""
    from pathlib import PurePosixPath

    from asrx.data.ami import MeetingReference, RefWord
    from asrx.evaluate.longform import merge_intervals, subtract_intervals

    wanted = None if files is None else set(files)
    out: dict[str, LongformFile] = {}
    for path, df in test.groupby("FileName"):
        fid = PurePosixPath(path).stem
        if wanted is not None and fid not in wanted:
            continue
        words, keep, drop = [], [], []
        for row in df.sort_values("SegmentStart").itertuples():
            c = clean_text(str(row.GroundTruthText))
            span = (float(row.SegmentStart), float(row.SegmentEnd))
            if c.unclear or c.censored or not c.text:
                drop.append(span)
                continue
            keep.append(span)
            words += [RefWord(w, span[0], span[1], str(row.Speaker)) for w in c.text.split()]
        uem = subtract_intervals(keep, drop)
        out[fid] = LongformFile(fid, str(path), MeetingReference(fid, float(df["FullFileLength"].iloc[0]), words),
                                uem, round(sum(e - s for s, e in merge_intervals(drop)), 3), len(df))
    return out


# ----------------------------------------------------------------------------- training sample

@dataclass
class SamplePlan:
    """Hours per dialect (``None`` = everything available) and the female share aimed at within each dialect."""

    hours: dict[str, float | None]
    female_share: float = 0.4
    min_s: float = 1.0
    max_s: float = 30.0
    seed: int = 42


@dataclass
class SampleReport:
    selected_hours: dict[str, dict[str, float]] = field(default_factory=dict)
    available_hours: dict[str, dict[str, float]] = field(default_factory=dict)
    targets: dict[str, dict[str, float]] = field(default_factory=dict)
    excluded_shows: int = 0
    pool_shows: int = 0
    files: int = 0
    segments: int = 0

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("selected_hours", "available_hours", "targets", "excluded_shows",
                                              "pool_shows", "files", "segments")}


def eligible_training_rows(train, exclude_shows: Iterable[str], plan: SamplePlan):
    """Train segments usable for fine-tuning: shows not excluded, one known speaker of a planned dialect,
    ``min_s``–``max_s`` long, Male/Female, text not flagged unclear/censored and not empty."""
    df = train[~train["ShowName"].isin(set(exclude_shows))].copy()
    df = df[df["SpeakerDialect"].isin(plan.hours) & df["SpeakerGender"].isin(["Male", "Female"])]
    df = df[(df["SegmentLength"] >= plan.min_s) & (df["SegmentLength"] <= plan.max_s)]
    cleaned = df["GroundTruthText"].map(clean_text)
    df["text"] = cleaned.map(lambda c: c.text)
    ok = ~cleaned.map(lambda c: c.unclear or c.censored) & (df["text"].str.len() > 0)
    return df[ok]


def sample_training(train, exclude_shows: Iterable[str], plan: SamplePlan):
    """Draw the training subset: per dialect, fill a female and a male hour target by visiting whole files in a
    seeded random order (taking a file's eligible segments until the targets are met), so few files have to be
    downloaded.

    Returns:
        (selected DataFrame, :class:`SampleReport`)
    """
    exclude = set(exclude_shows)
    pool = eligible_training_rows(train, exclude, plan)
    report = SampleReport(excluded_shows=len(exclude), pool_shows=pool["ShowName"].nunique())
    targets: dict[tuple[str, str], float] = {}
    for dialect, hours in plan.hours.items():
        avail = {g: pool[(pool.SpeakerDialect == dialect) & (pool.SpeakerGender == g)].SegmentLength.sum()
                 for g in ("Female", "Male")}
        report.available_hours[dialect] = {g: round(v / 3600, 3) for g, v in avail.items()}
        total = sum(avail.values()) if hours is None else min(hours * 3600, sum(avail.values()))
        female = min(avail["Female"], plan.female_share * total) if hours is not None else avail["Female"]
        male = min(avail["Male"], total - female)
        female = min(avail["Female"], total - male)  # top up with female speech if male speech runs short
        targets[(dialect, "Female")], targets[(dialect, "Male")] = female, male
        report.targets[dialect] = {"Female": round(female / 3600, 3), "Male": round(male / 3600, 3)}

    files = sorted(pool["FileName"].unique())
    random.Random(plan.seed).shuffle(files)
    by_file = {f: g.sort_values("SegmentStart") for f, g in pool.groupby("FileName")}
    filled: dict[tuple[str, str], float] = defaultdict(float)
    chosen: list[int] = []
    for f in files:
        if all(filled[k] >= v for k, v in targets.items()):
            break
        for idx, row in by_file[f].iterrows():
            key = (row.SpeakerDialect, row.SpeakerGender)
            if filled[key] + row.SegmentLength <= targets[key] + 1e-6:
                filled[key] += row.SegmentLength
                chosen.append(idx)
    selected = pool.loc[chosen]
    for dialect in plan.hours:
        report.selected_hours[dialect] = {g: round(filled[(dialect, g)] / 3600, 3) for g in ("Female", "Male")}
    report.files, report.segments = selected["FileName"].nunique(), len(selected)
    return selected, report


# ----------------------------------------------------------------------------- audio

def read_wav(path: Path) -> np.ndarray:
    import soundfile as sf

    audio, sr = sf.read(path, dtype="float32")
    if sr != SAMPLE_RATE or audio.ndim != 1:
        raise ValueError(f"{path}: expected 16 kHz mono, got {sr} Hz with shape {audio.shape}")
    return audio


def flac_bytes(audio: np.ndarray) -> bytes:
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, audio, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def segment_rows(df, wav_root: Path) -> Iterable[dict]:
    """Rows in the common segment schema (``audio_id``, ``audio`` {bytes}, ``text``, ``begin_time``, ``end_time``,
    metadata), cutting each segment out of its recording. ``df`` needs a ``text`` column."""
    for file_name, group in df.groupby("FileName", sort=True):
        audio = read_wav(wav_root / file_name)
        for row in group.sort_values("SegmentStart").itertuples():
            a, b = int(round(row.SegmentStart * SAMPLE_RATE)), int(round(row.SegmentEnd * SAMPLE_RATE))
            yield {
                "audio_id": str(row.SegmentID), "audio": {"bytes": flac_bytes(audio[a:b]), "path": None},
                "text": row.text, "begin_time": float(row.SegmentStart), "end_time": float(row.SegmentEnd),
                "source": "sada", "file": file_name, "show": row.ShowName, "speaker": str(row.Speaker),
                "dialect": row.SpeakerDialect, "gender": row.SpeakerGender, "age": row.SpeakerAge,
                "environment": row.Environment, "refs": [row.text], "split": row.split,
            }
