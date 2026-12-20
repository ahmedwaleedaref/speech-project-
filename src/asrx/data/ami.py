"""AMI Meeting Corpus.

Two views of the corpus:

* **Segments** (training and short-form evaluation): the Hugging Face dataset ``edinburghcstr/ami``,
  configs ``ihm`` (individual headset) and ``sdm`` (single distant microphone). One row is one
  utterance: ``meeting_id, audio_id, text, audio, begin_time, end_time, microphone_id, speaker_id``.
* **Full meetings** (long-form evaluation): Mix-Headset WAVs from the official AMI site, with
  references built from the manual word annotations (``words/*.words.xml``, release 1.6.2).

The XML words are converted to the same text convention as the HF segments (Kaldi AMI style):
uppercase, punctuation tokens dropped, acronyms ``S_P_`` → ``S. P.``, hyphenated compounds split
except the fillers MM-HMM / UH-HUH, truncated words kept as fragments.
"""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from asrx.audio import load_audio

HF_DATASET = "edinburghcstr/ami"
SEGMENT_COLUMNS = ["meeting_id", "audio_id", "text", "begin_time", "end_time", "microphone_id", "speaker_id"]
ANNOTATIONS_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"
ANNOTATIONS_SIZE = 22_887_865
AUDIO_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{meeting}/audio/{meeting}.{stream}.wav"

_KEEP_HYPHEN = {"MM-HMM", "UH-HUH"}


# ----------------------------------------------------------------------------- segments (HF)

HF_AUDIO_DATASET = "diarizers-community/ami"  # re-upload of the official Mix-Headset WAVs (DESIGN decision 33)


def extract_meeting_wavs(parquet_paths: Iterable[Path], meetings: Iterable[str], stream: str,
                         out_dir: Path) -> dict[str, dict]:
    """Write ``<meeting>.<stream>.wav`` for each meeting found in the parquet files, byte for byte.

    The parquet files hold one row per meeting with an ``audio`` struct ``{bytes, path}``; ``path`` is the
    original file name (e.g. ``EN2002a.Mix-Headset.wav``). Returns ``{meeting: {"sha256", "bytes", "source_file"}}``
    for every meeting written (or already present); raises if any meeting is missing.
    """
    import hashlib

    import pyarrow.parquet as pq

    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = {f"{m}.{stream}.wav": m for m in meetings}
    found: dict[str, dict] = {}
    for parquet in parquet_paths:
        if len(found) == len(wanted):
            break
        pf = pq.ParquetFile(parquet)
        for batch in pf.iter_batches(batch_size=1, columns=["audio"]):
            for audio in batch.column("audio").to_pylist():
                name = Path(audio["path"]).name
                if name not in wanted or wanted[name] in found:
                    continue
                data = audio["bytes"]
                dest = out_dir / name
                tmp = dest.with_suffix(".part")
                tmp.write_bytes(data)
                tmp.replace(dest)
                found[wanted[name]] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
                                       "source_file": Path(parquet).name}
    missing = sorted(set(wanted.values()) - set(found))
    if missing:
        raise RuntimeError(f"meetings not found in the parquet files: {missing}")
    return found


def download_hf_meeting_audio(meetings: Iterable[str], stream: str, out_dir: Path, dataset: str = HF_AUDIO_DATASET,
                              config: str = "ihm", split: str = "test", cache_dir: Path | None = None) -> dict:
    """Fetch the meetings' WAVs from a Hugging Face dataset at its current revision (recorded in the result)."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    revision = api.dataset_info(dataset).sha
    files = sorted(f for f in api.list_repo_files(dataset, repo_type="dataset", revision=revision)
                   if f.startswith(f"{config}/{split}-") and f.endswith(".parquet"))
    if not files:
        raise RuntimeError(f"no {config}/{split} parquet files in {dataset}")
    paths = [Path(hf_hub_download(dataset, f, repo_type="dataset", revision=revision, cache_dir=cache_dir))
             for f in files]
    per_meeting = extract_meeting_wavs(paths, meetings, stream, out_dir)
    return {"dataset": dataset, "config": config, "split": split, "revision": revision, "files": files,
            "per_meeting": per_meeting}


def load_segments(config: str, split: str, streaming: bool = False, max_samples: int | None = None):
    """Load AMI segments from the HF Hub without decoding audio.

    Audio stays as WAV bytes; decode with :func:`decode_segment_audio`. This avoids the
    ``datasets`` audio backend (torchcodec + FFmpeg).
    """
    from datasets import Audio, load_dataset

    ds = load_dataset(HF_DATASET, config, split=split, streaming=streaming)
    ds = ds.cast_column("audio", Audio(decode=False))
    if max_samples is not None:
        ds = ds.take(max_samples) if streaming else ds.select(range(min(max_samples, len(ds))))
    return ds


def decode_segment_audio(example: dict) -> np.ndarray:
    """Return 16 kHz mono float32 samples for one segment row."""
    return load_audio(io.BytesIO(example["audio"]["bytes"]))


def read_segment_metadata(config: str, splits: Iterable[str] = ("train", "validation", "test"), workers: int = 6):
    """Read only the non-audio columns of every parquet shard (a few hundred KB per ~300 MB shard).

    Returns:
        A pandas DataFrame with ``SEGMENT_COLUMNS`` plus ``config``, ``split`` and ``duration``.
    """
    from concurrent.futures import ThreadPoolExecutor

    import pandas as pd
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    jobs = [(split, path) for split in splits
            for path in sorted(fs.glob(f"datasets/{HF_DATASET}/{config}/{split}-*.parquet"))]

    def read(job: tuple[str, str]):
        split, path = job
        with fs.open(path, block_size=2**16, cache_type="none") as fh:
            frame = pq.ParquetFile(fh).read(columns=SEGMENT_COLUMNS).to_pandas()
        frame["split"] = split
        return frame

    with ThreadPoolExecutor(workers) as pool:
        df = pd.concat(list(pool.map(read, jobs)), ignore_index=True)
    df["config"] = config
    df["duration"] = df["end_time"] - df["begin_time"]
    return df


# ----------------------------------------------------------------------------- XML → text convention

def convert_xml_word(token: str) -> list[str]:
    """Convert one annotation token to HF-convention tokens.

    >>> convert_xml_word("S_P_N_L_P_")
    ['S.', 'P.', 'N.', 'L.', 'P.']
    >>> convert_xml_word("right-click")
    ['RIGHT', 'CLICK']
    >>> convert_xml_word("Mm-hmm")
    ['MM-HMM']
    """
    token = token.strip()
    if not token:
        return []
    if "_" in token:
        # Spelled letters: "T_V_" → "T. V."; a trailing suffix becomes its own token ("I_D_s" → "I. D. S").
        out: list[str] = []
        for piece in token.split("-"):
            letters = piece.split("_")
            suffix = letters.pop()
            out += [f"{p.upper()}." for p in letters if p]
            if suffix:
                out.append(_clean(suffix))
        return [t for t in out if t]
    upper = _clean(token)
    if upper in _KEEP_HYPHEN:
        return [upper]
    return [p for p in re.split(r"-+", upper) if p]


def _clean(token: str) -> str:
    """Uppercase and drop characters other than letters, digits, apostrophes and hyphens."""
    return re.sub(r"[^A-Z0-9'\-]", "", token.upper())


# ----------------------------------------------------------------------------- full meetings

@dataclass(frozen=True)
class RefWord:
    """One reference word with its time span (s) and speaker."""

    text: str
    start: float
    end: float
    speaker: str


@dataclass
class MeetingReference:
    """Word-level reference for one full meeting."""

    meeting_id: str
    duration: float
    words: list[RefWord] = field(default_factory=list)

    @property
    def speakers(self) -> list[str]:
        return sorted({w.speaker for w in self.words})

    def transcript(self) -> str:
        """Single-stream reference: speaker turns in start order, each turn's words kept together.

        Ordering by individual word start would interleave overlapping speakers word by word,
        which no single-stream recogniser can match; turn order keeps each utterance intact.
        """
        by_speaker: dict[str, list[RefWord]] = {}
        for w in self.words:
            by_speaker.setdefault(w.speaker, []).append(w)
        chunks: list[tuple[float, float, str, str]] = []
        for spk, words in by_speaker.items():
            current: list[RefWord] = []
            for w in words:
                if current and w.start > current[-1].end:  # a gap ends the turn
                    chunks.append((current[0].start, current[-1].end, spk, " ".join(x.text for x in current)))
                    current = []
                current.append(w)
            if current:
                chunks.append((current[0].start, current[-1].end, spk, " ".join(x.text for x in current)))
        return " ".join(text for *_, text in sorted(chunks))

    def speaker_transcripts(self) -> dict[str, str]:
        """One transcript per speaker, for cpWER."""
        return {s: " ".join(w.text for w in self.words if w.speaker == s) for s in self.speakers}

    def turns(self, merge_gap: float = 0.0) -> list[tuple[float, float, str]]:
        """Speaker turns: per speaker, the union of word intervals, merging gaps ≤ ``merge_gap`` s."""
        out: list[tuple[float, float, str]] = []
        for spk in self.speakers:
            spans = sorted((w.start, w.end) for w in self.words if w.speaker == spk and w.end > w.start)
            cur_s, cur_e = None, None
            for s, e in spans:
                if cur_e is not None and s - cur_e <= merge_gap:
                    cur_e = max(cur_e, e)
                else:
                    if cur_s is not None:
                        out.append((cur_s, cur_e, spk))
                    cur_s, cur_e = s, e
            if cur_s is not None:
                out.append((cur_s, cur_e, spk))
        return sorted(out)

    def rttm(self, merge_gap: float = 0.0) -> str:
        """NIST RTTM lines for DER scoring."""
        return "".join(
            f"SPEAKER {self.meeting_id} 1 {s:.3f} {e - s:.3f} <NA> <NA> {spk} <NA> <NA>\n"
            for s, e, spk in self.turns(merge_gap)
        )

    def to_dict(self) -> dict:
        return {
            "meeting_id": self.meeting_id,
            "duration": self.duration,
            "speakers": self.speakers,
            "transcript": self.transcript(),
            "speaker_transcripts": self.speaker_transcripts(),
            "words": [[w.text, w.start, w.end, w.speaker] for w in self.words],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MeetingReference":
        return cls(d["meeting_id"], d["duration"], [RefWord(*w) for w in d["words"]])


def parse_meetings_xml(xml_bytes: bytes) -> dict[str, dict]:
    """Map meeting id → ``{"duration": float, "agents": {letter: global speaker id}}``."""
    root = ET.fromstring(xml_bytes)
    out: dict[str, dict] = {}
    for meeting in root.iter("meeting"):
        agents = {s.get("nxt_agent"): s.get("global_name") for s in meeting.iter("speaker")}
        duration = meeting.get("duration")
        out[meeting.get("observation")] = {"duration": float(duration) if duration else None, "agents": agents}
    return out


def parse_words_xml(xml_bytes: bytes, speaker: str) -> list[RefWord]:
    """Parse one ``<meeting>.<agent>.words.xml`` file into converted, timed words."""
    root = ET.fromstring(xml_bytes)
    words: list[RefWord] = []
    for el in root:
        if el.tag != "w" or el.get("punc") == "true":
            continue  # vocalsound, disfmarker, gap, transformerror, punctuation
        start, end = el.get("starttime"), el.get("endtime")
        if start is None or end is None:
            continue
        for token in convert_xml_word(el.text or ""):
            words.append(RefWord(token, float(start), float(end), speaker))
    return words


def build_meeting_reference(zip_path: str | Path, meeting_id: str) -> MeetingReference:
    """Build the full-meeting reference from the manual annotations zip."""
    with zipfile.ZipFile(zip_path) as zf:
        meta = parse_meetings_xml(zf.read("corpusResources/meetings.xml"))[meeting_id]
        words: list[RefWord] = []
        for name in sorted(zf.namelist()):
            m = re.fullmatch(rf"words/{re.escape(meeting_id)}\.([A-Z])\.words\.xml", name)
            if m:
                speaker = meta["agents"].get(m.group(1), m.group(1))
                words.extend(parse_words_xml(zf.read(name), speaker))
    if not words:
        raise ValueError(f"no word annotations for meeting {meeting_id}")
    words.sort(key=lambda w: (w.start, w.end, w.speaker))
    return MeetingReference(meeting_id, meta["duration"] or words[-1].end, words)


def iter_meeting_ids(zip_path: str | Path) -> Iterator[str]:
    """All meeting ids that have word annotations."""
    with zipfile.ZipFile(zip_path) as zf:
        seen = sorted({m.group(1) for n in zf.namelist() if (m := re.fullmatch(r"words/(\w+)\.[A-Z]\.words\.xml", n))})
    yield from seen
