"""Prepare the English long-form test set: AMI full test meetings + references.

Steps:
  1. download the AMI manual annotations (v1.6.2) and the Mix-Headset WAV of each test meeting
     (from the Hugging Face copy ``diarizers-community/ami`` or the official AMI mirror, per
     ``data.longform.audio_source``);
  2. build, per meeting: reference transcript, per-speaker references (cpWER), RTTM (DER) and
     word timings (segmentation precision/recall), in the HF segment text convention;
  3. check the meeting list against the meeting_ids of the HF test split, and the XML-derived
     per-speaker text against the HF segment text;
  4. write dataset statistics to a run record.

    python scripts/prepare_en.py                # everything
    python scripts/prepare_en.py --skip-audio   # references only
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import soundfile as sf

from asrx.config import load_config
from asrx.data.ami import (ANNOTATIONS_SIZE, ANNOTATIONS_URL, AUDIO_URL, build_meeting_reference,
                           download_hf_meeting_audio, read_segment_metadata)
from asrx.data.download import download
from asrx.runs import Timer, write_run_record

log = logging.getLogger("prepare_en")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="configs/en_ami.yaml")
    p.add_argument("--skip-audio", action="store_true", help="do not download meeting audio")
    p.add_argument("--skip-hf-check", action="store_true", help="do not compare with the HF test split")
    p.add_argument("--skip-segment-stats", action="store_true",
                   help="do not compute HF segment statistics (reads metadata of all shards, ~10 min)")
    p.add_argument("overrides", nargs="*")
    return p.parse_args()


def write_references(ref, out_dir: Path) -> dict:
    """Write <meeting>.json / .rttm / .txt and return summary statistics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{ref.meeting_id}.json").write_text(json.dumps(ref.to_dict(), ensure_ascii=False), encoding="utf-8")
    (out_dir / f"{ref.meeting_id}.rttm").write_text(ref.rttm(), encoding="utf-8")
    (out_dir / f"{ref.meeting_id}.txt").write_text(ref.transcript() + "\n", encoding="utf-8")
    speech = sum(e - s for s, e, _ in ref.turns())
    return {"duration_s": round(ref.duration, 2), "n_words": len(ref.words), "n_speakers": len(ref.speakers),
            "n_turns": len(ref.turns()), "speaker_time_s": round(speech, 1)}


def check_audio(path: Path, expected_s: float) -> dict:
    info = sf.info(str(path))
    return {"sample_rate": info.samplerate, "channels": info.channels, "audio_duration_s": round(info.duration, 2),
            "duration_diff_s": round(info.duration - expected_s, 2)}


def compare_with_hf(refs: dict, hf_test) -> dict:
    """Per meeting: word-level edit distance between XML-derived and HF per-speaker texts."""
    import jiwer

    out = {}
    for mid, ref in refs.items():
        seg = hf_test[hf_test.meeting_id == mid].sort_values("begin_time")
        xml_by_spk = ref.speaker_transcripts()
        errors = words = 0
        for spk in sorted(set(xml_by_spk) | set(seg.speaker_id)):
            xml_text = xml_by_spk.get(spk, "")
            hf_text = " ".join(seg[seg.speaker_id == spk].text)
            n = len(xml_text.split())
            if n:
                o = jiwer.process_words(xml_text, hf_text)
                errors += o.substitutions + o.deletions + o.insertions
            else:
                errors += len(hf_text.split())
            words += n
        out[mid] = {"xml_words": words, "hf_segments": int(len(seg)), "word_edits_vs_hf": errors,
                    "edit_rate_vs_hf": round(errors / words, 5) if words else None}
    return out


INVENTORY_TOKENS = ["YEAH", "UH", "UM", "OKAY", "RIGHT", "MM-HMM", "MM", "HMM", "OH", "YEP", "UH-HUH", "AH"]


def text_inventory(texts) -> dict:
    """Token and character inventory of a text column (for documenting the AMI text format)."""
    import re
    from collections import Counter

    tokens = Counter(" ".join(texts).split())
    odd = {w: c for w, c in tokens.items() if re.search(r"[^A-Z']", w) and not re.fullmatch(r"[A-Z]\.", w)}
    return {
        "n_tokens": sum(tokens.values()), "n_types": len(tokens),
        "charset": "".join(sorted(set("".join(texts)))),
        "filler_counts": {w: tokens.get(w, 0) for w in INVENTORY_TOKENS},
        "spelled_letter_tokens": sum(c for w, c in tokens.items() if re.fullmatch(r"[A-Z]\.", w)),
        "tokens_with_other_chars": dict(sorted(odd.items(), key=lambda x: -x[1])[:20]),
    }


def segment_statistics(cfg) -> dict:
    """Hours/segments/speakers/meetings per config and split, duration buckets, and the training filter."""
    import pandas as pd
    from transformers import WhisperTokenizer

    from asrx.features import ami_to_training_text, filter_segments

    out: dict = {}
    edges = [0, *cfg.evaluate.duration_buckets_s, float("inf")]
    labels = [f"<{edges[1]}"] + [f"{a}-{b}" for a, b in zip(edges[1:-2], edges[2:-1])] + [f">{edges[-2]}"]
    for mic in cfg.data.eval_configs:
        df = read_segment_metadata(mic)
        out[mic] = {}
        for split, g in df.groupby("split"):
            buckets = pd.cut(g.duration, edges, labels=labels).value_counts().sort_index()
            out[mic][split] = {
                "segments": int(len(g)), "hours": round(float(g.duration.sum()) / 3600, 3),
                "meetings": int(g.meeting_id.nunique()), "speakers": int(g.speaker_id.nunique()),
                "median_duration_s": round(float(g.duration.median()), 2),
                "max_duration_s": round(float(g.duration.max()), 2),
                "duration_buckets": {k: int(v) for k, v in buckets.items()},
            }
        if mic == cfg.data.train_config:
            train = df[df.split == "train"]
            out[mic]["train_text_inventory"] = text_inventory(train.text)
            tok = WhisperTokenizer.from_pretrained(cfg.model.base, language=cfg.language, task=cfg.task)
            texts = [ami_to_training_text(t) for t in train.text]
            _, report = filter_segments(train.duration.tolist(), texts, tok,
                                        cfg.data.max_audio_s, cfg.data.max_label_tokens)
            out[mic]["train_filter"] = report.as_dict()
            test = df[df.split == "test"]
            out[mic]["speaker_overlap_train_test"] = len(set(train.speaker_id) & set(test.speaker_id))
    return out


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config(args.config, args.overrides)
    lf = cfg.data.longform
    data_dir = Path(cfg.paths.data_dir)
    zip_path = data_dir / "raw" / "ami_public_manual_1.6.2.zip"

    with Timer() as timer:
        download(ANNOTATIONS_URL, zip_path, expected_size=ANNOTATIONS_SIZE)
        refs, stats = {}, {}
        for mid in lf.meetings:
            refs[mid] = build_meeting_reference(zip_path, mid)
            stats[mid] = write_references(refs[mid], data_dir / "longform" / "refs")
            log.info("%s: %s", mid, stats[mid])

        audio_dir = data_dir / "longform" / "audio"
        audio_source = None
        if not args.skip_audio:
            source = lf.get("audio_source", "official")
            if source == "hf":
                h = lf.hf_audio
                audio_source = download_hf_meeting_audio(lf.meetings, lf.audio_stream, audio_dir, h.dataset, h.config,
                                                         h.split, cache_dir=data_dir / "raw" / "hf_audio")
                log.info("audio from %s@%s (%s)", h.dataset, audio_source["revision"][:10], ", ".join(audio_source["files"]))
            elif source == "official":
                audio_source = {"url_template": AUDIO_URL}
                for mid in lf.meetings:
                    download(AUDIO_URL.format(meeting=mid, stream=lf.audio_stream), audio_dir / f"{mid}.{lf.audio_stream}.wav")
            else:
                raise ValueError(f"unknown data.longform.audio_source {source!r}")
            for mid in lf.meetings:
                stats[mid].update(check_audio(audio_dir / f"{mid}.{lf.audio_stream}.wav", refs[mid].duration))
                if source == "hf":
                    stats[mid]["sha256"] = audio_source["per_meeting"][mid]["sha256"]
                log.info("%s audio: %s", mid, {k: stats[mid][k] for k in ("sample_rate", "channels", "audio_duration_s")})

        hf_check = None
        if not args.skip_hf_check:
            hf_test = read_segment_metadata(cfg.data.train_config, splits=["test"])
            hf_ids = sorted(set(hf_test.meeting_id))
            hf_check = {"hf_test_meetings": hf_ids,
                        "missing_from_hf": sorted(set(lf.meetings) - set(hf_ids)),
                        "extra_in_hf": sorted(set(hf_ids) - set(lf.meetings)),
                        "per_meeting": compare_with_hf(refs, hf_test)}
            log.info("HF test meetings: %s | missing: %s | extra: %s",
                     len(hf_ids), hf_check["missing_from_hf"], hf_check["extra_in_hf"])

        seg_stats = None if args.skip_segment_stats else segment_statistics(cfg)

    totals = {"meetings": len(stats), "hours": round(sum(s["duration_s"] for s in stats.values()) / 3600, 3),
              "words": sum(s["n_words"] for s in stats.values())}
    record = write_run_record(
        "prepare_en_longform",
        config={"meetings": list(lf.meetings), "audio_stream": lf.audio_stream,
                "annotations": ANNOTATIONS_URL, "transcript_order": "speaker turns by start time",
                "audio_downloaded": not args.skip_audio,
                "audio_source": None if audio_source is None else
                {k: v for k, v in audio_source.items() if k != "per_meeting"}},
        dataset={"name": "AMI full test meetings", **totals},
        metrics={"per_meeting": stats, "hf_check": hf_check, "segment_stats": seg_stats},
        runtime_s=round(timer.elapsed, 1),
    )
    log.info("totals %s -> %s", totals, record)


if __name__ == "__main__":
    main()
