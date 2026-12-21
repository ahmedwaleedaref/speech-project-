"""Prepare the Arabic data: SADA training sample, SADA valid subset and test, MGB-3 train and test.

1. Downloads SADA's three CSVs from the official Kaggle release (no login needed), checks which shows and files
   the official splits share, and draws the show-disjoint training sample (``data.sada`` in the config).
2. Downloads only the recordings it needs (each ~19 MB, about 10 min), cuts the segments and stores them as
   Hugging Face datasets on disk (FLAC bytes in the AMI row schema). Training recordings are deleted after
   cutting; the SADA test recordings are kept for the long-form evaluation.
3. Downloads MGB-3 train and test (parquet, ~1.1 GB) and converts them to the same schema.

Writes one run record, ``prepare_ar`` (sizes, hours per dialect and gender, split overlap, file hashes).

    python scripts/prepare_ar.py                       # everything (Colab/Kaggle: ~600 recordings, ~9 GB download)
    python scripts/prepare_ar.py --metadata-only       # CSVs, statistics and the sample plan only (laptop)
    python scripts/prepare_ar.py --max-files 3         # smoke test: 3 recordings per SADA split, 50 MGB-3 rows
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from asrx.config import load_config
from asrx.data import mgb3, sada
from asrx.runs import RUNS_DIR, Timer, write_run_record
from asrx.train import ids_fingerprint
from asrx.transcribe import compression_ratio

log = logging.getLogger("prepare_ar")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="configs/ar_sada.yaml")
    p.add_argument("--data-dir", type=Path, default=None, help="default: paths.data_dir")
    p.add_argument("--metadata-only", action="store_true", help="no audio: CSVs, statistics and the sample plan")
    p.add_argument("--max-files", type=int, default=None, help="smoke test: recordings per SADA split")
    p.add_argument("--workers", type=int, default=8, help="parallel downloads")
    p.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    p.add_argument("overrides", nargs="*")
    return p.parse_intermixed_args(argv)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def split_stats(df) -> dict:
    hours = lambda x: round(float(x["SegmentLength"].sum()) / 3600, 3)  # noqa: E731
    return {"segments": len(df), "hours": hours(df), "files": int(df["FileName"].nunique()),
            "shows": int(df["ShowName"].nunique()),
            "hours_by_dialect": {k: hours(g) for k, g in df.groupby("SpeakerDialect")},
            "hours_by_gender": {k: hours(g) for k, g in df.groupby("SpeakerGender")},
            "hours_by_environment": {k: hours(g) for k, g in df.groupby("Environment")}}


def compression_stats(texts) -> dict:
    """Compression ratio of reference texts (the loop guard's statistic, DESIGN decision 47)."""
    import numpy as np

    r = np.array([compression_ratio(t) for t in texts if t])
    q = {f"p{k}": round(float(np.percentile(r, float(k))), 3) for k in ("50", "99", "99.9")}
    return {"n": int(r.size), **q, "max": round(float(r.max()), 3),
            "above_2.4": int((r > 2.4).sum()), "above_3.0": int((r > 3.0).sum())}


def eval_rows(df, max_s: float):
    """Valid/test segments for short-form scoring: cleaned text, non-empty, at most ``max_s`` long."""
    df = df.copy()
    cleaned = df["GroundTruthText"].map(sada.clean_text)
    df["text"] = cleaned.map(lambda c: c.text)
    df["unclear"] = cleaned.map(lambda c: c.unclear)
    df["censored"] = cleaned.map(lambda c: c.censored)
    too_long = df["SegmentLength"] > max_s
    empty = df["text"].str.len() == 0
    return df[~too_long & ~empty], {"too_long": int(too_long.sum()), "empty_text": int((empty & ~too_long).sum())}


def fetch_all(paths: list[str], root: Path, workers: int) -> None:
    todo = [p for p in paths if not (root / p).exists()]
    log.info("downloading %d of %d recordings", len(todo), len(paths))
    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(lambda p: sada.fetch_file(p, root), todo), 1):
            if i % 25 == 0 or i == len(todo):
                log.info("  %d/%d", i, len(todo))


def build_dataset(rows_iter, out_dir: Path):
    """Write rows (dicts in the common schema) to a Hugging Face dataset on disk."""
    from datasets import Dataset, Features, Sequence, Value

    features = Features({
        "audio_id": Value("string"), "audio": {"bytes": Value("binary"), "path": Value("string")},
        "text": Value("string"), "begin_time": Value("float64"), "end_time": Value("float64"),
        "source": Value("string"), "file": Value("string"), "show": Value("string"), "speaker": Value("string"),
        "dialect": Value("string"), "gender": Value("string"), "age": Value("string"),
        "environment": Value("string"), "refs": Sequence(Value("string")), "split": Value("string"),
        "unclear": Value("bool"), "censored": Value("bool"),
    })
    rows = [dict({"unclear": False, "censored": False}, **r) for r in rows_iter]
    ds = Dataset.from_list(rows, features=features)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    ds.save_to_disk(str(out_dir))
    return ds


def sada_rows_with_flags(df, wav_root: Path):
    flags = {str(r.SegmentID): (bool(getattr(r, "unclear", False)), bool(getattr(r, "censored", False)))
             for r in df.itertuples()}
    for row in sada.segment_rows(df, wav_root):
        row["unclear"], row["censored"] = flags[row["audio_id"]]
        yield row


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config(args.config, args.overrides)
    data_dir = args.data_dir or Path(cfg.paths.data_dir)
    meta_dir, wav_root, out_dir = data_dir / "sada_meta", data_dir / "sada_wav", data_dir / "prepared"
    s_cfg = cfg.data.sada
    timer = Timer()
    metrics: dict = {}
    with timer:
        # ---- SADA metadata
        for split in sada.SPLITS:
            sada.fetch_file(f"{split}.csv", meta_dir)
        frames = {s: sada.read_split(meta_dir, s) for s in sada.SPLITS}
        metrics["sada_csv_sha256"] = {s: sha256(meta_dir / f"{s}.csv") for s in sada.SPLITS}
        metrics["sada_splits"] = {s: split_stats(df) for s, df in frames.items()}
        metrics["sada_overlap"] = sada.split_overlap(frames)
        plan = sada.SamplePlan(hours=dict(s_cfg.sample_hours), female_share=float(s_cfg.female_share),
                               min_s=float(s_cfg.min_segment_s), max_s=float(s_cfg.max_segment_s), seed=cfg.seed)
        test_shows = set(frames["test"]["ShowName"])
        train_sel, report = sada.sample_training(frames["train"], test_shows, plan)
        metrics["sada_train_sample"] = report.as_dict()
        metrics["sada_train_sample"]["hours"] = round(float(train_sel["SegmentLength"].sum()) / 3600, 3)
        metrics["sada_train_sample"]["ids_sha256"] = ids_fingerprint(train_sel["SegmentID"].astype(str).tolist())
        valid_pool, valid_drop = eval_rows(frames["valid"], cfg.data.max_audio_s)
        valid_pool = valid_pool[~valid_pool["unclear"] & ~valid_pool["censored"]]
        n_valid = int(cfg.data.in_training_eval_subset)
        valid_sel = valid_pool.sample(n=min(n_valid, len(valid_pool)), random_state=cfg.seed)
        test_sel, test_drop = eval_rows(frames["test"], cfg.data.max_audio_s)
        metrics["sada_valid_subset"] = {"segments": len(valid_sel), "files": int(valid_sel["FileName"].nunique()),
                                        "hours": round(float(valid_sel["SegmentLength"].sum()) / 3600, 3),
                                        "ids_sha256": ids_fingerprint(valid_sel["SegmentID"].astype(str).tolist())}
        metrics["sada_test_shortform"] = {"segments": len(test_sel), "dropped": test_drop,
                                          "hours": round(float(test_sel["SegmentLength"].sum()) / 3600, 3),
                                          "unclear": int(test_sel["unclear"].sum()),
                                          "censored": int(test_sel["censored"].sum())}
        metrics["reference_compression_ratio"] = {"sada_train_sample": compression_stats(train_sel["text"]),
                                                  "sada_test_shortform": compression_stats(test_sel["text"])}
        log.info("SADA sample: %.2f h in %d segments from %d recordings; valid subset %d; test %d segments",
                 metrics["sada_train_sample"]["hours"], len(train_sel), report.files, len(valid_sel), len(test_sel))

        if args.max_files:
            keep = lambda df: df[df["FileName"].isin(sorted(df["FileName"].unique())[: args.max_files])]  # noqa: E731
            train_sel, valid_sel, test_sel = keep(train_sel), keep(valid_sel), keep(test_sel)

        if not args.metadata_only:
            # ---- SADA audio: test recordings are kept (long-form evaluation), training ones deleted after cutting
            test_files = sorted(test_sel["FileName"].unique()) if args.max_files else sorted(frames["test"]["FileName"].unique())
            for name, df, keep_wav in (("sada_valid", valid_sel, False), ("sada_test", test_sel, True),
                                       ("sada_train", train_sel, False)):
                files = sorted(df["FileName"].unique())
                fetch_all(files if name != "sada_test" else test_files, wav_root, args.workers)
                ds = build_dataset(sada_rows_with_flags(df, wav_root), out_dir / name)
                log.info("%s: %d segments -> %s", name, len(ds), out_dir / name)
                if not keep_wav:
                    for f in files:
                        if f not in set(test_files):
                            (wav_root / f).unlink(missing_ok=True)
            metrics["sada_test_recordings"] = {"files": len(test_files),
                                               "sha256": {f: sha256(wav_root / f) for f in test_files}}
            # ---- MGB-3
            m_root = data_dir / "mgb3"
            for split, drop_unclear in (("train", True), ("test", False)):
                path = mgb3.download_split(split, m_root)
                rows = mgb3.segment_rows(path, split, drop_unclear=drop_unclear)
                if args.max_files:
                    rows = (r for _, r in zip(range(50), rows))
                ds = build_dataset(rows, out_dir / f"mgb3_{split}")
                secs = sum(e - b for b, e in zip(ds["begin_time"], ds["end_time"]))
                metrics[f"mgb3_{split}"] = {"segments": len(ds), "hours": round(secs / 3600, 3),
                                            "parquet_sha256": sha256(path)}
                log.info("mgb3_%s: %d segments, %.2f h", split, len(ds), secs / 3600)

    path = write_run_record(
        "prepare_ar" + (f"_smoke{args.max_files}" if args.max_files else "") + ("_metadata" if args.metadata_only else ""),
        config={"sample_plan": {"hours": dict(s_cfg.sample_hours), "female_share": float(s_cfg.female_share),
                                "min_s": float(s_cfg.min_segment_s), "max_s": float(s_cfg.max_segment_s),
                                "seed": cfg.seed, "excluded": "shows of the SADA test split"},
                "max_audio_s": cfg.data.max_audio_s, "valid_subset": n_valid, "config_file": cfg.config_path},
        model_id=None,
        dataset={"sada": f"kaggle:{sada.KAGGLE_DATASET} v{sada.KAGGLE_VERSION}", "mgb3": mgb3.HF_DATASET},
        metrics=metrics,
        runtime_s=timer.elapsed,
        runs_dir=args.runs_dir,
    )
    log.info("-> %s", path.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
