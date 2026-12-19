"""Repetition-loop analysis of the short-form baselines (CPU, reads saved predictions only).

For every (model, mic) pair that has both a greedy and a beam full-test run record, counts the
segments whose hypothesis is a repetition loop (at least ``--min-repeats`` repeated 5-grams),
breaks them down by segment duration, and re-scores greedy and beam on the segments where
neither decoding loops. Writes one run record, ``shortform_loop_analysis``.

    python scripts/analyze_shortform.py
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

from asrx.config import load_config
from asrx.evaluate.metrics import repeated_ngrams, score
from asrx.runs import RUNS_DIR, Timer, write_run_record
from asrx.text.normalize_en import normalize


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="configs/en_ami.yaml")
    p.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    p.add_argument("--min-repeats", type=int, default=5, help="repeated 5-grams that mark a segment as a loop")
    p.add_argument("--normalization", default="standard")
    return p.parse_args(argv)


def full_run_records(runs_dir: Path) -> dict[tuple[str, str], dict[str, Path]]:
    """{(model, mic): {decoding: record path}} for full-test, untagged short-form runs (latest wins)."""
    pairs: dict[tuple[str, str], dict[str, Path]] = defaultdict(dict)
    for path in sorted(runs_dir.glob("*_shortform_*.json")):
        rec = json.loads(path.read_text())
        if rec["dataset"].get("subset") != "full" or not rec["name"].endswith(("_greedy", "_beam")):
            continue
        pairs[(rec["model_id"], rec["dataset"]["config"])][rec["config"]["decoding"]] = path
    return {k: v for k, v in pairs.items() if {"greedy", "beam"} <= v.keys()}


def load_predictions(runs_dir: Path, record_path: Path) -> dict[str, dict]:
    rec = json.loads(record_path.read_text())
    with gzip.open(runs_dir / "predictions" / rec["extra"]["predictions"], "rt") as fh:
        return {row["audio_id"]: row for row in map(json.loads, fh)}


def bucket(duration: float, edges: list[float]) -> str:
    lo = 0.0
    for hi in edges:
        if duration < hi:
            return f"{lo:g}-{hi:g}s"
        lo = hi
    return f">{lo:g}s"


def analyze_pair(greedy: dict[str, dict], beam: dict[str, dict], min_repeats: int, edges: list[float],
                 normalization: str) -> dict:
    """Loop statistics for both decodings and WER on the segments where neither loops."""
    if greedy.keys() != beam.keys():
        raise ValueError("greedy and beam predictions cover different segments")
    out: dict[str, object] = {}
    loops: dict[str, set[str]] = {}
    for name, preds in (("greedy", greedy), ("beam", beam)):
        looping = {k for k, r in preds.items() if repeated_ngrams(r["hyp"].split()) >= min_repeats}
        loops[name] = looping
        by_bucket: dict[str, int] = defaultdict(int)
        for k in looping:
            by_bucket[bucket(preds[k]["duration"], edges)] += 1
        out[name] = {
            "hyp_words": sum(len(r["hyp"].split()) for r in preds.values()),
            "looping_segments": len(looping),
            "looping_by_duration": dict(sorted(by_bucket.items())),
            "words_in_looping_segments": sum(len(preds[k]["hyp"].split()) for k in looping),
        }
    excluded = loops["greedy"] | loops["beam"]
    keep = [k for k in greedy if k not in excluded]
    refs = [normalize(greedy[k]["ref"], normalization) for k in keep]
    for name, preds in (("greedy", greedy), ("beam", beam)):
        s = score(refs, [normalize(preds[k]["hyp"], normalization) for k in keep])
        out[name]["without_loops"] = {key: s[key] for key in ("wer", "sub_rate", "del_rate", "ins_rate", "cer")}
    out["segments"] = len(greedy)
    out["excluded_segments"] = len(excluded)
    return out


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    edges = list(cfg.evaluate.duration_buckets_s)
    pairs = full_run_records(args.runs_dir)
    if not pairs:
        print("no (model, mic) pair with both greedy and beam full runs", file=sys.stderr)
        return 1
    timer = Timer()
    metrics, sources = {}, []
    with timer:
        for (model_id, mic), paths in sorted(pairs.items()):
            key = f"{model_id.split('/')[-1]}_{mic}"
            metrics[key] = analyze_pair(load_predictions(args.runs_dir, paths["greedy"]),
                                        load_predictions(args.runs_dir, paths["beam"]),
                                        args.min_repeats, edges, args.normalization)
            sources += [paths["greedy"].name, paths["beam"].name]
            g, b = metrics[key]["greedy"], metrics[key]["beam"]
            print(f"{key:24} looping segs greedy {g['looping_segments']:4} beam {b['looping_segments']:4} | "
                  f"WER without loops: greedy {g['without_loops']['wer']:.4f} beam {b['without_loops']['wer']:.4f}")
    path = write_run_record(
        "shortform_loop_analysis",
        config={"min_repeats": args.min_repeats, "ngram": 5, "normalization": args.normalization,
                "duration_buckets_s": edges, "config_file": args.config},
        model_id=None,
        dataset={"hf_dataset": cfg.data.hf_dataset, "split": "test", "subset": "full"},
        metrics=metrics,
        runtime_s=timer.elapsed,
        extra={"sources": sources},
        runs_dir=args.runs_dir,
    )
    print(f"-> {path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
