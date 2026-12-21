"""Error and bias analysis: zero-shot whisper-small vs the fine-tuned model on the test segments (CPU, saved
predictions).

For each test set (English: AMI ihm, sdm; Arabic: sada, mgb3) reads the two greedy full-test prediction files named
in the run records and compares them on the same segments: top substitutions / deletions / insertions, WER per
group, repetition-loop segments, and how many segments got better or worse. Groups: English per meeting and
duration bucket; Arabic per duration bucket and per ``data.bias_groups`` (dialect, gender, age, environment), plus
dialect×gender and whether the reference was flagged unclear/bleeped. Groups with fewer than
``data.min_group_segments`` segments are kept but marked ``small``. MGB-3 is compared against its first annotator
(the multi-reference WER is in the short-form records). Writes one run record, ``error_analysis_<tuned>_vs_<base>``.

    python scripts/analyze_finetune.py
    python scripts/analyze_finetune.py --config configs/ar_sada.yaml
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

from asrx.config import load_config
from asrx.evaluate.error_analysis import compare_systems
from asrx.runs import RUNS_DIR, Timer, write_run_record
from asrx.text import get_normalizer, main_normalization


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="configs/en_ami.yaml")
    p.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    p.add_argument("--base", default="whisper-small", help="baseline record name part")
    p.add_argument("--tuned", default=None, help="fine-tuned record name part, default: the config's model name")
    p.add_argument("--tag", default="finetuned", help="tag of the fine-tuned records")
    p.add_argument("--mics", "--eval-sets", dest="mics", nargs="+", default=None,
                   help="default: data.eval_configs (English) / data.eval_sets (Arabic)")
    p.add_argument("--normalization", default=None, help="default: the language's headline normalization")
    p.add_argument("--min-repeats", type=int, default=5, help="repeated 5-grams that mark a segment as a loop")
    p.add_argument("--top", type=int, default=20)
    return p.parse_args(argv)


def latest_record(runs_dir: Path, name: str) -> Path:
    """Newest record whose name is exactly ``name``."""
    paths = [p for p in sorted(runs_dir.glob(f"*_{name}.json")) if json.loads(p.read_text())["name"] == name]
    if not paths:
        raise FileNotFoundError(f"no run record named {name} in {runs_dir}")
    return paths[-1]


def load_rows(runs_dir: Path, record: Path) -> dict[str, dict]:
    rec = json.loads(record.read_text())
    if rec["dataset"].get("subset") != "full":
        raise ValueError(f"{record.name} is not a full-test run")
    with gzip.open(runs_dir / "predictions" / rec["extra"]["predictions"], "rt") as fh:
        return {row["audio_id"]: row for row in map(json.loads, fh)}


def duration_bucket(edges: list[float]):
    def fn(row: dict) -> str:
        lo = 0.0
        for hi in edges:
            if row["duration"] < hi:
                return f"{lo:g}-{hi:g}s"
            lo = hi
        return f">{lo:g}s"
    return fn


def tuned_name(cfg) -> str:
    """The fine-tuned model's name as train.py saves it (push repo name, else ``<base>-<name_suffix>``)."""
    repo = cfg.model.get("push_repo") or cfg.model.get("hub_repo")
    if repo:
        return repo.split("/")[-1]
    return cfg.model.base.split("/")[-1] + "-" + cfg.model.get("name_suffix", "ami-en")


def group_functions(cfg) -> dict:
    """Group key functions for :func:`compare_systems`, by language."""
    groups = {"duration": duration_bucket(list(cfg.evaluate.duration_buckets_s))}
    if cfg.language == "en":
        return {"meeting": lambda r: r["meeting_id"], **groups}
    for g in cfg.data.get("bias_groups", []):
        groups[g] = lambda r, g=g: str(r.get(g, "Unknown"))
    groups["dialect_gender"] = lambda r: f"{r.get('dialect', 'Unknown')}|{r.get('gender', 'Unknown')}"
    groups["flagged"] = lambda r: "unclear_or_bleeped" if r.get("unclear") or r.get("censored") else "clean_reference"
    return groups


def mark_small_groups(result: dict, min_segments: int) -> None:
    """Flag groups below ``min_segments`` (``small: true``); their WER is too noisy to compare on its own."""
    for side in ("a", "b"):
        for groups in result[side]["by_group"].values():
            for stats in groups.values():
                stats["small"] = stats["segments"] < min_segments


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    args.tuned = args.tuned or tuned_name(cfg)
    args.mics = args.mics or list(cfg.data.eval_configs if cfg.language == "en" else cfg.data.eval_sets)
    args.normalization = args.normalization or main_normalization(cfg.language)
    normalizer = get_normalizer(cfg.language, args.normalization)
    groups = group_functions(cfg)
    min_segments = int(cfg.data.get("min_group_segments", 0))
    timer = Timer()
    metrics, sources = {}, []
    with timer:
        for mic in args.mics:
            rec_a = latest_record(args.runs_dir, f"shortform_{args.base}_{mic}_test_greedy")
            rec_b = latest_record(args.runs_dir, f"shortform_{args.tuned}_{mic}_test_greedy_{args.tag}")
            sources += [rec_a.name, rec_b.name]
            res = compare_systems(load_rows(args.runs_dir, rec_a), load_rows(args.runs_dir, rec_b), normalizer,
                                  groups, args.min_repeats, args.top)
            mark_small_groups(res, min_segments)
            metrics[mic] = {"baseline": res["a"], "finetuned": res["b"], "changes": res["changes_a_to_b"],
                            "segments": res["segments"]}
            a, b, ch = res["a"], res["b"], res["changes_a_to_b"]
            print(f"{mic}: WER {a['overall']['wer']:.4f} -> {b['overall']['wer']:.4f} | loops {a['looping_segments']} -> "
                  f"{b['looping_segments']} | segments better {ch['better']} worse {ch['worse']} equal {ch['equal']}")
    path = write_run_record(
        f"error_analysis_{args.tuned}_vs_{args.base}",
        config={"normalization": args.normalization, "min_repeats": args.min_repeats, "ngram": 5, "top": args.top,
                "duration_buckets_s": list(cfg.evaluate.duration_buckets_s), "config_file": args.config,
                "groups": list(groups), "min_group_segments": min_segments},
        model_id=None,
        dataset={"hf_dataset": cfg.data.get("hf_dataset", "prepared by scripts/prepare_ar.py"), "split": "test",
                 "subset": "full", "mics": args.mics},
        metrics=metrics,
        runtime_s=timer.elapsed,
        extra={"sources": sources},
        runs_dir=args.runs_dir,
    )
    print(f"-> {path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
