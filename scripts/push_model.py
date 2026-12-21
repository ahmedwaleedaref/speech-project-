"""Push the fine-tuned model (and optionally its CTranslate2 export) to the Hugging Face Hub with a model card.

The card's numbers are copied from run records only: the training record (validation-subset WER) and, when
found, the short-form / long-form evaluation records of the fine-tuned model and of the zero-shot base model.
Each number in the card names the record it comes from. Writes a ``push_<model>`` run record with the Hub
commit id. The token comes from the ``HF_TOKEN`` environment variable and needs write access.

    python scripts/push_model.py --model-dir outputs/en/train_whisper-small-ami-en/whisper-small-ami-en \\
        --train-record reports/runs/<...>_train_whisper-small-ami-en.json --records-dirs reports/runs
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from asrx.config import load_config
from asrx.runs import RUNS_DIR, write_run_record
from asrx.text import main_normalization

MODEL_FILES = ("config.json", "generation_config.json", "model.safetensors", "preprocessor_config.json",
               "processor_config.json", "tokenizer.json", "tokenizer_config.json")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="configs/en_ami.yaml")
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--train-record", type=Path, required=True)
    p.add_argument("--records-dirs", type=Path, nargs="+", default=[RUNS_DIR],
                   help="where to look for evaluation records (newest match wins)")
    p.add_argument("--ct2-dir", type=Path, default=None, help="CTranslate2 export, uploaded under ctranslate2/")
    p.add_argument("--repo", default=None, help="default: model.push_repo, else model.hub_repo")
    p.add_argument("--public", action="store_true", help="create the repo public (default: model.hub_private)")
    p.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    p.add_argument("--dry-run", action="store_true", help="print the card, push nothing")
    return p.parse_args(argv)


def find_record(dirs: list[Path], name: str) -> Path | None:
    """Newest ``<timestamp>_<name>.json`` across ``dirs``."""
    matches = [p for d in dirs for p in d.glob(f"*_{name}.json")]
    return max(matches, key=lambda p: p.name) if matches else None


def pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.1f}"


def result_specs(language: str, base: str, tuned: str) -> list[tuple[str, str, str]]:
    """(label, base record name, fine-tuned record name) of the evaluations shown in the card."""
    if language == "ar":
        return [("SADA test segments (greedy)", f"shortform_{base}_sada_test_greedy",
                 f"shortform_{tuned}_sada_test_greedy_finetuned"),
                ("MGB-3 test segments (greedy, mean over 4 annotators)", f"shortform_{base}_mgb3_test_greedy",
                 f"shortform_{tuned}_mgb3_test_greedy_finetuned"),
                ("SADA full test recordings, our WhisperX pipeline (transcribed regions)",
                 f"longform_B_{base}_tau30_bs16", f"longform_B_{tuned}_tau30_bs16")]
    return [("AMI IHM test segments (greedy)", f"shortform_{base}_ihm_test_greedy", f"shortform_{tuned}_ihm_test_greedy_finetuned"),
            ("AMI SDM test segments (greedy)", f"shortform_{base}_sdm_test_greedy", f"shortform_{tuned}_sdm_test_greedy_finetuned"),
            ("AMI 16 full test meetings, our WhisperX pipeline", f"longform_B_{base}_tau30_bs16", f"longform_B_{tuned}_tau30_bs16")]


def results_rows(dirs: list[Path], base: str, tuned: str, language: str = "en") -> list[tuple[str, str, str, list[str]]]:
    """(evaluation, base WER, fine-tuned WER, source records) for each evaluation found in ``dirs``."""
    specs = result_specs(language, base, tuned)
    head = main_normalization(language)
    rows = []
    for label, base_name, tuned_name in specs:
        recs = [find_record(dirs, base_name), find_record(dirs, tuned_name)]
        if recs[1] is None:
            continue
        wers = []
        for r in recs:
            if r is None:
                wers.append(None)
                continue
            m = json.loads(r.read_text())["metrics"]
            wers.append(m[head]["wer"])
        rows.append((label, pct(wers[0]), pct(wers[1]), [r.name for r in recs if r]))
    return rows


def card_header(language: str, base_id: str, train: dict) -> list[str]:
    """Card metadata and the one-paragraph description, per language."""
    kept = train["dataset"]["train_filter"]["kept"]
    if language == "ar":
        src = train["dataset"].get("train_sources", {})
        return [
            "---", "language: ar", "license: cc-by-nc-sa-4.0", f"base_model: {base_id}",
            "datasets: [ArabicSpeech/MGB-3]", "pipeline_tag: automatic-speech-recognition",
            "tags: [whisper, arabic, dialects, broadcast]", "---", "",
            f"`{base_id}` fine-tuned on Arabic broadcast speech: a sample of SADA 2022 (Saudi TV, official Kaggle "
            "release `sdaiancai/sada2022`, CC BY-NC-SA 4.0) drawn only from shows absent from SADA's test split, "
            f"plus MGB-3 train (Egyptian); {kept:,} segments ({src.get('sada', 0):,} SADA, {src.get('mgb3', 0):,} "
            "MGB-3). Transcripts keep hamza forms and punctuation; diacritics and annotation marks are removed. "
            "Because SADA is licensed CC BY-NC-SA 4.0, this model is released under the same licence "
            "(non-commercial, share-alike).", ""]
    return [
        "---", "language: en", "license: apache-2.0", f"base_model: {base_id}", "datasets: [edinburghcstr/ami]",
        "pipeline_tag: automatic-speech-recognition", "tags: [whisper, ami, meetings]", "---", "",
        f"`{base_id}` fine-tuned on the AMI meeting corpus (individual headset microphones, train split, "
        f"{kept:,} segments). Transcripts are lowercased except *I* and spelled "
        "letters, with fillers (uh, um, mm-hmm) kept and no punctuation added.", ""]


def build_card(repo: str, base_id: str, train: dict, train_name: str, rows, language: str = "en") -> str:
    """Model card markdown: metadata, training setup and results, every number with its source record."""
    t, m = train["config"]["train"], train["metrics"]
    zs, best = m.get("zero_shot_eval") or {}, m.get("best_eval") or {}
    header = card_header(language, base_id, train)
    sep = header.index("---", 1) + 1
    lines = header[:sep] + ["", f"# {repo.split('/')[-1]}"] + header[sep:] + [
        "## Training", "",
        f"- {m['global_step']:,} steps, effective batch {m['effective_batch']}, {m['epoch']:.2f} epochs; "
        f"learning rate {t['learning_rate']} ({t['lr_scheduler_type']}, {t['warmup_steps']} warm-up steps)",
        f"- fp16: {t.get('fp16')}, gradient checkpointing: {t.get('gradient_checkpointing')}, "
        f"SpecAugment: {t.get('apply_spec_augment')} (time-mask probability {t.get('mask_time_prob')})",
        f"- Best checkpoint chosen by WER on a fixed {train['dataset']['eval_segments']:,}-segment validation subset: "
        f"{pct(best.get('wer'))} % at step {best.get('step')} (zero-shot on the same subset: {pct(zs.get('wer'))} %). "
        f"Source: `{train_name}`", "",
    ]
    if rows:
        norm = ("Arabic normalization: no diacritics or punctuation, alef forms and digits unified"
                if language == "ar" else "Whisper English normalization")
        lines += [f"## Results (WER %, {norm})", "",
                  f"| Evaluation | {base_id} | this model | Run records |", "|---|---:|---:|---|"]
        lines += [f"| {label} | {b} | {f} | {', '.join(f'`{n}`' for n in names)} |" for label, b, f, names in rows]
        lines.append("")
    lines += ["## Usage", "", "```python", "from transformers import pipeline",
              f'asr = pipeline("automatic-speech-recognition", model="{repo}")',
              f'print(asr("{"meeting" if language == "en" else "audio"}.wav", generate_kwargs={{"language": "{language}", "task": "transcribe"}})["text"])',
              "```", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    repo = args.repo or cfg.model.get("push_repo") or cfg.model.hub_repo
    private = not args.public and bool(cfg.model.get("hub_private", True))
    train = json.loads(args.train_record.read_text())
    base_id = train["model_id"]
    rows = results_rows(args.records_dirs + [args.train_record.parent], base_id.split("/")[-1], args.model_dir.name,
                        cfg.language)
    card = build_card(repo, base_id, train, args.train_record.name, rows, cfg.language)
    if args.dry_run:
        print(card)
        return 0

    from huggingface_hub import CommitOperationAdd, HfApi

    token = (os.environ.get("HF_TOKEN") or "").strip() or None
    api = HfApi(token=token)
    role = ((api.whoami().get("auth", {}) or {}).get("accessToken", {}) or {}).get("role")
    if role == "read":
        print("HF_TOKEN is a read-only token: create one with the Write role (or a fine-grained token with write "
              f"access to {repo}) and store it as HF_TOKEN.", file=sys.stderr)
        return 1
    missing = [f for f in MODEL_FILES if not (args.model_dir / f).exists()]
    if missing:
        print(f"{args.model_dir} lacks {missing}", file=sys.stderr)
        return 1
    ops = [CommitOperationAdd(path_in_repo=f, path_or_fileobj=str(args.model_dir / f)) for f in MODEL_FILES]
    ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card.encode()))
    if args.ct2_dir:
        ops += [CommitOperationAdd(path_in_repo=f"ctranslate2/{p.relative_to(args.ct2_dir)}", path_or_fileobj=str(p))
                for p in sorted(args.ct2_dir.rglob("*")) if p.is_file()]
    api.create_repo(repo, private=private, exist_ok=True)
    commit = api.create_commit(repo, operations=ops, commit_message=f"Upload {args.model_dir.name} ({train['name']})")
    record = write_run_record(
        f"push_{args.model_dir.name}", model_id=repo,
        metrics={"files": len(ops), "results_rows": [list(r) for r in rows]},
        extra={"repo": repo, "private": private, "commit": commit.oid, "url": commit.commit_url,
               "train_record": args.train_record.name, "ct2": bool(args.ct2_dir)},
        runs_dir=args.runs_dir)
    print(f"pushed {len(ops)} files to {repo} ({'private' if private else 'public'}), commit {commit.oid[:10]} -> {record.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
