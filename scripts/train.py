"""Fine-tune Whisper on segments and write a run record: AMI (English, Phase 3) or, with
``--config configs/ar_sada.yaml``, the SADA sample + MGB-3 train prepared by ``scripts/prepare_ar.py`` (Arabic;
evaluated during training on the fixed SADA valid subset).

Two modes:
  * timing run (``--timing-steps N``): N optimizer steps, no evaluation, no checkpoints; records the seconds
    per step and the peak GPU memory, to choose the step count and settings before the real run;
  * training run: evaluates on a fixed validation subset every ``train.eval_steps`` steps, keeps the best
    checkpoints, resumes automatically from the last checkpoint in ``--output-dir`` (e.g. on Google Drive),
    and saves the best model to ``<output-dir>/<model name>``.

The test split is never touched here; score the saved model with ``eval_shortform.py`` / ``eval_longform.py``.

Examples:
    # CPU smoke test (whisper-tiny, 32 streamed segments)
    python scripts/train.py --model openai/whisper-tiny --streaming --max-train-samples 32 --max-eval-samples 8 \\
        --output-dir /tmp/asrx-train-smoke train.max_steps=4 train.eval_steps=2 train.save_steps=2 \\
        train.per_device_train_batch_size=4 train.per_device_eval_batch_size=4 train.warmup_steps=1
    # timing run on the GPU
    python scripts/train.py --timing-steps 100
    # full run, checkpoints on Google Drive
    python scripts/train.py --output-dir /content/drive/MyDrive/whisperx-asr/train_en
    # Arabic
    python scripts/train.py --config configs/ar_sada.yaml --output-dir /content/drive/MyDrive/whisperx-asr/train_ar
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path

from asrx.config import load_config
from asrx.data.ami import HF_DATASET, load_segments
from asrx.runs import RUNS_DIR, Timer, write_run_record
from asrx.text import get_normalizer, main_normalization
from asrx.train import (
    TRAINING_TEXT,
    SegmentTransform,
    SpeechSeq2SeqCollator,
    StepTimer,
    eval_subset,
    ids_fingerprint,
    load_model,
    make_compute_metrics,
    select_segments,
    summarize_log_history,
    training_arguments,
)

log = logging.getLogger("train")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="configs/en_ami.yaml")
    p.add_argument("--model", default=None, help="base checkpoint, default: model.base")
    p.add_argument("--output-dir", type=Path, default=None, help="checkpoints and the final model")
    p.add_argument("--timing-steps", type=int, default=None, help="timing run: this many steps, no eval/checkpoints")
    p.add_argument("--max-train-samples", type=int, default=None, help="first N training segments (smoke tests)")
    p.add_argument("--max-eval-samples", type=int, default=None, help="default: data.in_training_eval_subset")
    p.add_argument("--streaming", action="store_true", help="stream the segments instead of downloading the splits")
    p.add_argument("--workers", type=int, default=None, help="data-loader workers, default: min(8, CPUs)")
    p.add_argument("--tag", default="", help="suffix for the run name")
    p.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    p.add_argument("--data-dir", type=Path, default=None, help="Arabic prepared data root, default: paths.data_dir")
    p.add_argument("overrides", nargs="*", help="config overrides key=value, e.g. train.max_steps=6800")
    return p.parse_intermixed_args(argv)  # options may follow the key=value overrides


def model_name(cfg, base: str) -> str:
    """Name of the fine-tuned model: the push repo's name (``model.push_repo``, else ``model.hub_repo``) for the
    configured base, else ``<base>-<model.name_suffix>`` (default suffix ``ami-en``)."""
    repo = cfg.model.get("push_repo") or cfg.model.get("hub_repo")
    if repo and base == cfg.model.base:
        return repo.split("/")[-1]
    return base.rstrip("/").split("/")[-1] + "-" + cfg.model.get("name_suffix", "ami-en")


def load_split(config: str, split: str, max_samples: int | None, streaming: bool):
    """One AMI split as a map-style Dataset (audio still WAV bytes)."""
    ds = load_segments(config, split, streaming=streaming, max_samples=max_samples)
    if streaming:  # smoke tests: materialize the few streamed rows
        from datasets import Dataset

        ds = Dataset.from_list([dict(r) for r in ds])
    return ds


def load_prepared(data_dir: Path, names: list[str], max_samples: int | None):
    """Arabic: the prepared segment datasets ``<data_dir>/prepared/<name>``, concatenated."""
    from datasets import concatenate_datasets, load_from_disk

    parts = []
    for n in names:
        path = Path(data_dir) / "prepared" / n
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run scripts/prepare_ar.py first")
        parts.append(load_from_disk(str(path)))
    ds = concatenate_datasets(parts) if len(parts) > 1 else parts[0]
    if max_samples:
        ds = ds.shuffle(seed=0).select(range(min(max_samples, len(ds))))  # smoke tests: a mix of all parts
    return ds


def load_data(cfg, args, tok, timing: bool, text_fn):
    """(train set, eval set or None, dataset info for the run record)."""
    n_eval = args.max_eval_samples or cfg.data.get("in_training_eval_subset")
    lim = (cfg.data.max_audio_s, cfg.data.max_label_tokens)
    if cfg.language == "en":
        mic = cfg.data.train_config
        train_ds, train_report = select_segments(
            load_split(mic, cfg.data.splits.train, args.max_train_samples, args.streaming), tok, *lim, text_fn)
        eval_ds = None
        if not timing:
            val_ds, _ = select_segments(
                load_split(mic, cfg.data.splits.validation, n_eval if args.streaming else None, args.streaming),
                tok, *lim, text_fn)
            eval_ds = eval_subset(val_ds, n_eval, cfg.seed)
        info = {"hf_dataset": HF_DATASET, "config": mic, "train_split": cfg.data.splits.train,
                "eval_split": None if timing else cfg.data.splits.validation}
    else:
        data_dir = args.data_dir or Path(cfg.paths.data_dir)
        train_names = ["sada_train", "mgb3_train"]
        train_ds, train_report = select_segments(load_prepared(data_dir, train_names, args.max_train_samples),
                                                 tok, *lim, text_fn)
        eval_ds = None
        if not timing:  # sada_valid is already the fixed random subset drawn by prepare_ar.py
            val_ds, _ = select_segments(load_prepared(data_dir, ["sada_valid"], None), tok, *lim, text_fn)
            eval_ds = eval_subset(val_ds, n_eval, cfg.seed)
        info = {"prepared_by": "scripts/prepare_ar.py", "train_sets": train_names,
                "train_sources": {s: int(sum(1 for x in train_ds["source"] if x == s)) for s in ("sada", "mgb3")},
                "eval_split": None if timing else "sada_valid"}
    info.update({
        "train_filter": train_report.as_dict(),
        "eval_segments": None if eval_ds is None else len(eval_ds),
        "eval_ids_sha256": None if eval_ds is None else ids_fingerprint(eval_ds["audio_id"]),
        "train_text_format": cfg.text.get("train_format", "prepared text" if cfg.language != "en" else None),
    })
    return train_ds, eval_ds, info


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for handler in logging.getLogger().handlers:  # the `kernels` package logs every layer lookup on the root logger
        handler.addFilter(lambda r: not r.getMessage().startswith("Using function/layer from repo"))
    cfg = load_config(args.config, args.overrides)
    from transformers import Seq2SeqTrainer, WhisperProcessor, set_seed
    from transformers.trainer_utils import get_last_checkpoint

    set_seed(cfg.seed)
    base = args.model or cfg.model.base
    train_cfg = dict(cfg.train)
    timing = args.timing_steps is not None
    processor = WhisperProcessor.from_pretrained(base, language=cfg.language, task=cfg.task)
    tok = processor.tokenizer

    # ---- data
    text_fn = TRAINING_TEXT[cfg.language]
    train_ds, eval_ds, dataset_info = load_data(cfg, args, tok, timing, text_fn)
    transform = SegmentTransform(processor.feature_extractor, tok, text_fn)
    train_ds = train_ds.with_transform(transform)
    if eval_ds is not None:
        eval_ds = eval_ds.with_transform(transform)

    # ---- model and trainer
    model = load_model(base, train_cfg, cfg.language, cfg.task)
    workers = args.workers if args.workers is not None else min(8, os.cpu_count() or 1)
    tmp_dir = None
    if timing:
        tmp_dir = tempfile.mkdtemp(prefix="asrx-timing-")
        output_dir = Path(tmp_dir)
        overrides = {"max_steps": args.timing_steps, "eval_strategy": "no", "save_strategy": "no",
                     "load_best_model_at_end": False, "eval_on_start": False, "logging_steps": 10}
    else:
        output_dir = args.output_dir or Path(cfg.paths.output_dir) / f"train_{model_name(cfg, base)}"
        overrides = {}
    resume = None if timing or not output_dir.exists() else get_last_checkpoint(str(output_dir))
    if resume:
        overrides["eval_on_start"] = False  # the checkpoint was already evaluated before the interruption
    targs = training_arguments(train_cfg, str(output_dir), cfg.seed, dataloader_num_workers=workers, **overrides)
    timer = StepTimer()
    trainer = Seq2SeqTrainer(
        model=model, args=targs, data_collator=SpeechSeq2SeqCollator(model.config.decoder_start_token_id),
        train_dataset=train_ds, eval_dataset=eval_ds, processing_class=processor,
        compute_metrics=make_compute_metrics(tok, get_normalizer(cfg.language, main_normalization(cfg.language))),
        callbacks=[timer])
    if resume:
        log.info("resuming from %s", resume)

    with Timer() as t:
        result = trainer.train(resume_from_checkpoint=resume)

    # ---- outputs and run record
    effective_batch = targs.per_device_train_batch_size * targs.gradient_accumulation_steps * max(1, targs.world_size)
    metrics = {
        "global_step": trainer.state.global_step,
        "epoch": trainer.state.epoch,
        "effective_batch": effective_batch,
        "examples_seen": trainer.state.global_step * effective_batch,
        "train_runtime_s": result.metrics.get("train_runtime"),
        "train_loss": result.metrics.get("train_loss"),
        **timer.summary(),
        **summarize_log_history(trainer.state.log_history),
    }
    final_dir = None
    if not timing:
        final_dir = output_dir / model_name(cfg, base)
        trainer.save_model(str(final_dir))  # the best checkpoint (load_best_model_at_end)
        processor.save_pretrained(str(final_dir))
        processor.feature_extractor.save_pretrained(str(final_dir))  # preprocessor_config.json, for the CT2 export
        metrics["best_checkpoint"] = trainer.state.best_model_checkpoint
    if timing:
        name = (f"train_timing_{base.split('/')[-1]}_bs{targs.per_device_train_batch_size}"
                f"_gc{int(bool(targs.gradient_checkpointing))}")
    else:
        name = f"train_{model_name(cfg, base)}"
    if args.max_train_samples:
        name += f"_n{args.max_train_samples}"
    name += f"_{args.tag}" if args.tag else ""
    record = write_run_record(
        name, config=dict(cfg), model_id=base, dataset=dataset_info, metrics=metrics, runtime_s=t.elapsed,
        extra={"output_dir": str(output_dir), "final_model_dir": str(final_dir) if final_dir else None,
               "resumed_from": resume, "dataloader_workers": workers, "device_count": targs.world_size},
        runs_dir=args.runs_dir)
    log.info("-> %s", record.name)
    if timing:
        log.info("timing: %.3f s/step (median), peak GPU memory %s GiB",
                 metrics["median_s_per_step"] or float("nan"), metrics["peak_gpu_mem_gib"])
        shutil.rmtree(tmp_dir, ignore_errors=True)
    else:
        log.info("best validation-subset WER: %s; model saved to %s", metrics["best_eval"], final_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
