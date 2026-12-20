"""Does a beam-search loop reinforce itself? Per-repeat probabilities of looping outputs (teacher forcing).

For a seeded sample of beam outputs that loop (at least 5 repeated word 5-grams, as in analyze_shortform.py),
the model is run once over its own looping text, conditioned on the audio. At every point where one repeat of the
loop has ended, we read two numbers from the model's next-token distribution:

  * P(repeat): probability of the token that starts the next repeat (what the loop actually did);
  * P(stop):   probability of end-of-text (what a correct short answer would do).

It also counts, over all looping outputs of each run, how often the model's own score of the loop (mean token
log-prob, saved with the predictions) is higher than its score of the greedy output for the same audio.

The same pass is repeated with the audio replaced by silence of the same length, to see how much the audio still
steers the decoder once the loop has started. (The features are padded to 30 s, so every silent input is the same;
under silence the result depends on the text alone, and samples sharing a loop text give identical curves.) Probabilities are the model's raw distribution (no token suppression),
in float32 (float16 for the models in --fp16), so they can differ slightly from the fp16 Kaggle runs. Only loops with a fixed period of 1–8 words are
used ("yeah. yeah. yeah." has period 1, "it's very, it's very," period 2); counting loops ("one, two, three") are
skipped and counted.

    python scripts/analyze_loop_probs.py --runs small_ihm small_sdm --per-run 30
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import random
import re
import statistics
import sys
from pathlib import Path

import numpy as np
import torch

from asrx.audio import load_audio
from asrx.evaluate.metrics import repeated_ngrams
from asrx.runs import RUNS_DIR, REPO_ROOT, Timer, write_run_record
from asrx.transcribe import WhisperTranscriber

HF_DATASET = "edinburghcstr/ami"
CLIP_DIR = REPO_ROOT / "data" / "en" / "loop_clips"
CHECKPOINTS = (1, 2, 3, 5, 10, 20, 40)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", nargs="+", default=["small_ihm", "small_sdm", "large-v3_ihm", "large-v3_sdm"],
                   help="<model>_<mic> pairs whose beam run is analysed")
    p.add_argument("--per-run", type=int, default=30, help="looping utterances sampled per run")
    p.add_argument("--min-repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--fp16", nargs="*", default=["large-v3"], help="models scored in float16 (large-v3 does not fit a 4 GB GPU in float32)")
    p.add_argument("--runs-dir", type=Path, default=RUNS_DIR, help="where the run record is written")
    p.add_argument("--predictions-dir", type=Path, default=RUNS_DIR / "predictions")
    return p.parse_args(argv)


# ----------------------------------------------------------------------------- data

def load_predictions(pred_dir: Path, model: str, mic: str, decoding: str) -> dict[str, dict]:
    paths = sorted(pred_dir.glob(f"*_shortform_whisper-{model}_{mic}_test_{decoding}.jsonl.gz"))
    if not paths:
        raise FileNotFoundError(f"no predictions for whisper-{model} {mic} {decoding} in {pred_dir}")
    with gzip.open(paths[-1], "rt", encoding="utf-8") as fh:
        return {r["audio_id"]: r for r in map(json.loads, fh)} | {"__file__": paths[-1].name}


def fetch_clips(audio_ids: set[str], mic: str) -> dict[str, np.ndarray]:
    """16 kHz audio of the given test segments, cached as WAV under data/en/loop_clips (reads only the row groups needed)."""
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import HfFileSystem

    CLIP_DIR.mkdir(parents=True, exist_ok=True)
    out = {a: load_audio(CLIP_DIR / f"{a}.wav") for a in audio_ids if (CLIP_DIR / f"{a}.wav").exists()}
    todo = set(audio_ids) - set(out)
    if not todo:
        return out
    fs = HfFileSystem()
    for shard in sorted(fs.glob(f"datasets/{HF_DATASET}/{mic}/test-*.parquet")):
        with fs.open(shard, block_size=2**16, cache_type="none") as fh:
            pf = pq.ParquetFile(fh)
            ids = pf.read(columns=["audio_id"]).column(0).to_pylist()
            starts = np.cumsum([0] + [pf.metadata.row_group(g).num_rows for g in range(pf.metadata.num_row_groups)])
            groups = sorted({int(np.searchsorted(starts, row, side="right") - 1) for row, a in enumerate(ids) if a in todo})
            for g in groups:
                table = pf.read_row_group(g, columns=["audio_id", "audio"])
                for a, audio in zip(table.column("audio_id").to_pylist(), table.column("audio").to_pylist()):
                    if a in todo:
                        x, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
                        sf.write(CLIP_DIR / f"{a}.wav", x.clip(-1, 1), sr, subtype="PCM_16")
                        out[a] = load_audio(CLIP_DIR / f"{a}.wav")
                        todo.discard(a)
        if not todo:
            break
    if todo:
        raise RuntimeError(f"segments not found in {mic}/test: {sorted(todo)[:5]} ...")
    return out


# ----------------------------------------------------------------------------- loop structure

def word_spans(tok, ids: list[int]) -> list[tuple[int, int]]:
    """Token index ranges [start, end) of the words of a token sequence (a word starts at a token with a leading space)."""
    pieces = tok.convert_ids_to_tokens(ids)
    starts = [i for i, p in enumerate(pieces) if i == 0 or p.startswith("Ġ")]
    return [(s, e) for s, e in zip(starts, starts[1:] + [len(ids)])]


def find_period(words: list[str], max_period: int = 8) -> tuple[int, int] | None:
    """(period, start) of a repeating word pattern, comparing words without case or punctuation."""
    w = [re.sub(r"[^\w']", "", x.lower()) for x in words]
    for p in range(1, max_period + 1):
        tail = len(w) - p
        if tail < 3 * p or sum(w[i] == w[i + p] for i in range(tail)) < 0.9 * tail:
            continue
        for s in range(len(w) - 3 * p):
            if all(w[i] == w[i + p] for i in range(s, s + 2 * p)):
                return p, s
    return None


@torch.inference_mode()
def boundary_probs(tr: WhisperTranscriber, audio: np.ndarray, ids: list[int], boundaries: list[int]) -> dict:
    """P(next token actually generated) and P(end-of-text) at each boundary (token index where a repeat starts)."""
    feats = tr.features([audio])
    prefix = tr.prefix_ids
    seq = torch.tensor([prefix + ids], device=tr.device)
    logits = tr.model(input_features=feats, decoder_input_ids=seq).logits[0].float()
    logp = torch.log_softmax(logits, dim=-1)
    eos = tr.model.generation_config.eos_token_id
    out = {"repeat": [], "stop": []}
    for b in boundaries:  # position len(prefix) - 1 + b predicts token ids[b]
        row = logp[len(prefix) - 1 + b]
        out["repeat"].append(float(row[ids[b]].exp()))
        out["stop"].append(float(row[eos].exp()))
    return out


def summarize(curves: list[list[float]]) -> dict[str, dict[str, float]]:
    """Median (and quartiles) over loops of the value after k repeats, for each checkpoint k."""
    out = {}
    for k in CHECKPOINTS:
        vals = [c[k - 1] for c in curves if len(c) >= k]
        if len(vals) >= 3:
            q = statistics.quantiles(vals, n=4)
            out[str(k)] = {"median": statistics.median(vals), "q1": q[0], "q3": q[2], "n": len(vals)}
    return out


# ----------------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rng = random.Random(args.seed)
    metrics, sources, examples = {}, [], {}
    with Timer() as timer:
        for run in args.runs:
            model, mic = run.split("_")
            beam = load_predictions(args.predictions_dir, model, mic, "beam")
            greedy = load_predictions(args.predictions_dir, model, mic, "greedy")
            sources += [beam.pop("__file__"), greedy.pop("__file__")]
            looping = sorted(a for a, r in beam.items() if repeated_ngrams(r["hyp"].split()) >= args.min_repeats)
            sample = sorted(rng.sample(looping, min(args.per_run, len(looping))))
            clips = fetch_clips(set(sample), mic)
            fp16 = model in args.fp16
            tr = WhisperTranscriber(f"openai/whisper-{model}", device=args.device, fp16=fp16)
            tok = tr.processor.tokenizer
            curves = {"audio": {"repeat": [], "stop": []}, "silence": {"repeat": [], "stop": []}}
            skipped, used, ref_words = 0, [], []
            for a in sample:
                ids = tok(beam[a]["hyp"], add_special_tokens=False).input_ids
                spans = word_spans(tok, ids)
                words = [tok.decode(ids[s:e]).strip() for s, e in spans]
                found = find_period(words)
                if not found:
                    skipped += 1
                    continue
                p, s = found
                n_reps = (len(words) - s) // p
                # token index where repeat r starts, for r = 1 .. n_reps-1 (boundary after r complete repeats)
                boundaries = [spans[s + r * p][0] for r in range(1, n_reps)]
                for cond, audio in (("audio", clips[a]), ("silence", np.zeros_like(clips[a]))):
                    pr = boundary_probs(tr, audio, ids, boundaries)
                    curves[cond]["repeat"].append(pr["repeat"])
                    curves[cond]["stop"].append(pr["stop"])
                used.append(a)
                ref_words.append(len(beam[a]["ref"].split()))
                if len(examples) < 6 and a not in examples:
                    examples[a] = {"run": run, "ref": beam[a]["ref"], "greedy": greedy[a]["hyp"],
                                   "beam_start": " ".join(beam[a]["hyp"].split()[:12]), "period_words": p,
                                   "repeat_audio": [round(x, 4) for x in curves["audio"]["repeat"][-1][:20]],
                                   "stop_audio": [round(x, 4) for x in curves["audio"]["stop"][-1][:20]],
                                   "repeat_silence": [round(x, 4) for x in curves["silence"]["repeat"][-1][:20]]}
            # over ALL looping outputs: does the model score the loop higher than greedy's output for the same audio?
            # (avg_logprob = teacher-forced mean token log-prob saved with each prediction)
            higher = sum(beam[a]["avg_logprob"] > greedy[a]["avg_logprob"] for a in looping)
            metrics[run] = {
                "loop_scored_higher_than_greedy": higher,
                "median_avg_logprob_loop": statistics.median(beam[a]["avg_logprob"] for a in looping),
                "median_avg_logprob_greedy_same_utts": statistics.median(greedy[a]["avg_logprob"] for a in looping),
                "dtype": str(tr.dtype), "looping_in_run": len(looping), "sampled": len(sample), "analysed": len(used), "skipped_no_period": skipped,
                "median_ref_words": statistics.median(ref_words) if ref_words else None,
                "median_duration_s": statistics.median(beam[a]["duration"] for a in used) if used else None,
                **{f"{q}_{cond}": summarize(curves[cond][q]) for cond in curves for q in ("repeat", "stop")},
            }
            print(f"{run}: {len(used)}/{len(sample)} loops analysed (skipped {skipped})")
            for cond in curves:
                r, st = metrics[run][f"repeat_{cond}"], metrics[run][f"stop_{cond}"]
                print(f"  {cond:7} P(repeat) " + "  ".join(f"k={k}:{v['median']:.3f}" for k, v in r.items()))
                print(f"  {cond:7} P(stop)   " + "  ".join(f"k={k}:{v['median']:.4f}" for k, v in st.items()))
            del tr
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    path = write_run_record(
        "shortform_loop_probs",
        config={"runs": args.runs, "per_run": args.per_run, "min_repeats": args.min_repeats, "seed": args.seed,
                "checkpoints_repeats": list(CHECKPOINTS), "fp16_models": args.fp16, "silence": "zeros, same length as the clip"},
        model_id=None,
        dataset={"hf_dataset": HF_DATASET, "split": "test", "subset": "seeded sample of looping beam outputs"},
        metrics=metrics, runtime_s=round(timer.elapsed, 1), extra={"sources": sources, "examples": examples},
        runs_dir=args.runs_dir,
    )
    print(f"-> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
