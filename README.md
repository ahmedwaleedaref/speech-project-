# whisperx-asr

Our own implementation of the **WhisperX** long-form speech recognition pipeline
(Bain et al., *WhisperX: Time-Accurate Speech Transcription of Long-Form Audio*, INTERSPEECH 2023),
with Whisper-small fine-tuned for **English** (AMI Meeting Corpus) and **Arabic** (SADA 2022 Saudi broadcast speech + MGB-3 Egyptian).

```
audio (16 kHz) → VAD frame scores (pyannote) → Cut & Merge (≤30 s chunks)
  → batched Whisper decoding (no previous-text conditioning, no timestamp tokens)
  → CTC forced alignment (wav2vec2) → word timestamps
  → speaker diarization (pyannote) → word→speaker assignment
  → JSON / SRT / "SPEAKER_00 [12.40–15.10]: text"
```

The official `whisperx` package is used **only** as a reference baseline in evaluation; it is not a dependency of the pipeline.

> Status: Phase 1 done (English data, normalization, zero-shot baselines). Phase 2 (the WhisperX pipeline) done: long-form results on the 16 AMI test meetings below. Phase 3 (fine-tuning whisper-small on AMI) done: 19.7 → 10.1 % WER on the IHM test segments, results below. Phase 5 (Arabic): whisper-small fine-tuned on 14.2 h of SADA + 4.2 h of MGB-3, 68.0 → 48.4 % WER on the SADA test segments and 62.3 → 39.3 % on MGB-3 test; the Arabic long-form run is still to come. See `DESIGN.md` for architecture and decisions.

## Setup

Requires Python ≥ 3.10 (developed on 3.11) and [uv](https://docs.astral.sh/uv/) (plain `pip` also works).

```bash
make setup                 # .venv with the pinned requirements.txt + `pip install -e .`
source .venv/bin/activate
make test                  # unit tests, CPU only, no HF token needed
make smoke                 # Whisper-tiny transcribes one public LibriSpeech clip on CPU
```

Gated pyannote models (`pyannote/segmentation-3.0`, `pyannote/speaker-diarization-3.1`, and
`pyannote/speaker-diarization-community-1`, whose PLDA file pyannote.audio 4 loads for every diarization pipeline)
need a Hugging Face token with access accepted on all three model pages, exported as `HF_TOKEN`. The token is read from the
environment only and is never written to disk.

## Running each phase

`make help` prints the commands. Training and full evaluation run on Kaggle (T4 ×2) or Colab via the
notebooks in `notebooks/`, which clone this repository, install it and call the scripts.

### Phase 1: English data and zero-shot baselines

```bash
make prepare-en         # AMI annotations + 16 full test meetings (Mix-Headset, from diarizers-community/ami) -> data/en/longform/
                        # also records dataset statistics and checks the refs against the HF test split
make eval-short-smoke   # 50 IHM test segments, whisper-tiny, CPU
```

Full baselines (whisper-small and whisper-large-v3 × IHM/SDM × greedy/beam 5): run
`notebooks/kaggle_eval_en.ipynb` on Kaggle (GPU T4 ×2, internet on), download `phase1_runs.zip`,
and unzip it into the repository so the run records land in `reports/runs/`.

Scoring uses two normalizations, always applied to both reference and hypothesis: `standard`
(Whisper's English normalizer, which removes fillers) and `verbatim` (same, but fillers and backchannels
are kept). See DESIGN.md §2.3.

### Phase 2: the WhisperX pipeline on full meetings

```python
import os
from pathlib import Path

from asrx.audio import load_audio
from asrx.config import load_config
from asrx.output import write_all
from asrx.pipeline import WhisperXPipeline

pipe = WhisperXPipeline(load_config("configs/en_ami.yaml"), token=os.environ["HF_TOKEN"])
result = pipe.run(load_audio("meeting.wav"))      # words with times and speakers, turns, chunks, timings
write_all(result, Path("meeting"))                  # meeting.json, meeting.srt, meeting.txt
```

Long-form evaluation on the 16 test meetings (systems A: plain Hugging Face long-form decoding, B: ours,
C: official `whisperx`; ablations τ = 15 s and batch 1): run `notebooks/kaggle_longform_en.ipynb` on Kaggle
(GPU T4 ×2, internet on, Kaggle secret `HF_TOKEN` with access accepted on the three pyannote model pages) and
download `phase2_runs.zip`. `python scripts/check_hf_access.py` checks the token without downloading anything.

### Phase 3: fine-tuning whisper-small on AMI

Run `notebooks/colab_train_en.ipynb` on Google Colab (L4 GPU, Colab secret `HF_TOKEN` with the **Write** role).
It runs a 100-step timing run, picks the step count (1 epoch if it fits, else 4,000), trains with checkpoints on
Google Drive (a disconnected session resumes), scores the best model on the IHM/SDM test segments and the 16 full
meetings, exports it to CTranslate2 and pushes both to the Hub (`model.hub_repo`, private). Download
`MyDrive/whisperx-asr/phase3_runs.zip` and unzip its `runs/` into `reports/runs/`.

```bash
make train-smoke                                   # 4 steps of whisper-tiny on 32 segments (laptop)
python scripts/train.py --timing-steps 100         # seconds per step and peak memory on the GPU
python scripts/train.py --output-dir /content/drive/MyDrive/whisperx-asr/train_en train.max_steps=6782
```
Error analysis (CPU, reads the saved predictions of the zero-shot and fine-tuned runs):

```bash
python scripts/analyze_finetune.py
```

Pipeline and metric details: DESIGN.md §3–4.

### Phase 5: Arabic (SADA + MGB-3)

Run `notebooks/colab_train_ar.ipynb` on Google Colab (L4 GPU, Colab secret `HF_TOKEN` with the **Write** role and
access to the gated pyannote models). It prepares the data, scores zero-shot `openai/whisper-small`, runs the timing
run, trains on the ~14 h show-disjoint SADA sample + MGB-3 train (checkpoints on Drive), scores the best model on SADA
test and MGB-3 test (with and without the loop guard), runs the error and bias analysis (dialect, gender, age,
environment) and the long-form pipeline on the 116 full SADA test recordings, then exports and pushes the model
(`model.push_repo`, private). Download `MyDrive/whisperx-asr-ar/phase5_ar_runs.zip` and unzip its `runs/` into
`reports/runs/`.

```bash
python scripts/prepare_ar.py --metadata-only                       # CSVs, split statistics, sample plan (laptop)
python scripts/prepare_ar.py --max-files 2 --data-dir /tmp/ar      # smoke test: 2 recordings per split, 50 MGB-3 rows
python scripts/eval_shortform.py --config configs/ar_sada.yaml --decoding greedy     # SADA + MGB-3 test
python scripts/eval_shortform.py --config configs/ar_sada.yaml --decoding greedy --no-loop-guard
python scripts/train.py --config configs/ar_sada.yaml --output-dir /content/drive/MyDrive/whisperx-asr-ar/train_ar
python scripts/analyze_finetune.py --config configs/ar_sada.yaml
python scripts/eval_longform.py --config configs/ar_sada.yaml --system B --model <model dir>
```

Data, text normalization and scoring choices: DESIGN.md §6 and decisions 46–53.

## Results

Every number in this section comes from a run record in `reports/runs/`.

### Datasets

English, AMI Meeting Corpus (source: `reports/runs/20261218T223845Z_prepare_en_longform.json`).

| Config | Split | Segments | Hours | Meetings | Speakers | Median seg. (s) | Max seg. (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| ihm | train | 108,502 | 77.89 | 137 | 155 | 1.62 | 33.18 |
| ihm | validation | 13,098 | 8.94 | 18 | 21 | 1.60 | 24.22 |
| ihm | test | 12,643 | 8.68 | 16 | 16 | 1.50 | 26.17 |
| sdm | train | 107,319 | 76.92 | 135 | 155 | 1.62 | 33.18 |
| sdm | validation | 13,098 | 8.94 | 18 | 21 | 1.60 | 24.22 |
| sdm | test | 12,643 | 8.68 | 16 | 16 | 1.50 | 26.17 |

Training filter (IHM train): 108,498 of 108,502 segments kept; dropped 4 longer than 30 s, 0 over 448 label tokens, 0 empty. Train/test speaker overlap: 0.

Long-form test set: 16 full AMI test meetings, 9.07 h, 89,677 reference words (Mix-Headset audio; references rebuilt from the manual word annotations v1.6.2). The Mix-Headset WAVs are taken from the Hugging Face copy `diarizers-community/ami`, since the AMI mirror kept answering HTTP 503 (DESIGN decision 33).

### Zero-shot baselines

Pretrained Whisper, no fine-tuning, on the full AMI test split (12,643 segments, 8.68 h per mic), run on
Kaggle (one T4 per mic, fp16) with `notebooks/kaggle_eval_en.ipynb`. No previous-text conditioning, no
timestamps, at most 225 new tokens. Rates are in %, corpus-level. WER/CER use the `standard`
normalization unless marked verbatim (DESIGN.md §2.3). RTF = decoding time / audio duration on one T4;
large-v3 with beam 5 ran out of memory at batch 16 and finished at batch 4, which raises its RTF.

| Model | Mic | Decoding | WER | Sub | Del | Ins | CER | WER verbatim | CER verbatim | Backchannel recall | RTF | Batch |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| whisper-small | IHM | greedy | 19.7 | 6.7 | 9.0 | 4.0 | 13.0 | 21.8 | 14.6 | 50.1 | 0.030 | 16 |
| whisper-small | IHM | beam 5 | 42.8 | 6.6 | 8.2 | 27.9 | 35.8 | 44.1 | 36.8 | 51.8 | 0.173 | 16 |
| whisper-small | SDM | greedy | 41.8 | 16.6 | 15.1 | 10.1 | 31.4 | 42.8 | 32.3 | 26.0 | 0.029 | 16 |
| whisper-small | SDM | beam 5 | 134.8 | 17.1 | 12.6 | 105.1 | 124.9 | 131.8 | 122.8 | 26.5 | 0.274 | 16 |
| whisper-large-v3 | IHM | greedy | 16.4 | 5.4 | 8.4 | 2.7 | 10.9 | 18.8 | 12.5 | 55.0 | 0.121 | 16 |
| whisper-large-v3 | IHM | beam 5 | 21.5 | 5.3 | 7.8 | 8.3 | 16.1 | 24.6 | 18.5 | 56.1 | 0.527 | 4 |
| whisper-large-v3 | SDM | greedy | 35.6 | 13.8 | 12.4 | 9.4 | 27.0 | 37.1 | 28.0 | 33.2 | 0.113 | 16 |
| whisper-large-v3 | SDM | beam 5 | 48.6 | 14.1 | 10.5 | 23.9 | 39.2 | 49.7 | 40.2 | 34.1 | 0.423 | 4 |

Sources: `20261219T131831Z_shortform_whisper-small_ihm_test_greedy.json`, `20261219T144853Z_shortform_whisper-small_ihm_test_beam.json`, `20261219T131758Z_shortform_whisper-small_sdm_test_greedy.json`, `20261219T154113Z_shortform_whisper-small_sdm_test_beam.json`, `20261219T155221Z_shortform_whisper-large-v3_ihm_test_greedy.json`, `20261219T202828Z_shortform_whisper-large-v3_ihm_test_beam.json`, `20261219T164021Z_shortform_whisper-large-v3_sdm_test_greedy.json`, `20261219T202156Z_shortform_whisper-large-v3_sdm_test_beam.json`

**Backchannels and fillers** (greedy, `verbatim` normalization; recall in %, reference count in brackets).
Whisper drops most fillers: `uh` and `um` are rarely transcribed, so the verbatim WER is always higher
than the standard WER.

| Model | Mic | `yeah` | `okay` | `right` | `mmhmm` | `um` | `uh` |
|---|---|---:|---:|---:|---:|---:|---:|
| whisper-small | IHM | 76.9 (3137) | 89.3 (907) | 76.5 (388) | 66.4 (464) | 10.7 (1291) | 1.4 (1778) |
| whisper-small | SDM | 41.5 (3137) | 48.4 (907) | 39.4 (388) | 16.8 (464) | 6.9 (1291) | 0.7 (1778) |
| whisper-large-v3 | IHM | 82.3 (3137) | 92.5 (907) | 85.6 (388) | 82.1 (464) | 11.5 (1291) | 5.6 (1778) |
| whisper-large-v3 | SDM | 51.5 (3137) | 57.3 (907) | 49.0 (388) | 37.5 (464) | 8.5 (1291) | 1.7 (1778) |

**Beam search loops on short segments.** With beam 5, some segments decode into a repetition loop that runs
to the 225-token limit (e.g. "Ha ha ha ha …" for a 4.9 s segment whose reference is "YEAH"). Beam search
ranks hypotheses by average log-probability per token, and a loop scores well on that. This explains the
large insertion rates in the beam rows. The table counts segments with at least 5 repeated 5-grams and
re-scores both decodings on the segments where neither loops (so its WER columns cover fewer segments
than the table above). Even without the loops, beam 5 is not better than greedy here, so greedy is the
default decoding (`configs/en_ami.yaml`). Produced by `scripts/analyze_shortform.py`.

| Model | Mic | Looping segments, greedy | Looping segments, beam | of which < 2 s | Segments excluded | WER greedy | WER beam |
|---|---|---:|---:|---:|---:|---:|---:|
| whisper-small | IHM | 5 | 149 | 128 | 150 | 18.3 | 18.7 |
| whisper-small | SDM | 6 | 552 | 516 | 554 | 39.8 | 41.4 |
| whisper-large-v3 | IHM | 1 | 53 | 40 | 53 | 16.4 | 16.4 |
| whisper-large-v3 | SDM | 0 | 83 | 62 | 83 | 35.5 | 36.1 |

Source: `20261219T235016Z_shortform_loop_analysis.json`

**Summary**
- whisper-large-v3 beats whisper-small with greedy decoding: 16.4 vs 19.7 % WER on IHM, 35.6 vs 41.8 % on SDM.
- The single distant microphone (SDM) roughly doubles the WER of the headset microphones (IHM).
- Beam 5, as run here, is worse than greedy in all four cases, mostly through repetition loops (insertions).
- These are the numbers fine-tuning on AMI (Phase 3) has to beat, especially on fillers and backchannels.

### Long-form pipeline (Phase 2)

The 16 full AMI test meetings (Mix-Headset recordings, 9.07 h, 89,512 reference words), all with
`openai/whisper-small`, greedy decoding, no previous-text conditioning, run on Kaggle (one T4 per lane) with
`notebooks/kaggle_longform_en.ipynb`. The audio comes from the Hugging Face copy `diarizers-community/ami`
(DESIGN.md, decision 33); both Kaggle sessions logged the same SHA-256 for every file as the laptop download.
Rates in %, corpus-level, `standard` normalization unless marked verbatim. Word segmentation: a hypothesis word
counts if both its boundaries are within 200 ms of a reference word (one-to-one). DER: collar 0, overlap scored.
RTF ASR = VAD + transcription; RTF full adds alignment and diarization (C: whisperx's transcription includes its VAD).

| System | Setup | WER | Sub | Del | Ins | WER verbatim | Repeated 5-grams | Word seg. P | Word seg. R | DER | cpWER | RTF ASR | RTF full |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | plain HF long-form (sequential, timestamps, temperature fallback) | 35.5 | 6.4 | 27.2 | 1.9 | 38.1 | 1880 | – | – | – | – | 0.0465 | 0.0465 |
| B | **ours**: VAD → Cut & Merge (τ = 30 s) → batched decoding (16) → alignment → diarization | 28.1 | 6.0 | 20.3 | 1.8 | 31.0 | 1469 | 74.5 | 60.8 | 17.7 | 33.1 | 0.0084 | 0.0639 |
| B | ours, τ = 15 s | 28.3 | 5.7 | 21.1 | 1.4 | 31.2 | 1092 | 75.0 | 60.3 | 17.7 | 33.2 | 0.0080¹ | 0.0652 |
| C | official `whisperx` 3.8.6 (same weights in CTranslate2, batch 16) | 27.5 | 5.3 | 20.8 | 1.4 | 30.4 | 725 | 75.8 | 61.2 | 17.7 | 32.2 | 0.0070 | 0.0694 |

¹ VAD reused from the τ = 30 s run (cache), so this is transcription only; RTF full counts the cached VAD and
diarization time.

**Batch size** (system B, τ = 30 s, same chunks; four meetings, one per series: EN2002a, ES2004a, IS1009a, TS3003a):

| Batch | WER | Repeated 5-grams | Decoding time (s) | Audio (s) |
|---:|---:|---:|---:|---:|
| 16 | 31.2 | 201 | 37.1 | 5665 |
| 1 | 31.0 | 94 | 175.4 | 5665 |

**Per meeting** (WER in %; repeated 5-grams in the hypothesis, and in the reference for comparison):

| Meeting | Audio (min) | WER A | WER B | WER C | Repeated 5-grams A / B / C / ref | DER B |
|---|---:|---:|---:|---:|---|---:|
| EN2002a | 35.7 | 56.5 | 39.9 | 40.5 | 44 / 166 / 158 / 93 | 24.0 |
| EN2002b | 29.8 | 99.3 | 38.7 | 38.3 | 891 / 31 / 28 / 58 | 22.5 |
| EN2002c | 49.5 | 36.1 | 35.4 | 35.1 | 107 / 206 / 68 / 134 | 23.0 |
| EN2002d | 36.8 | 47.9 | 42.7 | 40.8 | 69 / 264 / 23 / 55 | 23.4 |
| ES2004a | 19.8 | 22.9 | 21.7 | 21.7 | 8 / 10 / 11 / 19 | 18.1 |
| ES2004b | 38.9 | 22.2 | 20.1 | 19.8 | 73 / 46 / 46 / 45 | 11.8 |
| ES2004c | 37.7 | 23.8 | 21.8 | 22.4 | 36 / 34 / 34 / 48 | 11.7 |
| ES2004d | 37.0 | 30.9 | 29.9 | 26.8 | 124 / 186 / 31 / 39 | 18.6 |
| IS1009a | 13.8 | 25.2 | 25.8 | 25.0 | 5 / 2 / 3 / 4 | 19.6 |
| IS1009b | 34.2 | 18.5 | 19.0 | 19.2 | 64 / 74 / 72 / 72 | 14.1 |
| IS1009c | 30.1 | 22.1 | 17.1 | 16.9 | 42 / 45 / 50 / 45 | 9.8 |
| IS1009d | 32.1 | 19.7 | 20.4 | 19.2 | 62 / 129 / 41 / 44 | 16.0 |
| TS3003a | 25.1 | 23.8 | 18.6 | 19.3 | 21 / 23 / 18 / 19 | 19.0 |
| TS3003b | 36.8 | 18.5 | 18.6 | 17.9 | 76 / 74 / 70 / 77 | 11.5 |
| TS3003c | 42.8 | 23.2 | 18.6 | 19.2 | 171 / 40 / 40 / 45 | 13.0 |
| TS3003d | 44.1 | 31.3 | 27.1 | 25.0 | 87 / 139 / 32 / 31 | 20.6 |

Sources: `20261220T040250Z_longform_A_whisper-small.json`, `20261220T041257Z_longform_B_whisper-small_tau30_bs16.json`,
`20261220T042129Z_longform_B_whisper-small_tau15_bs16.json`, `20261220T042514Z_longform_B_whisper-small_tau30_bs1_4mtg.json`,
`20261220T130818Z_longform_C_whisper-small_bs16.json`; audio: `20261220T033701Z_prepare_en_longform.json`,
`20261220T122738Z_prepare_en_longform.json`

**Summary**
- Our pipeline (B) beats plain long-form decoding (A): 28.1 vs 35.5 % WER, and transcription is about 5.5× faster
  (RTF 0.0084 vs 0.0465 with VAD included).
- A's worst failure is EN2002b: it transcribed the meeting as "No." repeated (891 repeated 5-grams) and scored
  99.3 % WER, against 38.7 % for B. Sequential decoding can get stuck like this; decoding VAD chunks independently
  cannot carry a failure from one chunk into the next.
- The official `whisperx` (C) is 0.6 points better than ours (27.5 vs 28.1 %). The gap is mostly repetition: B has
  1,469 repeated 5-grams against C's 725 (the reference has 828), concentrated in five meetings (EN2002c/d,
  ES2004d, IS1009d, TS3003d). The cause is not investigated yet; batch 1 halves B's repeats on the four
  meetings above (94 vs 201) at the same WER.
- B and C get the same DER (17.7 %): both use `pyannote/speaker-diarization-3.1` on the same audio. Missed speech
  is the largest part (9.5 % of 17.7, from the run records).
- Merge window τ = 15 s instead of 30 s: same WER (28.3 vs 28.1 %), fewer repeats (1,092 vs 1,469).
- Batching 16 chunks makes transcription 4.7× faster than batch 1 (37.1 vs 175.4 s for 94 min of audio) at the same WER.
- Most errors are deletions (about 20 of the 28 points for B and C). The mixed recording contains overlapping
  speech, and Whisper writes at most one speaker at a time; this is a hypothesis for the error analysis, not a
  measured result.
- These numbers are not comparable with Phase 1's 19.7 %: Phase 1 decoded annotated segments from each speaker's
  own headset; here whole mixed recordings are segmented by the pipeline.
- Diarization dominates the run time (RTF 0.049 of B's 0.064).

### Fine-tuning (Phase 3)

`openai/whisper-small` fine-tuned on the AMI IHM training segments (108,498 segments, 77.9 h) for one epoch:
6,782 steps at batch 16 (108,512 examples), learning rate 1e-5 with 500 warm-up steps then linear decay, fp16,
SpecAugment, lightly cased targets that keep fillers (DESIGN.md §5). Trained on Google Colab (one NVIDIA L4) with
`notebooks/colab_train_en.ipynb`. A 100-step timing run chose gradient checkpointing off: 0.849 s/step at 14.9 GiB
peak memory, against 1.080 s/step at 5.2 GiB with it on. The session disconnected once and training resumed from
`checkpoint-500`. Median 0.843 s/step over the run; final training loss 0.234.

**Validation curve** (fixed 2,000-segment subset of the AMI validation split, greedy, `standard` normalization; step 0
is the model before fine-tuning). WER in %:

| Step | 0 | 500 | 1000 | 1500 | 2000 | 2500 | 3000 | 3500 | 4000 | 4500 | 5000 | 5500 | 6000 | 6500 | 6782 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| WER | 24.5 | 13.0 | 14.0 | 12.3 | 11.8 | 13.8 | 15.1 | 13.5 | 13.3 | 13.3 | 11.4 | **11.1** | 11.3 | 11.4 | 11.4 |
| Loss | 1.595 | 0.275 | 0.253 | 0.245 | 0.241 | 0.242 | 0.238 | 0.233 | 0.232 | 0.231 | 0.229 | 0.226 | 0.223 | 0.222 | 0.222 |

The step-5500 checkpoint (lowest WER) is the released model. The validation loss falls at every evaluation, but the
WER does not. The bumps at steps 1000 and 2500–4500 come with higher insertion rates (4.1 % and 3.9–5.3 %, against
2.3 % at the best step; from the training log, `reports/runs/logs/20261220T234733Z_train_whisper-small-ami-en.log`).

Model: [`WalledExodia1/whisper-small-ami-en`](https://huggingface.co/WalledExodia1/whisper-small-ami-en) (private
for now), with a CTranslate2 copy under `ctranslate2/` for `faster-whisper` / `whisperx`.

**AMI test segments** (full test split, 12,643 segments per mic, greedy, same setup as the zero-shot table above).
Rates in %. RTF is not comparable across rows: the zero-shot runs used a Kaggle T4 and the fine-tuned runs a Colab L4.

| Model | Mic | WER | Sub | Del | Ins | CER | WER verbatim | Backchannel recall | GPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| whisper-small, zero-shot | IHM | 19.7 | 6.7 | 9.0 | 4.0 | 13.0 | 21.8 | 50.1 | T4 |
| whisper-large-v3, zero-shot | IHM | 16.4 | 5.4 | 8.4 | 2.7 | 10.9 | 18.8 | 55.0 | T4 |
| **whisper-small, fine-tuned** | IHM | **10.1** | 5.3 | 2.6 | 2.2 | 6.0 | 10.2 | 90.5 | L4 |
| whisper-small, zero-shot | SDM | 41.8 | 16.6 | 15.1 | 10.1 | 31.4 | 42.8 | 26.0 | T4 |
| whisper-large-v3, zero-shot | SDM | 35.6 | 13.8 | 12.4 | 9.4 | 27.0 | 37.1 | 33.2 | T4 |
| **whisper-small, fine-tuned** | SDM | **34.8** | 12.3 | 16.9 | 5.6 | 26.9 | 34.4 | 65.3 | L4 |

**Backchannels and fillers** (greedy, `verbatim`; recall in %, reference count in brackets):

| Model | Mic | `yeah` | `okay` | `right` | `mmhmm` | `um` | `uh` |
|---|---|---:|---:|---:|---:|---:|---:|
| zero-shot | IHM | 76.9 (3137) | 89.3 (907) | 76.5 (388) | 66.4 (464) | 10.7 (1291) | 1.4 (1778) |
| fine-tuned | IHM | 93.0 (3137) | 94.2 (907) | 88.4 (388) | 90.5 (464) | 94.8 (1291) | 81.6 (1778) |
| zero-shot | SDM | 41.5 (3137) | 48.4 (907) | 39.4 (388) | 16.8 (464) | 6.9 (1291) | 0.7 (1778) |
| fine-tuned | SDM | 62.1 (3137) | 61.7 (907) | 46.9 (388) | 53.0 (464) | 77.4 (1291) | 71.3 (1778) |

**Error analysis** (zero-shot vs fine-tuned whisper-small, greedy, same 12,643 segments, `standard` normalization;
`scripts/analyze_finetune.py`):

| | IHM zero-shot | IHM fine-tuned | SDM zero-shot | SDM fine-tuned |
|---|---:|---:|---:|---:|
| Substitutions | 5,985 | 4,743 | 14,864 | 11,051 |
| Deletions | 8,046 | 2,288 | 13,529 | 15,109 |
| Insertions | 3,578 | 1,998 | 9,004 | 5,012 |
| WER < 2 s segments (7,335) | 33.9 | 16.9 | 89.6 | 63.0 |
| WER 2–5 s segments (3,427) | 18.9 | 10.2 | 38.8 | 37.2 |
| WER 5–15 s segments (1,848) | 14.1 | 6.9 | 23.4 | 20.1 |
| Looping segments (≥ 5 repeated 5-grams) | 5 | 1 | 6 | 6 |
| Segments better / worse than zero-shot | | 4,382 / 837 | | 5,305 / 1,952 |

- **Hallucinations on short segments are gone.** Zero-shot whisper-small inserts "ha" 904 times and "thank" 262
  times on IHM (843 "thank" on SDM); after fine-tuning neither is among the 20 most frequent insertions. On IHM
  the insertions fall from 3,578 to 1,998.
- **Fillers are now transcribed.** Recall of `um` rises from 10.7 to 94.8 % and `uh` from 1.4 to 81.6 % on IHM
  (`verbatim`; the `standard` WER ignores fillers).
- **Deletions fall the most** on IHM (8,046 → 2,288), at every segment length. The most deleted words are short
  function words, for example `the` (381 → 63), `i` (354 → 83) and `it` (393 → 138). One guess, not measured, is
  that zero-shot Whisper cleans up false starts and repeated words, which the AMI references keep word for word.
- **AMI spelling conventions are learned.** The most frequent zero-shot substitutions are format mismatches against
  the AMI references: `t → tv` (85) and `l → lcd` (38), where AMI writes letters separately ("T. V."), `okay → ok`
  (83) and `kay → okay` (56). None of these are in the fine-tuned top 20, which is led by `cause → because` (76)
  and `yep → yeah` (50).
- **Every test meeting improves on IHM** (per-meeting WER in the run record): from 13.8–29.3 % zero-shot to
  6.7–17.4 % fine-tuned. The four EN2002 meetings stay the hardest.
- **SDM gains less, and deletions rise** (13,529 → 15,109), mostly on segments under 2 s (deletion rate 16.7 →
  31.0 %). Substitutions and insertions both fall, so WER still drops 7 points. The model was trained only on
  headset audio. One possible reason, not tested: in headset recordings the other speakers are audible but quiet
  and are not in the reference, so the model may have learned to skip quiet speech, and on the distant mic all
  speech is quiet.
- Fine-tuned whisper-small beats zero-shot whisper-large-v3 on both mics (10.1 vs 16.4 % IHM, 34.8 vs 35.6 % SDM).

**Long-form pipeline with the fine-tuned model** (system B, same 16 meetings as Phase 2). The VAD scores and
diarization come from the Phase 2 run (`reports/runs/longform/cache/`), so only the Whisper model differs from row B.
Rates in %.

| System | Model | WER | Sub | Del | Ins | WER verbatim | Repeated 5-grams | Word seg. P | Word seg. R | DER | cpWER |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B | whisper-small, zero-shot | 28.1 | 6.0 | 20.3 | 1.8 | 31.0 | 1469 | 74.5 | 60.8 | 17.7 | 33.1 |
| B | **whisper-small, fine-tuned** | **25.7** | 5.9 | 17.7 | 2.1 | 26.8 | 1518 | 74.4 | 62.9 | 17.7 | 30.8 |
| C | official `whisperx`, whisper-small zero-shot | 27.5 | 5.3 | 20.8 | 1.4 | 30.4 | 725 | 75.8 | 61.2 | 17.7 | 32.2 |

Per meeting (WER and deletion rate in %; repeated 5-grams zero-shot / fine-tuned / reference):

| Meeting | WER zero-shot | WER fine-tuned | Del zero-shot | Del fine-tuned | Repeated 5-grams |
|---|---:|---:|---:|---:|---|
| EN2002a | 39.9 | 41.3 | 29.1 | 28.0 | 166 / 384 / 93 |
| EN2002b | 38.7 | 36.0 | 29.2 | 22.7 | 31 / 226 / 58 |
| EN2002c | 35.4 | 31.6 | 24.2 | 19.5 | 206 / 226 / 134 |
| EN2002d | 42.7 | 36.0 | 31.0 | 26.5 | 264 / 25 / 55 |
| ES2004a | 21.7 | 20.6 | 17.7 | 16.7 | 10 / 7 / 19 |
| ES2004b | 20.1 | 18.9 | 15.0 | 13.5 | 46 / 36 / 45 |
| ES2004c | 21.8 | 19.7 | 16.3 | 13.6 | 34 / 41 / 48 |
| ES2004d | 29.9 | 28.4 | 21.0 | 22.5 | 186 / 40 / 39 |
| IS1009a | 25.8 | 22.1 | 20.5 | 15.4 | 2 / 1 / 4 |
| IS1009b | 19.0 | 17.4 | 15.3 | 13.5 | 74 / 65 / 72 |
| IS1009c | 17.1 | 14.2 | 13.2 | 9.7 | 45 / 47 / 45 |
| IS1009d | 20.4 | 17.3 | 14.1 | 12.6 | 129 / 40 / 44 |
| TS3003a | 18.6 | 16.9 | 12.1 | 11.2 | 23 / 20 / 19 |
| TS3003b | 18.6 | 16.5 | 12.9 | 11.4 | 74 / 69 / 77 |
| TS3003c | 18.6 | 14.5 | 13.9 | 8.6 | 40 / 42 / 45 |
| TS3003d | 27.1 | 27.5 | 17.5 | 17.8 | 139 / 249 / 31 |

- Fine-tuning lowers the pipeline's WER from 28.1 to 25.7 % and cpWER from 33.1 to 30.8 %. The pipeline is now
  better than the official `whisperx` with the zero-shot model (27.5 %).
- The gain is much smaller than on the test segments (19.7 → 10.1 %). Deletions still make up most of the
  errors (17.7 of 25.7 points). Two possible causes, neither measured: VAD may drop some speech before Whisper
  sees it, and the mixed recording has overlapping speech while Whisper writes one speaker at a time.
- The repetition loops are not fixed: 1,518 repeated 5-grams against 1,469 before (the reference has 828). They
  move between meetings, though. EN2002d falls from 264 to 25 while EN2002b rises from 31 to 226. The two meetings that get worse,
  EN2002a and TS3003d, both gain repeats (166 → 384 and 139 → 249).

Sources: `20261220T204226Z_train_timing_whisper-small_bs16_gc1.json`, `20261220T204421Z_train_timing_whisper-small_bs16_gc0.json`,
`20261220T234733Z_train_whisper-small-ami-en.json`, `20261220T235549Z_shortform_whisper-small-ami-en_ihm_test_greedy_finetuned.json`,
`20261221T000259Z_shortform_whisper-small-ami-en_sdm_test_greedy_finetuned.json`, `20261221T000844Z_longform_B_whisper-small-ami-en_tau30_bs16.json`,
`20261221T005258Z_error_analysis_whisper-small-ami-en_vs_whisper-small.json`, `20261221T000945Z_push_whisper-small-ami-en.json`;
baselines as in the tables above.

### Arabic (Phase 5)

Short-form results only so far. The long-form pipeline on the full SADA test recordings and the loop-guard
ablation (`--no-loop-guard`) are not run yet.

**Data** (source: `20261221T032809Z_prepare_ar.json`). SADA 2022, official Kaggle release v23:

| Split | Segments | Hours | Recordings | Shows |
|---|---:|---:|---:|---:|
| train | 241,834 | 417.63 | 4,358 | 64 |
| valid | 5,139 | 9.17 | 89 | 25 |
| test | 6,193 | 10.75 | 116 | 33 |

No recording is in two splits, but 31 of the 33 test shows also appear in train. The training sample is therefore
drawn only from the 33 train shows that are not in test (decision 46): 10,555 segments of 1–30 s, 14.19 h, from 552
recordings, aiming for 40 % female speech. Hours per dialect and gender (Najdi, Hijazi, Khaliji and MSA have a target;
the smaller dialects are taken whole; segments labelled "more than 1 speaker" or "unknown" are not sampled):

| Dialect | Najdi | Hijazi | Khaliji | MSA | Egyptian | Levantine | Shamali | Yemeni | Janubi | Maghrebi |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Female | 1.80 | 1.20 | 1.20 | 0.29 | 0.33 | 0.19 | 0.02 | 0.01 | 0.01 | 0.01 |
| Male | 2.70 | 1.80 | 1.80 | 1.71 | 0.47 | 0.47 | 0.07 | 0.07 | 0.03 | 0.01 |

MSA has only 0.29 h of female speech in these shows, so all of it is used. MGB-3 train (Egyptian TV, 2,075
segments, 4.24 h) is added, which gives 12,630 training segments, all kept by the length and token filter.
Validation during training uses a fixed 1,000-segment subset of SADA valid (1.59 h).

The test sets are:
- **SADA test, short-form:** 6,038 segments, 9.47 h. We dropped 149 segments longer than 30 s and 6 with an empty
  reference. The 76 segments flagged unclear are kept and reported separately below.
- **MGB-3 test:** 2,467 segments, 5.18 h, each with four annotators' references. WER is the mean over the four
  annotators, with the range from min to max.

**Training.** `openai/whisper-small` was trained for 4,000 steps at batch size 16 (64,000 examples, 5.06 passes over
the 12,630 segments). Learning rate 1e-5, with 500 warm-up steps and then linear decay, fp16 and SpecAugment. It ran
on Google Colab (one NVIDIA L4) with `notebooks/colab_train_ar.ipynb`.

A 100-step timing run chose gradient checkpointing off: 0.877 s/step at 17.6 GiB peak memory, against 1.130 s/step at
6.1 GiB with it on. Training took 6,059 s, median 0.868 s/step. The training loss averaged over the whole run was 0.498.

**Validation curve** (the 1,000 SADA valid segments, greedy without the loop guard, `normalized`; step 0 is the
model before fine-tuning). WER in %:

| Step | 0 | 500 | 1000 | 1500 | 2000 | 2500 | 3000 | 3500 | 4000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| WER | 102.9 | 57.9 | 53.9 | 56.1 | 48.6 | 47.8 | 44.1 | 45.7 | **43.9** |
| Loss | 1.496 | 0.850 | 0.767 | 0.731 | 0.729 | 0.731 | 0.725 | 0.736 | 0.734 |

- **The last checkpoint (step 4000) is the released model.** It has the lowest WER.
- **The zero-shot WER is above 100 %** because of insertions: the insertion rate is 34.9 % at step 0.
- **The rise at step 1500 also comes with more insertions:** 13.2 % against 3.9 % at step 4000 (from the training
  log, `reports/runs/logs/20261221T054926Z_train_whisper-small-sada-ar.log`).
- **The validation loss stays flat after step 1500,** between 0.725 and 0.736, while the logged training loss keeps
  falling, from 0.595 at step 1225 to 0.245 at step 3625. The WER still improves over that span.

Model: [`WalledExodia1/whisper-small-sada-ar`](https://huggingface.co/WalledExodia1/whisper-small-sada-ar)
(private, CC BY-NC-SA 4.0 like SADA), with a CTranslate2 copy under `ctranslate2/`.

**Test segments** (greedy, loop guard on with compression-ratio threshold 3.0, both models on the L4). Rates in %,
`normalized` unless the column says otherwise. "Re-decoded" counts the segments whose greedy output went over the
threshold and was replaced by a sampled decode. On MGB-3, WER is the mean over the four annotators, with the range in
brackets, and the per-annotator S/D/I rates are in the run records.

| Model | Test set | WER | Sub | Del | Ins | CER | WER `raw` | WER `no_diacritics` | Re-decoded | RTF |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| whisper-small, zero-shot | SADA | 68.0 | 42.3 | 22.5 | 3.1 | 38.5 | 72.8 | 70.2 | 473 | 0.048 |
| **whisper-small, fine-tuned** | SADA | **48.4** | 36.7 | 6.3 | 5.4 | 21.5 | 54.2 | 51.3 | 38 | 0.016 |
| whisper-small, zero-shot | MGB-3 | 62.3 (62.1–62.7) | | | | 33.4 | 65.6 | 64.1 | 61 | 0.022 |
| **whisper-small, fine-tuned** | MGB-3 | **39.3** (37.9–40.8) | | | | 16.1 | 41.0 | 40.3 | 4 | 0.012 |

**Error analysis** (zero-shot vs fine-tuned, same segments, `normalized`; `scripts/analyze_finetune.py`). MGB-3 is
compared against its first annotator here.

| | SADA zero-shot | SADA fine-tuned | MGB-3 zero-shot | MGB-3 fine-tuned |
|---|---:|---:|---:|---:|
| Substitutions | 32,170 | 27,902 | 17,618 | 14,586 |
| Deletions | 17,132 | 4,827 | 10,564 | 2,343 |
| Insertions | 2,379 | 4,105 | 551 | 1,609 |
| WER < 2 s segments (SADA 2,107) | 90.9 | 63.2 | | |
| WER 2–5 s segments (SADA 1,868; MGB-3 161) | 73.1 | 52.0 | 63.2 | 41.2 |
| WER 5–15 s segments (SADA 1,494; MGB-3 2,305) | 67.6 | 47.4 | 62.5 | 40.3 |
| WER > 15 s segments (SADA 569) | 60.3 | 44.2 | | |
| Looping segments (≥ 5 repeated 5-grams) | 13 | 16 | 0 | 2 |
| Segments better / worse than zero-shot | | 4,080 / 663 | | 2,109 / 181 |

**WER by speaker and recording group** (SADA test, `normalized`, in %; * marks groups under 50 segments). The
dialect, gender, age and environment labels come from SADA's metadata.

| Group | Value | Segments | WER zero-shot | WER fine-tuned | Del zero-shot | Del fine-tuned |
|---|---|---:|---:|---:|---:|---:|
| Dialect | Najdi | 1,684 | 65.4 | 43.8 | 21.9 | 5.3 |
| Dialect | Hijazi | 805 | 63.8 | 44.2 | 19.2 | 5.3 |
| Dialect | Khaliji | 1,148 | 72.5 | 50.8 | 19.8 | 6.0 |
| Dialect | MSA | 139 | 38.5 | 29.7 | 9.0 | 2.8 |
| Dialect | Egyptian | 96 | 68.6 | 48.4 | 15.6 | 5.2 |
| Dialect | Shamali* | 18 | 69.3 | 37.6 | 12.4 | 4.5 |
| Dialect | Yemeni* | 7 | 91.3 | 76.1 | 41.3 | 6.5 |
| Dialect | more than 1 speaker | 1,214 | 70.0 | 50.5 | 26.6 | 7.6 |
| Dialect | unknown | 761 | 75.0 | 59.2 | 19.3 | 6.3 |
| Dialect | not applicable | 166 | 76.7 | 61.5 | 21.4 | 6.4 |
| Gender | Female | 714 | 68.8 | 44.7 | 20.0 | 5.1 |
| Gender | Male | 3,349 | 64.6 | 45.2 | 19.6 | 5.3 |
| Dialect × gender | Najdi / Female | 255 | 75.3 | 45.9 | 25.4 | 5.3 |
| Dialect × gender | Najdi / Male | 1,429 | 64.2 | 43.5 | 21.4 | 5.2 |
| Dialect × gender | Hijazi / Female | 127 | 69.6 | 49.0 | 20.3 | 4.5 |
| Dialect × gender | Hijazi / Male | 678 | 62.8 | 43.4 | 19.0 | 5.5 |
| Dialect × gender | Khaliji / Female | 308 | 65.6 | 43.0 | 17.3 | 5.3 |
| Dialect × gender | Khaliji / Male | 840 | 75.3 | 53.9 | 20.9 | 6.3 |
| Age | Adult | 3,885 | 64.9 | 44.8 | 19.8 | 5.3 |
| Age | Elderly | 120 | 67.9 | 46.9 | 15.2 | 3.6 |
| Age | Young Adult* | 47 | 84.5 | 65.0 | 21.0 | 7.5 |
| Age | Child* | 11 | 121.8 | 92.3 | 15.4 | 3.8 |
| Environment | Clean | 2,207 | 62.3 | 43.2 | 19.1 | 5.5 |
| Environment | Music | 1,715 | 69.8 | 51.2 | 22.2 | 7.0 |
| Environment | Noisy | 2,114 | 72.1 | 51.5 | 26.2 | 6.7 |
| Reference | clean | 5,962 | 67.7 | 48.0 | 22.5 | 6.4 |
| Reference | unclear or bleeped | 76 | 79.4 | 67.7 | 22.3 | 4.8 |

- **Most of the gain comes from deletions.** On SADA, deletions fall from 17,132 to 4,827. Zero-shot Whisper leaves
  out the interjections and fixed phrases of spoken Gulf Arabic: its most deleted words are يا (475), الله (358),
  ما (356) and شاء (139, as in ما شاء الله). After fine-tuning these fall to 127, 87 and 74, and شاء is no longer
  in the top 20. The deletion rate falls in every group in the table, to between 2.8 and 7.6 %.
- **Insertions rise** (SADA 2,379 → 4,105; MGB-3 551 → 1,609). The fine-tuned model's most inserted words are the
  same short interjections, for example يا (215), ما (152) and لا (105). One guess, not tested: the references
  sometimes leave out repeated interjections.
- **Zero-shot Whisper turns dialect into MSA:** الحين → الان (22), اللي → الذي (18). After fine-tuning, many of the
  most frequent substitutions are two spellings of the same word, in both directions: شيء → شي (71) and
  شي → شيء (64), هذه → هذي (58) and هذي → هذه (53). These are spelling differences, not misheard words; the
  `normalized` scoring does not merge them.
- **On MGB-3, the top substitution is a hesitation sound:** ا → اا (240) and ا → ااا (77). The MGB-3 training
  references mostly write it اا or ااا, which the model learned, while annotator 1 mostly writes ا. The four
  annotators disagree on this spelling too, which is one reason their WERs range from 37.9 to 40.8 %.
- **The gap between female and male speakers closes.** Zero-shot, female speakers had a WER 4.2 points higher
  (68.8 vs 64.6 %); fine-tuned, the two are within half a point (44.7 vs 45.2 %). Of the groups with at least 50 segments,
  Najdi female speakers gain the most (75.3 → 45.9 %). The training sample aimed for 40 % female speech, but we have not tested
  whether that is the reason.
- **Khaliji is still the hardest named dialect with at least 50 segments** (50.8 %), mostly because of Khaliji male speakers
  (53.9 %, against 43.0 % for Khaliji female). MSA is the easiest (29.7 %).
- **Music and noise cost about 8 points** (51.2 and 51.5 % against 43.2 % clean). Segments under 2 s are still the
  hardest (63.2 %). Segments whose reference is marked unclear or bleeped are at 67.7 %, but they are only 1,555 of
  the 76,045 reference words.
- **The loop guard re-decodes far fewer segments after fine-tuning:** 473 → 38 on SADA and 61 → 4 on MGB-3. The
  zero-shot run's higher RTF includes those re-decodes. The number of segments that still loop changes little
  (13 → 16 on SADA). How much the guard changes WER will be measured in the ablation run.

Sources: `20261221T032809Z_prepare_ar.json`, `20261221T040621Z_train_timing_whisper-small_bs16_gc1_ar.json`,
`20261221T040810Z_train_timing_whisper-small_bs16_gc0_ar.json`, `20261221T054926Z_train_whisper-small-sada-ar.json`,
`20261221T035703Z_shortform_whisper-small_sada_test_greedy.json`, `20261221T040404Z_shortform_whisper-small_mgb3_test_greedy.json`,
`20261221T055921Z_shortform_whisper-small-sada-ar_sada_test_greedy_finetuned.json`,
`20261221T060312Z_shortform_whisper-small-sada-ar_mgb3_test_greedy_finetuned.json`,
`20261221T060321Z_error_analysis_whisper-small-sada-ar_vs_whisper-small.json`, `20261221T060439Z_push_whisper-small-sada-ar.json`.

## Repository layout

| Path | Contents |
|---|---|
| `configs/` | all hyperparameters and paths (`en_ami.yaml`, `ar_sada.yaml`) |
| `src/asrx/` | the package: data, text normalization, features, VAD, Cut & Merge, decoding, alignment, diarization, evaluation |
| `scripts/` | command-line entry points (see `scripts/README.md`) |
| `notebooks/` | Kaggle/Colab notebooks for training and evaluation |
| `app/` | Gradio demo |
| `tests/` | pytest suite (CPU, gated models mocked) |
| `reports/runs/` | one JSON per run: config, git commit, model, data split, metrics, runtime |
