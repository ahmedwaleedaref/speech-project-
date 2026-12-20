# whisperx-asr

Our own implementation of the **WhisperX** long-form speech recognition pipeline
(Bain et al., *WhisperX: Time-Accurate Speech Transcription of Long-Form Audio*, INTERSPEECH 2023),
with Whisper-small fine-tuned for **English** (AMI Meeting Corpus) and **Arabic** (Mozilla Common Voice).

```
audio (16 kHz) → VAD frame scores (pyannote) → Cut & Merge (≤30 s chunks)
  → batched Whisper decoding (no previous-text conditioning, no timestamp tokens)
  → CTC forced alignment (wav2vec2) → word timestamps
  → speaker diarization (pyannote) → word→speaker assignment
  → JSON / SRT / "SPEAKER_00 [12.40–15.10]: text"
```

The official `whisperx` package is used **only** as a reference baseline in evaluation; it is not a dependency of the pipeline.

> Status: Phase 1 done (English data, normalization, zero-shot baselines). Phase 2 (the WhisperX pipeline) done: long-form results on the 16 AMI test meetings below. See `DESIGN.md` for architecture and decisions.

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
python scripts/train.py --output-dir /content/drive/MyDrive/whisperx-asr/train_en train.max_steps=6781
```
Pipeline and metric details: DESIGN.md §3–4.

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

## Repository layout

| Path | Contents |
|---|---|
| `configs/` | all hyperparameters and paths (`en_ami.yaml`, `ar_cv.yaml`) |
| `src/asrx/` | the package: data, text normalization, features, VAD, Cut & Merge, decoding, alignment, diarization, evaluation |
| `scripts/` | command-line entry points (see `scripts/README.md`) |
| `notebooks/` | Kaggle/Colab notebooks for training and evaluation |
| `app/` | Gradio demo |
| `tests/` | pytest suite (CPU, gated models mocked) |
| `reports/runs/` | one JSON per run: config, git commit, model, data split, metrics, runtime |
