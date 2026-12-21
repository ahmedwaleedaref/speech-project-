# DESIGN

This document explains how the system is built and why. Sections are filled in as each phase is implemented.

## 1. Architecture

```mermaid
flowchart LR
    A[audio file] --> B[load + resample<br/>16 kHz mono]
    B --> C[VAD frame scores<br/>pyannote segmentation-3.0]
    C --> D[Cut & Merge<br/>≤ 30 s chunks]
    D --> E[batched Whisper decoding<br/>no prev-text, no timestamps]
    E --> F[CTC forced alignment<br/>wav2vec2]
    F --> G[word timestamps]
    B --> H[speaker diarization<br/>pyannote 3.1]
    G --> I[word → speaker assignment]
    H --> I
    I --> J[JSON / SRT / speaker lines]
```

## 2. Data and text format (Phase 1)

### 2.1 What the AMI text looks like

The HF dataset `edinburghcstr/ami` (configs `ihm`, `sdm`) has the fields `meeting_id, audio_id, text, audio,
begin_time, end_time, microphone_id, speaker_id`; audio is 16 kHz mono float WAV. Its text follows the
Kaldi AMI recipe. Comparing it token by token with the manual word annotations (`words/*.words.xml`, v1.6.2) gives:

| Phenomenon | Words XML | HF segment text |
|---|---|---|
| Case | mixed (`Yeah`, `yeah`) | UPPERCASE |
| Punctuation | separate `<w punc="true">` tokens | removed; apostrophes kept (`DON'T`) |
| Spelled letters / acronyms | `S_P_N_L_P_`, `I_D_s` | `S. P. N. L. P.`, `I. D. S` |
| Hyphenated compounds | `right-click` | split: `RIGHT CLICK` |
| Fillers / backchannels | `uh`, `um`, `Mm-hmm`, `Hmm`, `Yeah` | kept: `UH`, `UM`, `MM-HMM`, `HMM`, `YEAH` (only `MM-HMM`, `UH-HUH`, rare `HMM-HMM` keep a hyphen) |
| Truncated words | `<w trunc="true">th</w>` | kept as fragments: `TH`, `DI`, `F` |
| Non-speech | `<vocalsound>`, `<disfmarker>`, `<gap>` | dropped |
| Character set (train) | | `A–Z ' - .` plus 2 stray tokens with `@`/`*` |

Fillers are frequent (counts from `reports/runs/20261218T223845Z_prepare_en_longform.json`): in IHM train, `YEAH` 23k, `UH` 21k, `UM` 10k, `OKAY` 8k, `MM-HMM` 3.7k out of 803k tokens.
Segments are short (same record: median 1.5 s on test, 7,349 of 12,643 test segments under 2 s), which matters because Whisper
tends to hallucinate ("Thank you.", "you") on very short or near-silent inputs.

IHM headset audio also contains crosstalk from neighbouring speakers. Whisper transcribes it, and since the
reference only covers the headset wearer, those words count as insertions.

### 2.2 Fine-tuning target format

`features.ami_to_training_text`: lowercase, except spelled letters (`S. P.`) and the pronoun *I* (with
*I'm, I'll, I've, I'd*); capitalize the first letter; keep fillers and fragments verbatim; invent no punctuation.

*Why:* training on the raw uppercase text would teach the model to output uppercase, unpunctuated text, which
makes the demo hard to read, while scoring is unaffected either way because both sides are normalized.
Spelled letters stay as `S. P.` (not `SP`) because that is how the references score: a model trained to
write `SP` would lose words against `s p` after normalization. Fillers stay because the downstream
meeting-analysis project needs backchannels, and because Whisper's tendency to drop them is one of the
things fine-tuning should fix.

### 2.3 Scoring normalizations

The same normalizer is always applied to reference and hypothesis.

* **standard**: Whisper's `EnglishTextNormalizer`, unchanged. Removes `hmm/mm/mhm/mmm/uh/um`, expands
  contractions, converts number words to digits, maps British to American spelling, strips punctuation.
  Comparable to published Whisper AMI numbers.
* **verbatim**: the same pipeline with filler removal switched off, after mapping filler spelling variants
  to canonical tokens (`Mm-hmm`, `mhm`, `MMHMM` → `mmhmm`; `uh-huh` → `uhhuh`; `OK`, `O.K.` → `okay`;
  `Hmm`/`hm` → `hmm`; `umm` → `um`). The task description defined verbatim as "lowercase, strip punctuation,
  keep fillers"; building it on the Whisper pipeline also equalizes numbers (`THREE` vs `3`), contractions and
  spelling, so the verbatim-vs-standard gap measures fillers only (decision 8).

**Empty references.** Under `standard`, a segment such as `HMM` normalizes to an empty reference. These
segments stay in the main WER: anything the model outputs there is an insertion. `wer_nonempty` drops them,
matching how the Hugging Face Open ASR leaderboard filters references. Both are reported (decision 9).

**Backchannel recall.** Under `verbatim`, each reference token in the backchannel list (`uh, um, yeah, mm-hmm,
right, okay`, mapped into the same token space) counts as recalled if the jiwer alignment pairs it with an
identical hypothesis token. Recall is reported overall and per token.

**CER** is computed on normalized text, with spaces counted as characters (jiwer's default). Rates are
corpus-level: errors summed over all segments, divided by total reference words or characters.

**RTF** = (feature extraction + generation wall time) / audio duration, measured after one untimed warm-up
batch, with CUDA synchronized around each batch. Audio decoding and dataset I/O are excluded.

**Known quirks, left as they are for comparability:** spelled acronyms score as separate letters (`s p n l p`),
so a model writing `SPNLP` loses words; and the standard normalizer turns `O.K.` into `0 k`.

### 2.4 Long-form references (full test meetings)

The 16 test meetings in the HF test split (EN2002a–d, ES2004a–d, IS1009a–d, TS3003a–d) match the list in
the task description. `data/ami.py` rebuilds each meeting's reference from the words XML, using the
conversion above. This reproduces the HF segment text: comparing per-speaker word sequences, 10 of 16 meetings are
identical and the others differ by at most 4 words (0.085%) (`reports/runs/20261218T223845Z_prepare_en_longform.json`).
Speaker letters map to participant ids (`MEE073`, …) through `corpusResources/meetings.xml`, the same ids as
the HF `speaker_id`. From the words it builds:

* **reference transcript**, in *speaker-turn order*: each speaker's contiguous words form a turn, and turns
  are sorted by start time. Ordering by individual word start would interleave overlapping speakers word
  by word ("FUNKY SH WONDER STUFF HOW MUCH LIKE…"), which no single-stream recognizer can produce (decision 11);
* **per-speaker references** for cpWER;
* **RTTM** for DER: per speaker, the union of word intervals with no gap merging, i.e. speech time is where
  words were actually spoken (decision 12);
* **word timings** `[word, start, end, speaker]` for word-segmentation precision/recall.

Audio is the Mix-Headset WAV from the official AMI mirror (16 kHz, mono, 16-bit).

## 3. VAD and Cut & Merge (Phase 2)

Paper source: arXiv 2303.00747v2, §2.1–2.2 and Listing 1.

**VAD scores** (`asrx/vad.py`). pyannote/segmentation-3.0 is a powerset model: per ~17 ms frame it gives
log-probabilities over {no speaker, 1, 2, 3, 1+2, 1+3, 2+3}. Speech probability = 1 − P(no speaker). The model
sees 10 s windows; we slide them with a 1 s hop and average overlapping frames with Hamming weights.

**Cut & Merge** (`asrx/cut_merge.py`), with the paper's settings (onset 0.767, offset 0.377, min. on 0.136 s,
min. off 0.067 s, `max_dur` 30 s, τ 30 s):

1. Hysteresis: a segment starts above `onset` and ends at the first frame below `offset`.
2. Min-cut: once a segment reaches `max_dur`, cut at the lowest-scoring frame in
   `[start + max_dur/2, start + max_dur]`, and continue with a new segment from the cut.
3. Fill gaps shorter than min. off (only if the result stays ≤ `max_dur`), drop segments shorter than min. on.
4. Merge consecutive segments into chunks while the chunk span (gaps included) is ≤ τ.

**Listing 1 vs. the text.** The paper's text says the cut is restricted to between half and the full maximum
duration of the segment. Its Listing 1 differs in two places, and we follow the text:

| Listing 1 | Problem | Ours |
|---|---|---|
| `pdx = i + max_len // 2`, `qdx = i + max_len` | `i` is the current frame, which is already `max_len` past `start`, so the search window lies 15–30 s *after* the point where the segment reached 30 s; cutting there yields segments of 45–60 s | `start + max_len // 2` … `start + max_len` |
| `sc = scores[t]` | the loop variable is `i`; `t` is undefined | `probs[i]` |
| `is_active = scores[0] > offset_th` | a segment can start below `onset` at frame 0 only | `probs[0] > onset`, consistent with every other frame |

## 4. Decoding, alignment, diarization (Phase 2)

* **Decoding** reuses the Phase 1 decoder: chunks in order, batches of 16, greedy, no previous-text
  conditioning, no timestamp tokens (paper §2.3).
* **Alignment** (`asrx/align.py`, paper §2.4): wav2vec2 `WAV2VEC2_ASR_BASE_960H` (characters A–Z and `'`) gives
  per-frame log-probabilities; each chunk's words, reduced to known characters, are aligned with
  `torchaudio.functional.forced_align`; a word spans its first to last character.
* **Diarization** (`asrx/diarize.py`): pyannote/speaker-diarization-3.1 on the whole recording, then each word
  goes to the speaker whose turns overlap it most (the paper does not specify this step).
* **Output** (`asrx/output.py`): JSON (words with times, scores, speakers; turns; chunks; timings), SRT, and
  `SPEAKER_00 [12.40–15.10]: text` lines.

**Long-form evaluation** (`scripts/eval_longform.py`), 16 AMI test meetings, Mix-Headset, whisper-small:

| System | What |
|---|---|
| A | Hugging Face sequential long-form decoding with OpenAI's `transcribe()` defaults |
| B | our pipeline |
| C | official `whisperx` 3.8.6, own virtual environment, same weights (CTranslate2 export) |

| Metric | Definition |
|---|---|
| WER, IER | hypothesis vs. turn-ordered reference (§2.4), `standard` normalization; IER = insertions / ref. words |
| 5-dup | repeated word 5-grams in the normalized hypothesis (the reference's own count is reported too) |
| Word segmentation P/R | exact normalized word match with both boundaries within 200 ms |
| DER | pyannote.metrics, whole recording, no collar, overlap scored |
| cpWER | meeteval, `standard` normalization |
| RTF | processing time / audio time, model loading excluded |

Runs: A, B (τ 30, batch 16), C, and the ablations B τ 15 and B batch 1 (4 meetings; speed only).

## 5. Training (Phase 3)

| Item | Choice | Where |
|---|---|---|
| Base model | `openai/whisper-small`, all weights trained | `model.base` |
| Data | AMI IHM train segments (108,502; 4 longer than 30 s dropped), audio decoded and turned into log-Mel features on the fly in the data-loader workers | `train.SegmentTransform` |
| Targets | `<\|startoftranscript\|><\|en\|><\|transcribe\|><\|notimestamps\|>` + lightly cased text (§2.2) + `<\|endoftext\|>`; the collator drops the start token (the model prepends it) and pads with -100 | `train.SpeechSeq2SeqCollator` |
| Optimisation | AdamW, lr 1e-5, linear decay after 500 warm-up steps, effective batch 16, fp16, SpecAugment (time-mask probability 0.05) | `train` section |
| Steps | chosen from a 100-step timing run: 1 epoch (6,781 steps) if its estimated time fits the budget, else 4,000 | `notebooks/colab_train_en.ipynb` |
| Model selection | greedy WER (`standard` normalization) on a fixed random 2,000-segment validation subset, every 500 steps and at step 0 (zero-shot); the 2 best checkpoints are kept and the best is loaded at the end | `data.in_training_eval_subset`, `train.make_compute_metrics` |
| Test evaluation | after training only, with the Phase 1 and Phase 2 scripts: IHM and SDM test segments (greedy), and the 16 full meetings through system B | `eval_shortform.py`, `eval_longform.py` |
| Outputs | best model in `<output-dir>/whisper-small-ami-en`, its CTranslate2 export, pushed to `model.hub_repo` with a model card generated from the run records | `train.py`, `export_ct2.py`, `push_model.py` |

Each training run writes a record with the evaluation curve, the sampled training loss, the zero-shot and best
validation-subset WER, the step count, the epochs, seconds per step and peak GPU memory; timing runs write
`train_timing_*` records with the last two.

## 6. Arabic (Phase 5)

**Data.** Training uses a ~14 h sample of SADA 2022 (Saudi broadcast speech, official Kaggle release
`sdaiancai/sada2022` v23, CC BY-NC-SA 4.0) plus MGB-3 train (Egyptian, `ArabicSpeech/MGB-3`). SADA's official
train and test splits share shows, so the sample is drawn only from train shows that do not appear in test
(decision 46). Evaluation: SADA test (short-form, with dialect, gender, age and environment per segment), MGB-3
test (four references per segment), and the SADA test recordings as full ~10 min multi-speaker files for the
long-form pipeline. `scripts/prepare_ar.py` downloads only the recordings it needs, cuts segments into the same
row schema as AMI and writes the `prepare_ar` run record (split statistics, show overlap, sample hours per dialect
and gender, file hashes).

**Text.** SADA's annotation marks are removed from the training target and references (decision 48). Scoring uses
three normalizations (`asrx.text.normalize_ar`): `raw`, `no_diacritics` (diacritics, tatweel and punctuation
removed) and `normalized`, the main one (also unifies alef forms and digits).

**Decoding.** Arabic decoding re-decodes repetitive outputs at higher temperatures (the loop guard, decision 47).
Word timings use a Hugging Face wav2vec2 CTC model for Arabic (decision 51).

## Decisions to review

Choices that the task description or the paper did not dictate. Each lists the alternative and the cost of changing it later.

### Phase 0

1. **Local Python 3.11** (`uv venv --python 3.11`). The system Python is 3.14, which pyannote and parts of the
   PyTorch stack do not yet support reliably. 3.11 is supported across the stack and is close to the
   Kaggle and Colab runtimes. *Cheap to change.*
2. **`requirements.txt` is a frozen resolve, not hand-written pins.** `requirements.in` lists the direct
   dependencies; `make lock` installs them and freezes the exact set that actually installed. `pyproject.toml`
   keeps unpinned direct dependencies so `pip install -e .` doesn't fight a platform's preinstalled torch.
3. **Audio I/O is one function, `load_audio`, built on `librosa.load` (soxr resampler), not `torchaudio.load`.**
   Recent torchaudio releases moved decoding to `torchcodec` and deprecated their I/O functions. `librosa.load`
   reads WAV/FLAC/OGG through `soundfile`, down-mixes to mono and resamples to 16 kHz in one call. It accepts a
   path or a file object, so AMI segments (WAV bytes inside the dataset rows) go through the same function via
   `io.BytesIO`. There is no helper for raw sample arrays (e.g. microphone input); add one when it is needed.
4. **Three modules beyond the given layout:** `asrx/config.py` (YAML loader with `key=value` overrides),
   `asrx/runs.py` (run-record writer: every reported number traces to a JSON in `reports/runs/`, with the
   git commit, suffixed `-dirty` if there are uncommitted changes), and `asrx/audio.py` (loading/resampling,
   shared by training, the pipeline and the demo).
5. **Smoke-test clip:** utterance 0 of `hf-internal-testing/librispeech_asr_dummy` (the small LibriSpeech
   excerpt used in the transformers test suite), because it is public, tiny, and has a reference transcript.
6. **Verified versions of the stack (local resolve, 2026-12-18):** torch 2.16.0, torchaudio 2.11.1,
   transformers 5.27.1, datasets 5.2.0, pyannote.audio 4.2.0. torchaudio is no longer versioned in lockstep
   with torch; `torchaudio.functional.forced_align` and the `WAV2VEC2_ASR_BASE_960H` bundle were checked
   to exist and `forced_align` was run on CPU and CUDA. pyannote.audio 4.x takes `token=` (not
   `use_auth_token=`). transformers 5 warns when generation arguments are mixed with a model's
   `generation_config`; Phase 2 will build an explicit `GenerationConfig`.
7. **Kaggle/Colab installs keep the platform's torch.** The notebooks install `requirements.txt` minus the
   torch/torchaudio/torchvision/torchcodec/triton/NVIDIA/`cuda-*` lines and build tools, with the platform's
   installed `torch`, `torchaudio` and `torchvision` versions passed to pip as constraints, and record the
   versions actually used in each run record. *Lesson from the first Kaggle run:* without the constraint,
   the frozen `setuptools==84.2.1` (torch 2.11 requires `setuptools<82`) made pip silently upgrade Kaggle's
   torch 2.11 to 2.16. Build tools are no longer frozen into `requirements.txt` (`make lock` filters them).

### Phase 1

8. **`verbatim` = Whisper normalizer with filler removal off + canonical filler spellings** (§2.3), rather
   than a bare "lowercase and strip punctuation". *Cheap to change: one class in `text/normalize_en.py`.*
9. **Empty normalized references count in the main WER**; `wer_nonempty` is reported alongside.
10. **Training text = lightly cased AMI text, fillers kept** (§2.2). *Must be settled before Phase 3; expensive
    to change after training.* Used for the Phase 3 run (2026-12-20).
11. **Long-form reference in speaker-turn order** (§2.4). Affects long-form WER only; cpWER and per-speaker
    metrics do not depend on the order.
12. **RTTM = union of word intervals per speaker, no merging.** Vocal sounds and gaps are not speech. The DER
    collar (0 vs. 0.25 s) will be chosen in Phase 2 and reported with the numbers.
13. **Truncated word fragments are kept in references**, as in the HF text. They penalize any model that
    skips fragments, equally for every system compared.
14. **Kaggle parallelism:** IHM on GPU 0 and SDM on GPU 1 as two independent processes, rather than
    splitting one run across both GPUs. Simpler, and each run record stays tied to one device.
15. **Spelled acronyms are not merged** (`s p` vs `sp`) in either normalization, so `standard` stays
    identical to Whisper's published normalizer.
16. **Short-form predictions are saved** (gzipped JSONL under `reports/runs/predictions/`) so the Phase 3 error
    analysis can compare zero-shot and fine-tuned outputs without re-decoding.
17. **Confidence = teacher-forced mean token log-prob.** After generation, one decoder pass over the emitted
    tokens (reusing the batch's encoder output) gives each token's log-probability under the model. Same
    definition for greedy and beam. Generation runs without `output_scores`, which for beam = 5 × batch 16
    would store 80 × 51,865 logits per step: on a 4 GB GPU this made whisper-small greedy 1.8× faster and
    cut its peak memory from 2.3 to 1.4 GiB. The log-probs come from the raw model distribution, before
    Whisper's token-suppression rules.
18. **Long evaluations are resumable.** `eval_shortform.py` appends each finished batch to
    `reports/runs/partial/<run>.jsonl` (fsync'ed), skips combinations that already have a run record, and stops
    cleanly at `--time-budget-h` (exit code 3). Decode time accumulates across sessions, so RTF stays correct.
    An interrupted and resumed run gave hypotheses identical to an uninterrupted one (160/160 segments, beam 5).
19. **CUDA out-of-memory halves the batch size and keeps it.** Beam search caches cross-attention keys and values
    over all 1,500 encoder frames for every beam: about 20 GB for large-v3 at beam 5 × batch 16, more than a
    T4 has. Segments are decoded longest first, so most reductions happen at the start, but a long repetition loop can
    also trigger one later: in Phase 1, large-v3 beam went 16 → 8 at the start and 8 → 4 later in the run. The final batch size is
    stored in the run record (`batch_size_final`), since RTF depends on it.
20. **Greedy decoding is the default; beam search needs a loop guard.** In the Phase 1 baselines, beam 5 was worse
    than greedy for both models and both mics, mostly because some segments (most under 2 s) decode into a
    repetition loop that runs to the 225-token limit; beam search ranks by average log-probability per token,
    which a loop maximizes. Without the looping segments, beam 5 was still no better than greedy
    (`reports/runs/*_shortform_loop_analysis.json`). The beam results are reported as run. Phase 3 adds a guard
    to the decoder (OpenAI-style fallback: re-decode when the output's compression ratio is too high) and
    tests it on the fine-tuned model.

### Phase 2

21. **Cut & Merge follows the paper's text where Listing 1 disagrees** (§3 table): the min-cut window is
    measured from the segment start, `scores[t]` is read as `scores[i]`, and frame 0 uses `onset` like every other
    frame. Following the listing literally would produce chunks longer than Whisper's 30 s input.
22. **VAD windowing is ours; Silero only when configured.** pyannote provides only the forward pass; windowing (10 s,
    1 s hop) and Hamming-weighted aggregation are in `vad.py`. If a gated model cannot be loaded, the code raises
    `GatedModelError` naming the model page. It never falls back to Silero on its own (`vad.backend: silero` must be
    set explicitly). Silero runs as ONNX, because torch 2.16 (local) no longer has `torch.jit.load`.
23. **`max_dur` and τ are independent**, as in the paper: τ = 15 merges up to 15 s but a single VAD segment can still
    be up to 30 s. The official whisperx code ties both to one `chunk_size`. Gap filling never re-joins segments
    that min-cut separated (it is skipped when the result would exceed `max_dur`).
24. **Words the aligner cannot place.** The paper gives characters missing from the aligner's dictionary "the
    timestamp from the next nearest phoneme". We drop unknown characters inside a word (e.g. `don't` aligns as
    D-O-N-'-T, `mm-hmm` as MMHMM). A word with no known character at all ("2020", "%") gets the gap between its
    aligned neighbours. If a chunk has fewer frames than its characters need, its words are spread over the chunk
    by length. Such words are flagged `aligned: false`.
25. **Word → speaker: largest overlap, else the nearest turn.** Turns in the output are consecutive words of the same
    speaker, split at pauses longer than 2 s (display only; cpWER uses the words).
26. **System A uses OpenAI's `transcribe()` defaults**: greedy, previous-text conditioning, temperature fallback
    0.0–1.0, log-prob threshold −1.0, no-speech threshold 0.6, compression-ratio threshold 1.35 (transformers'
    token-level equivalent of OpenAI's 2.4). This is "plain Whisper" as most users run it.
27. **System C is matched where whisperx allows**: same whisper-small weights (`export_ct2.py`), beam 1, no
    previous-text conditioning, the paper's onset/offset, 30 s chunks, batch 16, same aligner and diarization model.
    Remaining differences are whisperx's: its VAD is its own bundled pyannote segmentation checkpoint, its min.
    on/off durations are fixed at 0.1 s, and its temperature-fallback options stay at their defaults. whisperx pins
    torch 2.8, so it runs in a separate virtual environment and never enters our dependencies.
28. **Word-segmentation collar on both boundaries.** The paper says a predicted word counts when it "overlaps with a
    ground truth word segment within a collar" and matches exactly; we require both start and end within 200 ms.
    Words are normalized one by one (`standard`); a word the normalizer deletes (a filler) is left out on both sides.
29. **DER is the strict variant** (no collar, overlapping speech scored, whole recording as UEM), against reference
    turns built from word times (decision 12). Published AMI DERs often use a 0.25 s collar or exclude overlap, so
    our numbers are not directly comparable to those.
30. **VAD and diarization are cached per meeting** and reused by the ablation runs, which then report `rtf` (stages
    actually run) and `rtf_full` (cached stages' original times added back). The batch-1 ablation uses 4 meetings
    (one per meeting series), since batch size changes speed, not text, apart from numerical noise.
31. **Phase 2 uses zero-shot whisper-small** for all three systems: the comparison is between pipelines, so the model
    only has to be the same. Phase 3 re-runs B with the fine-tuned model.
32. **Three gated pages, not two.** pyannote.audio 4 builds every diarization pipeline, including 3.1, with the PLDA
    file of `pyannote/speaker-diarization-community-1` (a library default; the 3.1 settings and models are otherwise
    used as published). Access to that repo is therefore required as well. Found on the first Kaggle run (403 on
    `plda/xvec_transform.npz`); `check_hf_access.py` now checks all three, and load errors name the repo that refused.
33. **Meeting audio comes from the Hugging Face copy `diarizers-community/ami` (approved by the user, 2026-12-20).**
    The official AMI mirror answered HTTP 503 to every audio request from the laptop and, after one successful
    download, from Kaggle too. `diarizers-community/ami` (CC-BY-4.0, Hugging Face's `diarizers` project) stores the
    16 test meetings as the original `<meeting>.Mix-Headset.wav` files. Checks before switching: file names, format
    (16 kHz, mono, 16-bit PCM), the durations of EN2002a and EN2002b equal to the official files downloaded in the
    first Kaggle session (2143 s and 1787 s, as logged there), TS3003a/b durations equal to our references to 0.01 s,
    and per-meeting turn counts equal to those of our references from the official annotations. Not verified: a
    byte-level comparison with the official files (the mirror would not serve them). `prepare_en.py` writes the
    WAV bytes unchanged and records the dataset revision and each file's SHA-256 in its run record. References still
    come from the official annotations. `data.longform.audio_source: official` restores the mirror.

### Phase 3

34. **Features are computed on the fly, not precomputed.** 108k segments × 80 × 3000 float32 features would take
    about 100 GB; decoding the WAV bytes and computing log-Mel features in the data-loader workers costs CPU time
    that overlaps with the GPU step. *Cheap to change* (`datasets.map` to precompute, if disk allows).
35. **In-training evaluation on a fixed 2,000-segment validation subset**, not the full validation split (13,098
    segments). Decoding the full split every 500 steps would add roughly 15 minutes per evaluation. The subset is
    chosen with the config seed and its segment ids are fingerprinted (SHA-256) in the run record. The test split is
    never used for model selection. *Cheap to change* (`data.in_training_eval_subset`).
36. **Step-0 evaluation (`eval_on_start`).** Gives the zero-shot WER on exactly the same subset, so the training
    curve starts from a measured baseline. It is never chosen as the best checkpoint (it is not a saved checkpoint).
37. **Batch 16 on one GPU (L4, Google Colab) instead of 8 × 2 accumulation on two T4s.** Same effective batch; the
    L4 has 24 GB. Gradient checkpointing is switched off only if the timing run shows it fits and is faster; the
    choice is stored on Drive and in the run records. *Cheap to change.*
38. **Step count from a timing run: 1 epoch if it fits, else the task's 4,000 steps.** 4,000 × 16 = 64,000
    segments is 0.59 of an epoch, so about 44,000 training segments would never be seen. A full epoch shows every
    segment once, so it cannot overfit by repetition. *Decided with the user, 2026-12-20; cheap to change before
    training.*
39. **Training examples are single segments; no joining into ~30 s examples** (decided with the user,
    2026-12-20). The pipeline feeds Whisper merged chunks of up to 30 s from the mixed recording, so the long-form
    gain may be smaller than the segment-level gain; the evaluation measures both.
40. **The Hub repo is created private** (`model.hub_private`). Making it public is one click on the Hub; publishing
    by default is not reversible in practice. The model card is generated only from run records, each number naming
    its record.
41. **Phase 2's VAD and diarization cache is committed** (`reports/runs/longform/cache/`, 1.9 MB). The fine-tuned
    model's full-meeting run reuses the exact same speech regions and speaker turns, so only the ASR model differs
    from Phase 2's system B, and the run needs no pyannote access.
42. **The CTranslate2 export runs in the main environment** (`ctranslate2` 4.9 converts transformers 5 checkpoints;
    checked locally by exporting a fine-tuned whisper-tiny and decoding a LibriSpeech clip with CTranslate2). The
    export is uploaded under `ctranslate2/` in the same Hub repo.
43. **A resumed training run skips `eval_on_start`.** The Colab session disconnected once and the run resumed from
    `checkpoint-500`, which re-evaluated step 500 (4 minutes, same result) and listed it twice in the record's
    `eval_curve`. Resuming now turns `eval_on_start` off, and the summary keeps one evaluation per step.
44. **The error analysis compares the zero-shot and fine-tuned models segment by segment** from the saved
    predictions (`scripts/analyze_finetune.py`, `asrx.evaluate.error_analysis`): top substitutions, deletions and
    insertions, WER per meeting and per duration bucket, looping segments, and segments that got better or worse.
    Explanations in the README that the numbers do not show are labelled as hypotheses.
45. **The per-meeting long-form outputs are committed** (`reports/runs/longform/<run>/<meeting>.json.gz`, about
    11 MB for the six runs plus whisperx's raw output). Each holds the words with times and speakers, the turns,
    the chunks, the diarization and the stage timings of one meeting; the stage timings match the run records.
    They let anyone inspect or re-score a run without a GPU.

### Arabic

46. **The SADA training sample excludes every show that appears in SADA test** (approved by the user,
    2026-12-21). The official splits share 31 shows between train and test (`prepare_ar` record,
    `sada_overlap`), so a model trained on them would hear the same hosts, studios and music in test. The sample
    targets hours per dialect (Najdi 4.5, Hijazi 3, Khaliji 3, MSA 2, the small dialects in full) with a 40 %
    female share within each dialect, visiting whole recordings in a seeded order so few files are downloaded.
    Segments with background music are kept (approved, 2026-12-21): music is a large part of SADA and of
    broadcast audio in general. Changing the plan is a config edit (`data.sada`) and a new `prepare_ar` run.
47. **The loop guard is on for Arabic with a compression-ratio threshold of 3.0, and off for English.** Outputs
    above the threshold are re-decoded by sampling at temperatures 0.2–1.0 (seeded); the least repetitive
    candidate is kept. Arabic letters take two UTF-8 bytes, so normal Arabic text compresses more than English;
    OpenAI's 2.4 would flag real SADA references (`prepare_ar` record, `reference_compression_ratio`: 21 test
    references above 2.4, 2 above 3.0, mostly songs and chants). English keeps Phase 3's settings so its results
    stay comparable. The guard can be switched off (`decoding.loop_guard.enabled: false`) for an ablation.
48. **Arabic training text is SADA's `GroundTruthText` with the annotation marks removed**: `#غير_واضح` (unclear),
    `#` before fillers (the filler is kept), `***` (bleeped), `--` (cut-off word; the fragment is kept), `/`
    (interruption) and `_`. Diacritics and tatweel are removed because annotators use them inconsistently; hamza
    forms, taa marbuta and punctuation are kept, so the model writes normal Arabic. `ProcessedText` was not used:
    it also unifies alef forms (the model would never write hamza) and is empty in some rows. Segments marked
    unclear or bleeped are dropped from training and kept in test with a flag, so they can be scored separately.
    The main scoring normalization unifies alef forms and digits but does not merge ة/ه or ى/ي, which change words.
49. **Common Voice was dropped for SADA + MGB-3** (decided with the user, 2026-12-21). Common Voice is read speech
    by volunteers; SADA and MGB-3 are spontaneous, multi-speaker broadcast speech, closer to the meeting setting of
    the English half. The Common Voice placeholders (`configs/ar_cv.yaml`, two stub modules) were removed.
50. **The Arabic long-form test uses the SADA test recordings** (approved by the user, 2026-12-21): 116 recordings
    of about 10 minutes with several speakers each. MGB-2 episodes remain optional if access is granted. SADA
    transcribes only part of each recording, so long-form scoring is limited to the transcribed regions
    (decision 53).
51. **Arabic forced alignment uses `jonatasgrosman/wav2vec2-large-xlsr-53-arabic`** through a Hugging Face branch
    in `CTCAligner` (blank = the tokenizer's pad token, `|` as word delimiter). torchaudio ships no Arabic bundle.
    The repo holds only a `.bin` checkpoint; it is loaded with `use_safetensors=False`, because otherwise
    transformers starts a background conversion request that can block the interpreter from exiting.
52. **`model.hub_repo` and `model.push_repo` are separate.** `hub_repo` names a published model that inference
    uses; `push_repo` names where training pushes. The Arabic config sets only `push_repo`
    (`WalledExodia1/whisper-small-sada-ar`, private), so nothing serves an Arabic model before one exists.
53. **Arabic long-form scoring is limited to the transcribed regions (a UEM).** SADA transcribes only part of
    each test recording, so scoring the whole file would count every word the pipeline hears in untranscribed
    speech as an insertion. The scored region is the union of transcribed segments minus segments flagged unclear
    or bleeped (speech without usable text). Hypothesis words count only if their midpoint lies inside it (system
    A: its timed segments), DER uses it as the pyannote UEM, and cpWER uses the same filtered words. SADA has
    segment times but no word times, so each reference word carries its segment's span: speaker turns and the
    turn-ordered transcript are exact, and word-timing precision/recall is not computed for Arabic. A word cut by a
    region boundary can be dropped or kept by the midpoint rule; the records report the scored hours.
