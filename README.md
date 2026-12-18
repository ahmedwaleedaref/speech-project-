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

> Status: Phase 0 (project setup). See `DESIGN.md` for architecture and decisions.

## Setup

Requires Python ≥ 3.10 (developed on 3.11) and [uv](https://docs.astral.sh/uv/) (plain `pip` also works).

```bash
make setup                 # .venv with the pinned requirements.txt + `pip install -e .`
source .venv/bin/activate
make test                  # unit tests, CPU only, no HF token needed
make smoke                 # Whisper-tiny transcribes one public LibriSpeech clip on CPU
```

Gated pyannote models (`pyannote/segmentation-3.0`, `pyannote/speaker-diarization-3.1`) need a Hugging Face
token with access accepted on both model pages, exported as `HF_TOKEN`. The token is read from the
environment only and is never written to disk.

## Running each phase

`make help` prints the commands. Training and full evaluation run on Kaggle (T4 ×2) or Colab via the
notebooks in `notebooks/`, which clone this repository, install it and call the scripts.

## Results

Every number in this section comes from a run record in `reports/runs/`. No results have been produced yet.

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
