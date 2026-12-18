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

*To be written after inspecting the AMI transcripts (casing, punctuation, fillers, disfluency markers).*

## 3. VAD and Cut & Merge (Phase 2)

*To be written. Will include the discrepancy between the paper's Listing 1 and its §2.2 text.*

## 4. Decoding, alignment, diarization (Phase 2)

*To be written.*

## 5. Training (Phase 3)

*To be written.*

## 6. Arabic (Phase 5)

*To be written.*

## Decisions to review

Choices that the task description or the paper did not dictate. Each lists the alternative and the cost of changing it later.

### Phase 0

1. **Local Python 3.11** (`uv venv --python 3.11`). The system Python is 3.14, which pyannote and parts of the
   PyTorch stack do not yet support reliably. 3.11 is supported across the stack and is close to the
   Kaggle and Colab runtimes. *Cheap to change.*
2. **`requirements.txt` is a frozen resolve, not hand-written pins.** `requirements.in` lists the direct
   dependencies; `make lock` installs them and freezes the exact set that actually installed. `pyproject.toml`
   keeps unpinned direct dependencies so `pip install -e .` doesn't fight a platform's preinstalled torch.
3. **Audio I/O uses `soundfile` + `librosa` (soxr resampler), not `torchaudio.load`.** Recent torchaudio
   releases moved decoding to `torchcodec` and deprecated their I/O functions; `soundfile` reads WAV/FLAC/OGG
   with no extra system dependency. MP3 input in the demo may need `librosa`'s `audioread` fallback (Phase 4).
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
7. **Kaggle/Colab installs will not reinstall torch.** The notebooks (Phase 1+) will install
   `requirements.txt` minus the torch/torchaudio/NVIDIA lines, keeping the platform's CUDA build, and
   record the versions actually used in each run record. *Revisit if a version mismatch breaks something.*
