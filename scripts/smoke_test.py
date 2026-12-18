"""Phase 0 smoke test: transcribe one short public clip with Whisper-tiny on CPU.

By default the clip is the first utterance of ``hf-internal-testing/librispeech_asr_dummy``
(a 73-utterance LibriSpeech excerpt used by the transformers test suite). Pass ``--audio``
to transcribe a local file instead. Writes a run record to ``reports/runs/``.

    python scripts/smoke_test.py
    python scripts/smoke_test.py --audio path/to/file.wav
"""

from __future__ import annotations

import argparse

import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from asrx.audio import SAMPLE_RATE, load_audio, to_mono_16k
from asrx.runs import Timer, write_run_record

SAMPLE_DATASET = "hf-internal-testing/librispeech_asr_dummy"


def load_sample(audio_path: str | None) -> tuple:
    """Return (16 kHz mono samples, reference text or None, source description)."""
    if audio_path:
        return load_audio(audio_path), None, audio_path
    from datasets import Audio, load_dataset

    ds = load_dataset(SAMPLE_DATASET, "clean", split="validation")
    # Decode with soundfile rather than the default backend, which may need torchcodec.
    ds = ds.cast_column("audio", Audio(decode=False))
    row = ds[0]
    import io

    import soundfile as sf

    audio, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
    return to_mono_16k(audio, sr), row["text"], f"{SAMPLE_DATASET}/clean/validation[0] (id={row['id']})"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="openai/whisper-tiny")
    parser.add_argument("--audio", default=None, help="local audio file (default: public LibriSpeech sample)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-record", action="store_true", help="do not write a run record")
    args = parser.parse_args()

    audio, reference, source = load_sample(args.audio)
    duration = len(audio) / SAMPLE_RATE

    processor = WhisperProcessor.from_pretrained(args.model)
    model = WhisperForConditionalGeneration.from_pretrained(args.model).to(args.device).eval()
    features = processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features

    with Timer() as t, torch.inference_mode():
        ids = model.generate(features.to(args.device), language="en", task="transcribe")
    hypothesis = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

    print(f"source     : {source}")
    print(f"duration   : {duration:.2f} s, decode time {t.elapsed:.2f} s, RTF {t.elapsed / duration:.3f}")
    print(f"reference  : {reference}")
    print(f"hypothesis : {hypothesis}")

    if not args.no_record:
        path = write_run_record(
            "phase0_smoke_test",
            model_id=args.model,
            dataset={"source": source, "duration_s": round(duration, 3)},
            config={"device": args.device, "decoding": "greedy", "language": "en"},
            metrics={"rtf": round(t.elapsed / duration, 4)},
            runtime_s=round(t.elapsed, 3),
            extra={"reference": reference, "hypothesis": hypothesis},
        )
        print(f"run record : {path}")


if __name__ == "__main__":
    main()
