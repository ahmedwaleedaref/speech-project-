"""Convert a Hugging Face Whisper checkpoint to CTranslate2, the format whisperx / faster-whisper load.

Used for the reference system C, so that whisperx runs exactly the same weights as our pipeline
(openai/whisper-small in Phase 2, the fine-tuned model in Phase 3). Needs ``ctranslate2`` and
``transformers``; on Kaggle it runs in the whisperx virtual environment, which has both.

    python scripts/export_ct2.py --model openai/whisper-small --out ct2/whisper-small
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True, help="Hugging Face model id or local checkpoint directory")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--quantization", default="float16")
    args = p.parse_args()
    if (args.out / "model.bin").exists():
        print(f"{args.out} exists, skipping")
        return 0
    from ctranslate2.converters import TransformersConverter

    converter = TransformersConverter(args.model, copy_files=["tokenizer.json", "preprocessor_config.json"])
    converter.convert(str(args.out), quantization=args.quantization)
    print(f"converted {args.model} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
