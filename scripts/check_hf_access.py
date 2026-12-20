"""Check that the token in HF_TOKEN can download the gated pyannote models (no download, no token output).

    python scripts/check_hf_access.py

Exit code 0 when every model is accessible; otherwise prints, for each model that is not, the page
whose conditions must be accepted, and exits with 1.
"""

from __future__ import annotations

import os
import sys

GATED_MODELS = ("pyannote/segmentation-3.0", "pyannote/speaker-diarization-3.1")


def check(model_ids=GATED_MODELS, token: str | None = None) -> list[str]:
    """Return a list of problems (empty when all models are accessible)."""
    from huggingface_hub import auth_check
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    if not token:
        return [f"HF_TOKEN is not set: create a read token at https://huggingface.co/settings/tokens, "
                f"accept the conditions at https://huggingface.co/{m}" for m in model_ids]
    problems = []
    for m in model_ids:
        try:
            auth_check(m, token=token)
        except GatedRepoError:
            problems.append(f"{m}: access not granted. Accept the conditions at https://huggingface.co/{m} "
                            f"with the account that owns the token.")
        except RepositoryNotFoundError:
            problems.append(f"{m}: not found or the token is invalid (https://huggingface.co/{m}).")
    return problems


def main() -> int:
    problems = check(token=os.environ.get("HF_TOKEN"))
    for p in problems:
        print("NO ACCESS:", p)
    if not problems:
        print("ok: token can access", ", ".join(GATED_MODELS))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
