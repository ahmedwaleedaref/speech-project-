"""Check that the token in HF_TOKEN can download the gated pyannote models (no download, no token output).

    python scripts/check_hf_access.py

Exit code 0 when every model is accessible; otherwise prints, for each model that is not, the page
whose conditions must be accepted, and exits with 1.
"""

from __future__ import annotations

import os
import sys

# pyannote.audio 4 builds every diarization pipeline with the PLDA file of speaker-diarization-community-1,
# so loading 3.1 needs access to that repo as well.
GATED_MODELS = ("pyannote/segmentation-3.0", "pyannote/speaker-diarization-3.1",
                "pyannote/speaker-diarization-community-1")


def check(model_ids=GATED_MODELS, token: str | None = None) -> tuple[str | None, list[str]]:
    """Return (account name or None, list of problems); no problems means every model is accessible.

    Hugging Face answers 401 both for an invalid token and for a valid token without access, so the
    token is verified on its own first (``whoami``) to tell the two cases apart.
    """
    from huggingface_hub import auth_check, whoami
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    token = (token or "").strip()
    if not token:
        return None, ["HF_TOKEN is not set (or empty): create a read token at https://huggingface.co/settings/tokens "
                      "and store it as the HF_TOKEN secret."]
    try:
        info = whoami(token=token)
    except Exception as exc:
        return None, [f"the token in HF_TOKEN is not valid ({type(exc).__name__}): check the secret's value "
                      f"(whole token, starting with hf_), or create a new Read token at "
                      f"https://huggingface.co/settings/tokens."]
    account = info.get("name")
    problems = []
    role = (info.get("auth", {}).get("accessToken", {}) or {}).get("role")
    for m in model_ids:
        try:
            auth_check(m, token=token)
        except GatedRepoError:
            hint = (" The token is fine-grained: enable 'Read access to contents of all public gated repos you can "
                    "access' for it, or use a Read token." if role == "fineGrained" else "")
            problems.append(f"{m}: the token (account {account}) has no access. Accept the conditions at "
                            f"https://huggingface.co/{m} while logged in as {account}.{hint}")
        except RepositoryNotFoundError:
            problems.append(f"{m}: repository not found (https://huggingface.co/{m}).")
    return account, problems


def main() -> int:
    account, problems = check(token=os.environ.get("HF_TOKEN"))
    if account:
        print(f"token belongs to Hugging Face account: {account}")
    for p in problems:
        print("NO ACCESS:", p)
    if not problems:
        print("ok: token can access", ", ".join(GATED_MODELS))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
