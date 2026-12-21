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


def clean_token(token: str | None) -> str:
    """The token alone: secrets pasted as HF_TOKEN=hf_... or wrapped in quotes are a common slip."""
    token = (token or "").strip().strip("'\"").strip()
    if token.upper().startswith("HF_TOKEN="):
        token = token.split("=", 1)[1].strip().strip("'\"").strip()
    return token


def check(model_ids=GATED_MODELS, token: str | None = None) -> tuple[str | None, list[str]]:
    """Return (account name or None, list of problems); no problems means every model is accessible.

    Hugging Face answers 401 both for an invalid token and for a valid token without access, so the
    token is verified on its own first (``whoami``) to tell the two cases apart.
    """
    from huggingface_hub import auth_check, whoami
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    token = clean_token(token)
    if not token:
        return None, ["HF_TOKEN is not set (or empty): create a read token at https://huggingface.co/settings/tokens "
                      "and store it as the HF_TOKEN secret."]
    if not token.startswith("hf_"):
        return None, [f"HF_TOKEN does not look like a Hugging Face token: it should start with hf_ (the value here "
                      f"is {len(token)} characters long). Paste only the token into the secret's value."]
    account, role = None, None
    try:
        info = whoami(token=token)
        account = info.get("name")
        role = (info.get("auth", {}).get("accessToken", {}) or {}).get("role")
    except Exception as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status == 401:
            return None, ["Hugging Face rejected the token in HF_TOKEN (HTTP 401): it was deleted, expired or "
                          "mistyped. Create a new Read token at https://huggingface.co/settings/tokens."]
        # whoami is rate-limited per IP and Colab shares IPs between users, so a 429 or a network error here says
        # nothing about the token: carry on and test the models themselves.
        print(f"note: could not look up the token's account ({type(exc).__name__}, HTTP {status}); "
              f"checking model access directly.")
    who = account or "the account that owns this token"
    problems = []
    for m in model_ids:
        try:
            auth_check(m, token=token)
        except GatedRepoError:
            hint = (" The token is fine-grained: enable 'Read access to contents of all public gated repos you can "
                    "access' for it, or use a Read token." if role == "fineGrained" else "")
            problems.append(f"{m}: the token ({who}) has no access. Accept the conditions at "
                            f"https://huggingface.co/{m} while logged in as {who}.{hint}")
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
