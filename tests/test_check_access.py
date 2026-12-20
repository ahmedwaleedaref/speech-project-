"""scripts/check_hf_access.py tells an invalid token apart from a valid token without access (no network)."""

import importlib.util
from pathlib import Path

import huggingface_hub
from huggingface_hub.errors import GatedRepoError

_SPEC = importlib.util.spec_from_file_location(
    "check_hf_access", Path(__file__).resolve().parents[1] / "scripts" / "check_hf_access.py")
ca = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ca)


class _Gated(GatedRepoError):
    def __init__(self):  # skip the HTTP-response constructor
        Exception.__init__(self, "401 gated")


def test_missing_token():
    account, problems = ca.check(token="  \n")
    assert account is None and "not set" in problems[0]


def test_invalid_token(monkeypatch):
    def bad(token):
        raise RuntimeError("401")

    monkeypatch.setattr(huggingface_hub, "whoami", bad)
    account, problems = ca.check(token="hf_bad")
    assert account is None and "not valid" in problems[0]


def test_valid_token_without_access_names_the_page_and_account(monkeypatch):
    seen = {}

    def whoami(token):
        seen["token"] = token
        return {"name": "someone", "auth": {"accessToken": {"role": "fineGrained"}}}

    def auth_check(repo, token):
        if repo.endswith("3.1"):
            raise _Gated()

    monkeypatch.setattr(huggingface_hub, "whoami", whoami)
    monkeypatch.setattr(huggingface_hub, "auth_check", auth_check)
    account, problems = ca.check(token=" hf_ok\n")
    assert seen["token"] == "hf_ok" and account == "someone"
    assert len(problems) == 1 and "https://huggingface.co/pyannote/speaker-diarization-3.1" in problems[0]
    assert "fine-grained" in problems[0]
