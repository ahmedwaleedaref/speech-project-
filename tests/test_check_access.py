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


def _http_error(status):
    exc = RuntimeError(f"HTTP {status}")
    exc.response = type("R", (), {"status_code": status})()
    return exc


def test_rejected_token(monkeypatch):
    def bad(token):
        raise _http_error(401)

    monkeypatch.setattr(huggingface_hub, "whoami", bad)
    account, problems = ca.check(token="hf_bad")
    assert account is None and "rejected" in problems[0] and "401" in problems[0]


def test_rate_limited_whoami_still_checks_the_models(monkeypatch):
    # Colab shares IPs, so whoami can answer 429 for a perfectly good token.
    checked = []

    def limited(token):
        raise _http_error(429)

    monkeypatch.setattr(huggingface_hub, "whoami", limited)
    monkeypatch.setattr(huggingface_hub, "auth_check", lambda m, token: checked.append(m))
    account, problems = ca.check(token="hf_good")
    assert account is None and problems == [] and checked == list(ca.GATED_MODELS)


def test_secret_pasted_with_name_or_quotes(monkeypatch):
    seen = {}
    monkeypatch.setattr(huggingface_hub, "whoami", lambda token: seen.setdefault("t", token) and {"name": "x"})
    monkeypatch.setattr(huggingface_hub, "auth_check", lambda m, token: None)
    ca.check(token=' HF_TOKEN="hf_abc" ')
    assert seen["t"] == "hf_abc"


def test_value_that_is_not_a_token():
    account, problems = ca.check(token="my token")
    assert account is None and "start with hf_" in problems[0]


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
