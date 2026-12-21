"""scripts/colab_serve.py, the code behind notebooks/colab_serve.ipynb (no Colab, no GPU, no network)."""

import ast
import http.server
import importlib.util
import json
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("colab_serve", ROOT / "scripts" / "colab_serve.py")
cs = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cs)


@pytest.mark.parametrize("raw, expected", [
    ("hf_abc", "hf_abc"), ("  hf_abc\n", "hf_abc"), ('"hf_abc"', "hf_abc"), ("'hf_abc'", "hf_abc"),
    ('HF_TOKEN="hf_abc"', "hf_abc"), ("hf_token=hf_abc", "hf_abc"), (None, ""),
])
def test_clean_secret(raw, expected):
    assert cs.clean_secret(raw, "HF_TOKEN") == expected


def test_origins_put_the_site_first_without_slashes_or_repeats():
    assert cs.origins("https://site.dev/", " https://a.dev/, https://site.dev ,") == ["https://site.dev", "https://a.dev"]
    assert cs.origins("", "") == []


def test_tunnel_url_is_found_in_cloudflared_output():
    line = "2026-12-21 INF |  https://firefox-contents-appointment-tagged.trycloudflare.com  |"
    assert cs.TUNNEL_RE.search(line).group(0) == "https://firefox-contents-appointment-tagged.trycloudflare.com"


def test_install_keeps_colabs_pytorch():
    kept = [ln for ln in (ROOT / "requirements.txt").read_text().splitlines() if ln.strip() and not cs.KEEP_COLAB.match(ln)]
    assert kept and not any(ln.startswith(("torch==", "torchaudio==", "nvidia-")) for ln in kept)
    assert any(ln.startswith("fastapi==") for ln in kept)


def test_register_failure_messages_name_the_cause():
    assert "REGISTER_SECRET" in cs.explain_register_failure(401, '{"detail":"unauthorized"}')
    assert "user agent" in cs.explain_register_failure(403, "error code: 1010")


class _Site(http.server.BaseHTTPRequestHandler):
    """A stand-in for <site>/api/backend that records what it was sent."""
    reply = (200, "{}")
    seen: list = []

    def _answer(self):
        n = int(self.headers.get("Content-Length") or 0)
        type(self).seen.append({"method": self.command, "path": self.path, "ua": self.headers.get("User-Agent"),
                                "auth": self.headers.get("Authorization"),
                                "body": json.loads(self.rfile.read(n)) if n else None})
        code, text = type(self).reply
        self.send_response(code)
        self.end_headers()
        self.wfile.write(text.encode())

    do_POST = do_DELETE = do_GET = _answer

    def log_message(self, *a):
        pass


@pytest.fixture
def site(monkeypatch):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Site)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    _Site.seen = []
    monkeypatch.setattr(cs, "secret", lambda name: "s3cret" if name == "REGISTER_SECRET" else "")
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_register_posts_the_tunnel_with_a_named_user_agent(site, capsys):
    _Site.reply = (200, '{"url":"https://x.trycloudflare.com"}')
    assert cs.register(site + "/", "https://x.trycloudflare.com") is True
    req = _Site.seen[0]
    assert req["method"] == "POST" and req["path"] == "/api/backend"
    assert req["ua"] == cs.USER_AGENT and not req["ua"].startswith("Python-urllib")
    assert req["auth"] == "Bearer s3cret" and req["body"] == {"url": "https://x.trycloudflare.com"}
    assert "registered" in capsys.readouterr().out


def test_register_reports_a_wrong_secret_instead_of_crashing(site, capsys):
    _Site.reply = (401, '{"detail":"unauthorized"}')
    assert cs.register(site, "https://x.trycloudflare.com") is False
    assert "REGISTER_SECRET" in capsys.readouterr().out


def test_register_without_a_secret_skips_quietly(site, monkeypatch, capsys):
    monkeypatch.setattr(cs, "secret", lambda name: "")
    assert cs.register(site, "https://x.trycloudflare.com") is False
    assert not _Site.seen and "REGISTER_SECRET" in capsys.readouterr().out


def test_stop_clears_the_site(site, monkeypatch):
    monkeypatch.setattr(cs, "_stop", lambda pattern: None)
    _Site.reply = (200, '{"url":null}')
    cs.stop(site)
    assert _Site.seen[0]["method"] == "DELETE" and _Site.seen[0]["ua"] == cs.USER_AGENT


def test_notebook_cells_compile_and_use_only_defined_settings():
    nb = json.loads((ROOT / "notebooks" / "colab_serve.ipynb").read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for src in code:
        ast.parse(src)
    settings = {}
    exec(code[0], {}, settings)  # the first code cell is plain assignments
    calls = "\n".join(code[2:])
    tree = ast.parse("\n".join(code))
    defined = set(settings) | {t.id for n in ast.walk(tree) if isinstance(n, ast.Assign) for t in n.targets
                               if isinstance(t, ast.Name)}
    used = {n.id for n in ast.walk(ast.parse(calls)) if isinstance(n, ast.Name) and n.id.isupper()}
    assert used <= defined, f"cells use settings that are never defined: {used - defined}"
    for name in ("setup", "serve", "log", "stop"):
        assert f"colab_serve.{name}(" in calls and callable(getattr(cs, name))
