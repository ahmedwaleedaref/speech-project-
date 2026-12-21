"""Everything notebooks/colab_serve.ipynb does, kept in the repo so every run uses the latest code.

The notebook holds only its settings and a bootstrap cell that pulls this repository and imports this module,
then one call per step:

    colab_serve.setup(...)   GPU + ffmpeg check, dependency install, HF_TOKEN check, model pre-download
    colab_serve.serve(...)   uvicorn + Cloudflare Quick Tunnel, registered with <SITE_URL>/api/backend
    colab_serve.log()        tail of the server log
    colab_serve.stop(...)    clear the registered URL, stop the tunnel and the server

A fix pushed to this file reaches every notebook, whether it is opened from GitHub, saved to Drive, or an old tab
whose cells were loaded before the fix: the bootstrap cell fetches the branch and reloads the module each time.
Colab Secrets can only be read from the notebook's own process, which is why this is imported, not run as a script.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# Cloudflare answers the default "Python-urllib/x.y" user agent with 403 (error 1010), so every request names itself.
USER_AGENT = "onrecord-colab/1.0"
CLOUDFLARED = "/content/cloudflared"
SERVER_LOG = "/content/server.log"
TUNNEL_LOG = "/content/tunnel.log"
TUNNEL_RE = re.compile(r"https://[-a-z0-9]+\.trycloudflare\.com")
# Colab ships its own CUDA build of PyTorch; installing the repo's pins over it breaks CUDA (DESIGN.md decision 7).
KEEP_COLAB = re.compile(r"^(#|torch==|torchaudio==|torchvision==|torchcodec==|triton==|nvidia-|cuda-|setuptools==|"
                        r"pip==|wheel==)")
# The languages this Colab serves, with their configs (the same map as app/server.py's LANGUAGE_CONFIGS). A language
# whose config has no model.hub_repo is skipped: nothing to download, and the server answers 501 for it.
LANGUAGES = {"en": "configs/en_ami.yaml", "ar": "configs/ar_sada.yaml"}


# ───────────────────────── small helpers ─────────────────────────

def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, **kw)


def clean_secret(value: str | None, name: str = "") -> str:
    """The value alone: secrets pasted as NAME=value or wrapped in quotes are a common slip."""
    v = (value or "").strip().strip("'\"").strip()
    if name and v.upper().startswith(f"{name.upper()}="):
        v = v.split("=", 1)[1].strip().strip("'\"").strip()
    return v


def secret(name: str) -> str:
    """A Colab secret, cleaned; empty when it is missing or notebook access is off."""
    try:
        from google.colab import userdata
        return clean_secret(userdata.get(name), name)
    except Exception:
        return ""


def http(url: str, method: str = "GET", body: dict | None = None, token: str = "", timeout: float = 10):
    """(status, text) for a request; HTTP errors are returned, not raised. Network errors raise."""
    headers = {"User-Agent": USER_AGENT}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode(errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode(errors="replace")


def origins(site_url: str, allowed_origins: str = "") -> list[str]:
    """CORS origins for the server: the site first, then any extra ones, without trailing slashes or repeats."""
    out = []
    for o in [site_url, *allowed_origins.split(",")]:
        o = o.strip().rstrip("/")
        if o and o not in out:
            out.append(o)
    return out


def explain_register_failure(status: int, text: str) -> str:
    """One plain sentence for a failed POST/DELETE to <site>/api/backend."""
    if status == 401:
        return ("the site rejected REGISTER_SECRET (401): the Colab secret must match the one set on Cloudflare "
                "Pages (frontend/.dev.vars on the machine that deployed it).")
    if status == 403 and "1010" in text:
        return "Cloudflare blocked the request by its user agent (403, error 1010)."
    if status == 400:
        return f"the site refused the URL (400): {text.strip()[:200]}"
    if status in (404, 405):
        return f"{status}: /api/backend is missing on the site; is the frontend deployed with its functions/ folder?"
    return f"HTTP {status}: {text.strip()[:200]}"


def _stop(pattern: str) -> None:
    subprocess.run(["pkill", "-f", pattern], check=False)


def _tail(path: str, n: int = 3000) -> str:
    try:
        return Path(path).read_text(errors="replace")[-n:]
    except OSError:
        return ""


# ───────────────────────── step 1: setup ─────────────────────────

def load_hf_token() -> str:
    token = secret("HF_TOKEN")
    if not token:
        raise SystemExit("Add a Colab secret named HF_TOKEN (key icon, left bar) and switch on Notebook access.")
    os.environ["HF_TOKEN"] = token
    return token


def setup(use_drive_cache: bool = False, drive_cache_dir: str = "/content/drive/MyDrive/asrx_cache",
          install: bool = True, predownload: bool = True) -> None:
    """Check the machine, install dependencies, check Hugging Face access, and download the models."""
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True)
    print("GPU    :", gpu.stdout.strip() or "none (Runtime → Change runtime type → T4 GPU)")

    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        _run(["apt-get", "update", "-qq"])
        _run(["apt-get", "install", "-qq", "-y", "ffmpeg"])
    for tool in ("ffmpeg", "ffprobe"):
        first = subprocess.run([tool, "-version"], capture_output=True, text=True).stdout.splitlines()
        print(f"{tool:<7}:", first[0] if first else "missing")

    if use_drive_cache:
        from google.colab import drive
        drive.mount("/content/drive")
        for env, sub in (("HF_HOME", "huggingface"), ("TORCH_HOME", "torch")):
            os.makedirs(os.path.join(drive_cache_dir, sub), exist_ok=True)
            os.environ[env] = os.path.join(drive_cache_dir, sub)
        print("Cache  :", drive_cache_dir)

    if install:
        reqs = [ln for ln in Path("requirements.txt").read_text().splitlines() if ln.strip() and not KEEP_COLAB.match(ln)]
        Path("/tmp/req-colab.txt").write_text("\n".join(reqs) + "\n")
        frozen = subprocess.run([sys.executable, "-m", "pip", "list", "--format=freeze"], capture_output=True, text=True)
        keep = [ln for ln in frozen.stdout.splitlines() if re.match(r"^(torch|torchaudio|torchvision)==", ln)]
        Path("/tmp/colab-torch.txt").write_text("\n".join(keep) + "\n")
        print("Keeping Colab's", ", ".join(keep) or "PyTorch")
        _run([sys.executable, "-m", "pip", "install", "-q", "-r", "/tmp/req-colab.txt", "-c", "/tmp/colab-torch.txt"])
        _run([sys.executable, "-m", "pip", "install", "-q", "-e", ".", "--no-deps"])
        _run([sys.executable, "-c", "from importlib.metadata import version as v; import torch; "
              "print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '|', "
              "', '.join(f'{p} {v(p)}' for p in ['fastapi', 'uvicorn', 'transformers', 'pyannote.audio']))"])

    load_hf_token()
    r = subprocess.run([sys.executable, "scripts/check_hf_access.py"], capture_output=True, text=True)
    print((r.stdout + r.stderr).strip())
    if r.returncode != 0:
        raise SystemExit("Stopping: HF_TOKEN cannot access a gated model (accept the conditions on the page named above).")

    if predownload:
        # A fresh process: the editable install isn't importable in the running kernel, and pyannote breaks on
        # Colab's inline matplotlib backend.
        # Both languages are downloaded here, so the first Arabic recording doesn't wait for ~2 GB of models.
        code = ("import os\nfrom asrx.config import load_config\nfrom asrx.pipeline import WhisperXPipeline\n"
                f"for lang, path in {LANGUAGES!r}.items():\n"
                "    cfg = load_config(path)\n"
                "    model_id = cfg['model'].get('hub_repo')\n"
                "    if not model_id:\n"
                "        print(f'{lang}: no published model, skipped', flush=True)\n"
                "        continue\n"
                "    print(f'{lang}: downloading models for', model_id, flush=True)\n"
                "    WhisperXPipeline(cfg, model_id=model_id, token=os.environ.get('HF_TOKEN')).load_models()\n"
                "print('Models ready.')\n")
        _run([sys.executable, "-c", code], env={**os.environ, "MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1"})


# ───────────────────────── step 2: serve ─────────────────────────

def start_server(port: int, site_url: str, allowed_origins: str = "", allowed_origin_regex: str = "",
                 asrx_overrides: str = "", wait_s: int = 300) -> dict:
    _stop("uvicorn app.server:app")
    time.sleep(1)
    env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1", "PRELOAD": ",".join(LANGUAGES),
           "ALLOWED_ORIGINS": ",".join(origins(site_url, allowed_origins)),
           "ALLOWED_ORIGIN_REGEX": allowed_origin_regex.strip(), "ASRX_OVERRIDES": asrx_overrides.strip()}
    log = open(SERVER_LOG, "w")
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.server:app", "--host", "0.0.0.0", "--port",
                             str(port), "--workers", "1", "--proxy-headers", "--forwarded-allow-ips=*"],
                            env=env, stdout=log, stderr=subprocess.STDOUT)
    deadline = time.time() + wait_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise SystemExit("The server stopped while starting. Last log lines:\n" + _tail(SERVER_LOG))
        try:
            status, text = http(f"http://127.0.0.1:{port}/health", timeout=2)
            if status == 200:
                return json.loads(text)
        except Exception:
            pass
        time.sleep(2)
    raise SystemExit(f"The server did not answer /health within {wait_s} s. Last log lines:\n" + _tail(SERVER_LOG))


def start_tunnel(port: int) -> tuple[str, bool]:
    """(public URL, whether <url>/health answered 200)."""
    _stop(CLOUDFLARED)
    time.sleep(1)
    if not os.path.exists(CLOUDFLARED):
        _run(["wget", "-q", "-O", CLOUDFLARED,
              "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"])
        os.chmod(CLOUDFLARED, 0o755)
    log = open(TUNNEL_LOG, "w")
    proc = subprocess.Popen([CLOUDFLARED, "tunnel", "--no-autoupdate", "--url", f"http://localhost:{port}"],
                            stdout=log, stderr=subprocess.STDOUT)
    url = None
    for _ in range(60):
        if proc.poll() is not None:
            raise SystemExit("cloudflared stopped while starting:\n" + _tail(TUNNEL_LOG, 2000))
        m = TUNNEL_RE.search(_tail(TUNNEL_LOG, 100_000))
        if m:
            url = m.group(0)
            break
        time.sleep(1)
    if not url:
        raise SystemExit("cloudflared printed no tunnel URL in 60 s:\n" + _tail(TUNNEL_LOG, 2000))
    for _ in range(20):  # the new hostname takes a few seconds to reach Cloudflare's edge
        try:
            if http(f"{url}/health", timeout=4)[0] == 200:
                return url, True
        except Exception:
            pass
        time.sleep(2)
    return url, False


def register(site_url: str, tunnel_url: str) -> bool:
    """Tell the site where the backend is now. Never raises: the server is usable either way."""
    site = site_url.strip().rstrip("/")
    if not site:
        print("Site   : no SITE_URL set, so the site was not told about this tunnel.")
        return False
    token = secret("REGISTER_SECRET")
    if not token:
        print(f"Site   : not registered. Add the Colab secret REGISTER_SECRET to connect {site} automatically.")
        return False
    try:
        status, text = http(f"{site}/api/backend", "POST", {"url": tunnel_url}, token, timeout=15)
    except Exception as exc:
        print(f"Site   : could not reach {site} ({type(exc).__name__}: {exc}).")
        return False
    if status == 200:
        print(f"Site   : registered. {site} now sends recordings to this Colab.")
        return True
    print(f"Site   : NOT registered: {explain_register_failure(status, text)}")
    return False


def serve(site_url: str = "", allowed_origins: str = "", allowed_origin_regex: str = "", port: int = 8000,
          asrx_overrides: str = "") -> str:
    """Start the API and a public tunnel, and register the tunnel with the site. Returns the tunnel URL."""
    if not os.environ.get("HF_TOKEN"):
        load_hf_token()
    health = start_server(port, site_url, allowed_origins, allowed_origin_regex, asrx_overrides)
    langs = ", ".join(f"{k}: {v['status']}" for k, v in health.get("languages", {}).items())
    print(f"Server : up on port {port} (GPU {health.get('gpu')}; {langs})")
    url, ready = start_tunnel(port)
    print("Tunnel :", url, "" if ready else "(not answering yet; see /content/tunnel.log)")
    if ready:
        register(site_url, url)
    else:
        print("Site   : not registered, because the tunnel is not answering yet. Run this cell again.")
    try:
        from google.colab.output import eval_js
        print("Proxy  :", eval_js(f"google.colab.kernel.proxyPort({port})"), "(works in this browser only)")
    except Exception:
        pass
    if site_url.strip():
        print(f"\nOpen {site_url.strip().rstrip('/')}/app and drop a recording. Keep this tab open while you use it.")
    return url


# ───────────────────────── log and stop ─────────────────────────

def log(n: int = 4000) -> None:
    print(_tail(SERVER_LOG, n) or "(no server log yet)")


def stop(site_url: str = "") -> None:
    site = site_url.strip().rstrip("/")
    token = secret("REGISTER_SECRET")
    if site and token:
        try:
            status, text = http(f"{site}/api/backend", "DELETE", token=token)
            print("Site   :", "cleared" if status == 200 else f"not cleared: {explain_register_failure(status, text)}")
        except Exception as exc:
            print("Site   : could not reach it:", type(exc).__name__, exc)
    _stop(CLOUDFLARED)
    _stop("uvicorn app.server:app")
    print("Stopped the tunnel and the server.")
