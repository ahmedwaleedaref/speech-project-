"""Run records: every reported number must trace to a JSON file in ``reports/runs/``.

A run record stores the config, git commit, model id, dataset split, metrics,
runtime and environment of one script invocation.
"""

from __future__ import annotations

import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = REPO_ROOT / "reports" / "runs"

_TRACKED_PACKAGES = ("torch", "torchaudio", "transformers", "datasets", "pyannote.audio", "jiwer")


def git_commit() -> str | None:
    """Return the current commit hash, suffixed with ``-dirty`` if there are local changes."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=REPO_ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return f"{sha}-dirty" if dirty else sha


def environment_info() -> dict[str, Any]:
    """Collect Python, platform, package versions and the accelerator in use."""
    versions = {}
    for pkg in _TRACKED_PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    device = "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            device = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return {"python": platform.python_version(), "platform": platform.platform(),
            "device": device, "packages": versions}


def write_run_record(
    name: str,
    *,
    config: Mapping[str, Any] | None = None,
    model_id: str | None = None,
    dataset: Mapping[str, Any] | None = None,
    metrics: Mapping[str, Any] | None = None,
    runtime_s: float | None = None,
    extra: Mapping[str, Any] | None = None,
    runs_dir: Path = RUNS_DIR,
) -> Path:
    """Write one run record as JSON and return its path.

    The file name is ``<UTC timestamp>_<name>.json`` so records sort chronologically
    and never overwrite each other.
    """
    stamp = datetime.now(timezone.utc)
    record = {
        "name": name,
        "timestamp_utc": stamp.isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "model_id": model_id,
        "dataset": dict(dataset or {}),
        "config": dict(config or {}),
        "metrics": dict(metrics or {}),
        "runtime_s": runtime_s,
        "environment": environment_info(),
        "extra": dict(extra or {}),
    }
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / f"{stamp.strftime('%Y%m%dT%H%M%SZ')}_{name}.json"
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return path


class Timer:
    """Context manager measuring wall-clock seconds in ``.elapsed``."""

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        self.elapsed = 0.0
        return self

    def __exit__(self, *exc: object) -> None:
        self.elapsed = time.perf_counter() - self._start
