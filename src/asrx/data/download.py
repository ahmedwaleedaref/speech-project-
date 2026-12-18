"""HTTP download with retries, exponential backoff and resume (the AMI server returns intermittent 503s)."""

from __future__ import annotations

import logging
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

log = logging.getLogger(__name__)

_USER_AGENT = "asrx-downloader/0.1"
_CHUNK = 1 << 20


def _total_size(headers) -> int | None:
    content_range = headers.get("Content-Range")
    if content_range and (m := re.search(r"/(\d+)$", content_range)):
        return int(m.group(1))
    length = headers.get("Content-Length")
    return int(length) if length else None


def download(url: str, dest: str | Path, expected_size: int | None = None,
             retries: int = 8, backoff_s: float = 2.0, timeout_s: float = 60.0) -> Path:
    """Download ``url`` to ``dest``, resuming a partial ``.part`` file and retrying on errors.

    Args:
        url: HTTPS URL.
        dest: Final file path; skipped if it already exists with the expected size.
        expected_size: If given, the final size must match exactly.
        retries: Attempts before giving up.
        backoff_s: First retry delay; doubles each attempt (capped at 60 s).

    Raises:
        RuntimeError: if the file cannot be fetched completely.
    """
    dest = Path(dest)
    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    delay, last_error = backoff_s, None
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT, "Range": f"bytes={have}-"})
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                if resp.status == 200 and have:  # server ignored the Range header: restart
                    have = 0
                total = _total_size(resp.headers)
                with part.open("ab" if have else "wb") as fh:
                    while chunk := resp.read(_CHUNK):
                        fh.write(chunk)
            size = part.stat().st_size
            target = expected_size or total
            if target is not None and size != target:
                raise RuntimeError(f"incomplete: {size} of {target} bytes")
            part.rename(dest)
            return dest
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and expected_size and part.exists() and part.stat().st_size == expected_size:
                part.rename(dest)
                return dest
            last_error = exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, RuntimeError, OSError) as exc:
            last_error = exc
        log.warning("download %s failed (attempt %d/%d): %s; retrying in %.0f s",
                    url, attempt, retries, last_error, delay)
        time.sleep(delay)
        delay = min(delay * 2, 60.0)
    raise RuntimeError(f"could not download {url} after {retries} attempts: {last_error}")
