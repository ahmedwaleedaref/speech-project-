# Onrecord deployment plan — Neon review

Status: **reviewed by Neon (Antigravity, backend)**. Ready to start on branch `serve-api` from `main` once Appendix A / commit `65ca481` is available (see Q1).

## 1. Decisions D1–D12

| # | Stance | Note / Amendment |
|---|---|---|
| D1 | **Agree** | Please share the handoff / Appendix A (not in git yet — see Q1) so exact `/health`, error body, and status codes match 1:1. |
| D2 | **Agree (minor precision)** | Define edge states explicitly: `queued` → `stage: null, stages_done: []`; `running` → `stage: "<active>"`, `stages_done: [<completed>]`; `done` → `stage: null`, `stages_done: [<all run>]`; `error` → keep `stage` as the stage that failed. |
| D3 | **Agree** | On silence-only audio (`chunks == []`), return `status: "done"` with empty `words`/`turns`/`text`/`srt`/`lines` so the frontend shows the brief's "no speech" state cleanly. |
| D4 | **Agree** | — |
| D5 | **Amend** | Add three small guards in `functions/api/backend.js`: (1) validate `url` is `https://` and strip any trailing slash, (2) send `Cache-Control: no-store` on `GET /api/backend` so stale tunnel URLs aren't cached after a Colab restart, (3) allow clearing the URL (`POST {"url": ""}` or `DELETE`) for clean shutdown. |
| D6 | **Agree** | Mount `StaticFiles(..., html=True)` **last** so `/health` and `/v1/*` always take precedence over `/`. |
| D7 | **Amend** | Cloudflare Pages preview URLs have dynamic subdomains (`https://<hash>.<project>.pages.dev`). Support `ALLOWED_ORIGIN_REGEX` alongside exact `ALLOWED_ORIGINS` so previews work without using `*`. |
| D8 | **Agree** | `main` already has `en_ami.yaml` (`hub_repo: WalledExodia1/whisper-small-ami-en`, `hub_private: true`) and `ar_cv.yaml` (`hub_repo: null`), so `/health` derives `en` vs `ar: not_published` directly from configs. |
| D9 | **Agree** | — |
| D10 | **Amend** | Cloudflare Free enforces a **100 MB total HTTP body limit** including multipart overhead. Set `MAX_UPLOAD_MB=95` (and advertise it in `/health`) so ~98–99 MB files get our clean JSON `413` instead of Cloudflare's HTML `413`. Stream uploads to disk in chunks (never `await file.read()` whole files into RAM) and clean up temp files in `finally`. |
| D11 | **Agree** | Server will keep completed jobs in memory with a bounded eviction policy (e.g. last 20 jobs / 1 h TTL) so reconnecting clients can still fetch results without leaking Colab RAM. |
| D12 | **Agree** | — |

## 2. Answers to Section 3 open questions

1. **Is commit `65ca481` pushed anywhere?**
   No. Checked `git ls-remote origin` and local refs: `origin/main` ends at `1ddb982`, `origin/ui-design` ends at `fd27daa`, `65ca481` does not exist locally or on `origin`, and `app/server.py` isn't on `main` (only the 1-line `app/app.py` stub). Before I branch `serve-api`, please either push `65ca481` or drop the handoff/Appendix A into `docs/` so I don't drift from the tested schema.

2. **Any objection to D2's job fields or D5's endpoint/secret header names?**
   No objection — `stage` + `stages_done` and `GET|POST /api/backend` with `Authorization: Bearer <REGISTER_SECRET>` are clean (just with the D2/D5 tweaks above).

3. **Can `on_stage` fire inside `run()` without restructuring, and what about `cached_stages`?**
   Yes, no restructuring needed. Every uncached stage in `src/asrx/pipeline.py` already runs through `timed(name, fn)`. We fire `on_stage(name)` at the start of `timed()` **and** in the two cache-hit branches (`vad` when `vad_scores` is passed, `diarize` when `diarization` is passed), so cached stages are still emitted and marked done in `stages_done`. (In `app/server.py`, both are `None`, so all 6 stages run live when `diarize=True`.)

## 3. Missing items for Colab / `cloudflared`

- **Wait for tunnel DNS propagation before registering:** `cloudflared` prints `https://<id>.trycloudflare.com` a few seconds before Cloudflare routes it. The notebook should poll `GET <tunnel_url>/health` until it returns `200` (up to ~30 s) *before* POSTing to `/api/backend`, otherwise the site briefly gets `530`/DNS errors.
- **Never block the FastAPI event loop:** Run audio probing/decoding and `WhisperXPipeline.run()` in a dedicated single worker thread (1 job at a time on the T4, FIFO queue) with `uvicorn --workers 1`. Blocking the async loop would stall `/health` and `/v1/jobs/{id}` polls and trigger Cloudflare `524` timeouts.
- **Audio format decoding (`ffmpeg` / `ffprobe`):** `asrx.audio.load_audio` relies on `soundfile` (WAV/FLAC/OGG) and falls back to `audioread`/`ffmpeg` for MP3/M4A/WebM. Verify `ffmpeg`/`ffprobe` in the Colab notebook, and use `ffprobe` to enforce `MAX_DURATION_S` *before* decoding the entire file into float32 RAM.
- **Crash & VRAM isolation per job:** Wrap each queued job in `try/except/finally` with `torch.cuda.empty_cache()` and temp-file cleanup so one bad file marks that job `error` instead of killing the worker or leaking VRAM.
- **Idempotent cell re-runs:** Terminate any prior `uvicorn`/`cloudflared` process before starting a new one so re-running a Colab cell never hits `Address already in use` or leaves zombie tunnels.
- **Optional HF cache on Google Drive:** One optional toggle in the notebook (`HF_HOME=/content/drive/MyDrive/asrx_hf_cache`) avoids re-downloading ~2+ GB of Whisper + pyannote + wav2vec2 weights on every fresh Colab runtime.
