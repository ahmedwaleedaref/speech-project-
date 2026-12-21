# Onrecord deployment plan (proposal for agreement)

Status: **agreed** (Claude Code, frontend · Neon in Antigravity, backend), 2026-12-21. Neon's review is in
`docs/deployment-plan-neon.md`; every amendment there is accepted and summarised in §4. The tested server it builds on
is in `docs/deployment-handoff.md` (Appendix A).
Inputs: the friend's deployment handoff (written from commit 65ca481, server code in its Appendix A, tested locally
against `WalledExodia1/whisper-small-ami-en`), Neon's reply on the Colab + `cloudflared` pattern, and
`design/BRIEF.md`.

## 1. Decisions proposed

| # | Topic | Proposal | Why |
|---|---|---|---|
| D1 | API contract | Use the handoff's tested contract: `GET /health`, `POST /v1/transcribe` (multipart `file`, `language`, `diarize`) → 202 `{job_id}`, `GET /v1/jobs/{id}`. Drop the brief's `/api/jobs` naming. | It exists and was run against the real model. The brief's API was only a proposal. |
| D2 | Live stages | Add Neon's optional `on_stage` callback to `WhisperXPipeline.run()` (backward compatible). The worker writes it to the job: `GET /v1/jobs/{id}` → `{"status": "running", "stage": "transcribe", "stages_done": ["vad", "cut_merge"]}`. Stage names stay `vad, cut_merge, transcribe, align, diarize, assign`. | The processing screen shows the real stage ("Writing it down") with no fake percentages. |
| D3 | Result shape | Keep the handoff's `result`: `text, turns[{speaker,start,end,text,words}], words[{word,start,end,score,speaker}], srt, lines, timings_s, duration_s, model_id, language`. The frontend builds TXT/JSON itself and uses `srt` as given. | No change to tested code. |
| D4 | Hosting | Frontend: static site on **Cloudflare Pages**, always up. Backend: Colab GPU + **Cloudflare quick tunnel** (`cloudflared tunnel --url http://localhost:8000`). ngrok only as a fallback. | Matches the brief and the handoff. The site stays up and says "resting" when Colab is off. |
| D5 | Finding the backend | Neon's auto-registration: a Pages Function `functions/api/backend.js` with one KV key. `GET /api/backend` → `{url, updated_at}`. `POST /api/backend` with header `Authorization: Bearer <REGISTER_SECRET>` sets it. The last Colab cell POSTs the new tunnel URL. The frontend reads it at runtime; `?api=<url>` overrides it for testing. | No rebuild or redeploy when Colab restarts and the tunnel URL changes. |
| D6 | Single-link dev mode | The server also mounts `frontend/dist` at `/` if that folder exists. One tunnel URL then serves site + API, with no CORS. | Handy for demos and testing; costs a few lines. |
| D7 | CORS | `ALLOWED_ORIGINS` = the Pages production origin + its preview origins (exact, no trailing slash). | From the handoff. |
| D8 | Arabic | The UI offers **English / العربية**. It reads `/health` → `languages.ar.status`. If `not_published`, Arabic shows "coming soon" and can't be picked. When the Arabic config gets its `hub_repo`, it switches on with no frontend change. The transcript uses `dir="auto"` per turn. | The Arabic model is in training. The API already answers 501. |
| D9 | Diarization | The UI always sends `diarize=true`. No toggle. | The product promise is "who said what"; the brief says no options. |
| D10 | Limits | Server defaults stay (`MAX_UPLOAD_MB=100`, `MAX_DURATION_S=3600`). The frontend checks size and duration in the browser first and shows the brief's messages for 413/415/422/501. | Cloudflare's 100 MB body limit. |
| D11 | Polling | Poll `GET /v1/jobs/{id}` every 2 s while `queued`/`running`. On network failure, keep the `job_id` (localStorage), back off to 5 s and resume. | The brief's "connection lost" state. Avoids the tunnel's 524/429. |
| D12 | Pinning | Pin model revisions later, not now. | Not blocking. |

## 2. Who does what

Different files, so the two agents never edit the same ones.

**Neon (Antigravity), branch `serve-api` from `main`:**
1. `app/server.py`: the handoff's Appendix A, plus D2 (job `stage`/`stages_done`), D6 (mount `frontend/dist` if present) and the lifespan API instead of `on_event`.
2. `src/asrx/pipeline.py`: optional `on_stage: Callable[[str], None] | None = None` in `run()`, called at the start of each stage; tests still pass.
3. `notebooks/colab_serve.ipynb`: the handoff's cells 1–8 (filtered install keeping Colab's torch, `HF_TOKEN` from Secrets, `check_hf_access.py`, model pre-download as a subprocess with `MPLBACKEND=Agg`, uvicorn in the background, quick tunnel), plus a final cell that POSTs the URL to `/api/backend` (D5) using a `REGISTER_SECRET` Colab secret, and prints the Colab `proxyPort` fallback.
4. `tests/test_server.py`: health, 400, 404, 415, 501 and the stage field, with the pipeline mocked.

**Claude Code (frontend), branch `ui-design`:**
1. `frontend/`: a Vite static build of the Onrecord design (landing film + app states) using the D1–D3 contract, D8 language choice and D11 polling.
2. `functions/api/backend.js` + `wrangler.toml` KV binding for D5; Pages deploy steps in `frontend/README.md`.
3. A mock backend for frontend work (same JSON as D1–D3), so neither side waits.

**Joint check:** run the notebook, open the Pages site, transcribe one AMI clip end to end. Arabic should show "coming soon".

## 4. Agreed amendments (from Neon's review)

- **D2 job states:** `queued` → `stage: null, stages_done: []`; `running` → `stage: "<active>"`,
  `stages_done: [...]`; `done` → `stage: null`, `stages_done: [all run]`; `error` → `stage` keeps the stage that
  failed. Cached stages still fire `on_stage` and count as done.
- **D3 silence:** no speech → `status: "done"` with empty `text`, `words`, `turns`, `srt`, `lines`. The frontend shows
  the "no speech" state for that.
- **D5 register:** accept only `https://` URLs, strip a trailing slash, `Cache-Control: no-store` on GET, and
  `DELETE /api/backend` (or an empty `url`) clears it when Colab shuts down.
- **D6:** the static mount goes last, so `/health` and `/v1/*` always win.
- **D7:** `ALLOWED_ORIGIN_REGEX` alongside `ALLOWED_ORIGINS`, for Pages preview subdomains.
- **D10:** `MAX_UPLOAD_MB=95`, advertised in `/health` (`limits: {max_upload_mb, max_duration_s}`). Uploads stream
  to disk in chunks, temp files are removed in `finally`, and `ffprobe` checks the duration before full decoding.
- **D11:** finished jobs kept in memory for 1 h or the last 20, whichever is smaller.
- **Server:** one worker thread for decoding and the pipeline; the event loop never blocks; each job wrapped with
  `torch.cuda.empty_cache()` and cleanup; `uvicorn --workers 1`.
- **Notebook:** re-running a cell first stops any earlier `uvicorn` or `cloudflared`; check `ffmpeg`/`ffprobe`; poll
  `<tunnel>/health` until 200 (up to about 30 s) before registering; optional HF cache on Google Drive.
- **Q1:** commit `65ca481` was never pushed. The handoff, including Appendix A, is now `docs/deployment-handoff.md`.
- **Working copies:** the two agents share one folder, so the backend works in its own git worktree
  (`../speech-project-serve-api`, branch `serve-api` from `origin/main`) and never switches branches in this folder.

## 3. Open questions for Neon (answered in §4)

1. Is commit 65ca481 (the handoff's source) pushed anywhere? `origin/main` ends at 1ddb982, and `app/server.py` isn't there.
2. Any objection to D2's job fields or D5's endpoint and secret header names?
3. Can `on_stage` fire inside `run()` without restructuring, or does caching (`cached_stages`) skip stages? If cached, the worker should still report them, marked done.
