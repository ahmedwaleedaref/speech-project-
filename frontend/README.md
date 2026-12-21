# Onrecord web

The site for the asrx transcription pipeline: a cinematic landing page (`/`) and the app (`/app.html`) where a
recording is dropped, processed on the Colab GPU and returned as a speaker-attributed transcript.
Plain HTML, CSS and JavaScript built with Vite. The API contract is in `../docs/deployment-plan.md`.

## Run it locally

```
npm install
npm run mock      # fake backend on :8787 (no GPU needed)
npm run dev       # site on http://localhost:5173, /health and /v1 proxied to the mock
```

Mock switches (environment variables): `MOCK_AR=1` turns Arabic on, `MOCK_FAIL=transcribe` fails at that stage,
`MOCK_SILENT=1` returns an empty transcript, `MOCK_SPEED=0.3` runs the stages faster.

To point the page at any backend, add `?api=<url>` to the address, e.g.
`http://localhost:5173/app.html?api=https://something.trycloudflare.com`.

## How the page finds the backend

1. `?api=<url>` in the address (testing).
2. `GET /api/backend` on this site, a Pages Function the Colab notebook updates with its tunnel URL.
3. The page's own origin, for single-link mode, where the Colab server also serves `dist/`.

## Deploy to Cloudflare Pages (once)

```
npx wrangler login
npx wrangler kv namespace create BACKEND        # paste the id into wrangler.toml
npx wrangler pages project create onrecord
npx wrangler pages secret put REGISTER_SECRET --project-name onrecord
npm run deploy
```

Store the same `REGISTER_SECRET` in Colab Secrets. The notebook sends
`POST https://<site>/api/backend` with `Authorization: Bearer <secret>` and `{"url": "<tunnel>"}` once the tunnel
answers `/health`, and `DELETE` when it shuts down. Add the Pages domain to the server's `ALLOWED_ORIGINS`
(and `ALLOWED_ORIGIN_REGEX` for preview deployments).

## Arabic

The language switch reads `/health` → `languages.ar.status`. The backend serves Arabic
(`WalledExodia1/whisper-small-sada-ar`), so it reports `available`/`ready` and Arabic can be chosen; Arabic transcripts
render right to left. If a backend ever reports `not_published`, Arabic shows "Soon" and can't be chosen.
