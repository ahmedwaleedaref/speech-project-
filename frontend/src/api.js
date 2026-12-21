// Client for the asrx API agreed in docs/deployment-plan.md (D1–D11).
// The backend runs on Colab behind a tunnel whose URL changes on every restart, so the base URL is found at runtime:
//   1. ?api=<url> in the page address (testing),
//   2. GET /api/backend on this site (a Pages Function the Colab notebook updates, D5),
//   3. this site's own origin (single-link mode, where the server also serves the frontend, D6).

const clean = (u) => String(u || '').trim().replace(/\/+$/, '');

export class ApiError extends Error {
  constructor(status, detail) { super(detail || `HTTP ${status}`); this.status = status; this.detail = detail; }
}

export async function findBackend() {
  const q = new URLSearchParams(location.search).get('api');
  if (q) return clean(q);
  try {
    const r = await fetch('/api/backend', { cache: 'no-store' });
    if (r.ok && (r.headers.get('content-type') || '').includes('json')) {
      const j = await r.json();
      if (j && j.url) return clean(j.url);
    }
  } catch { /* no Pages Function here: fall through */ }
  return location.origin;
}

// The ngrok fallback answers browser requests with a warning page unless this header is sent (handoff §7).
const headersFor = (base) => (base.includes('ngrok') ? { 'ngrok-skip-browser-warning': '1' } : {});

async function detailOf(r) {
  try { const j = await r.json(); return typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail); } catch { return ''; }
}

export async function getHealth(base, timeoutMs = 8000) {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), timeoutMs);
  try {
    const r = await fetch(`${base}/health`, { cache: 'no-store', headers: headersFor(base), signal: ctl.signal });
    if (!r.ok) throw new ApiError(r.status, await detailOf(r));
    const j = await r.json();
    if (!j || j.status !== 'ok') throw new ApiError(502, 'unexpected health response');
    return j;
  } finally { clearTimeout(timer); }
}

export async function submit(base, file, language) {
  const fd = new FormData();
  fd.append('file', file, file.name);
  fd.append('language', language);
  fd.append('diarize', 'true');
  const r = await fetch(`${base}/v1/transcribe`, { method: 'POST', body: fd, headers: headersFor(base) });
  if (r.status !== 202 && !r.ok) throw new ApiError(r.status, await detailOf(r));
  return r.json();
}

export async function getJob(base, id) {
  const r = await fetch(`${base}/v1/jobs/${encodeURIComponent(id)}`, { cache: 'no-store', headers: headersFor(base) });
  if (!r.ok) throw new ApiError(r.status, await detailOf(r));
  return r.json();
}

// A job survives a reload or a dropped connection: it is kept here until it finishes (D11).
const KEY = 'onrecord.job';
export const savedJob = {
  get() { try { return JSON.parse(localStorage.getItem(KEY) || 'null'); } catch { return null; } },
  set(v) { try { localStorage.setItem(KEY, JSON.stringify(v)); } catch { /* private mode */ } },
  clear() { try { localStorage.removeItem(KEY); } catch { /* private mode */ } },
};
