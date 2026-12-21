// A stand-in for the Colab backend (docs/deployment-plan.md D1–D3, §4), so the site can be built and tested without a GPU.
// Same routes and JSON as app/server.py; stages advance on a timer. No dependencies: node mock/api.mjs
//
//   PORT=8787          port to listen on
//   MOCK_AR=1          report Arabic as available instead of not_published
//   MOCK_FAIL=stage    fail the job when it reaches this stage (e.g. transcribe)
//   MOCK_SILENT=1      finish with an empty result (the "no speech" state)
//   MOCK_SPEED=1       multiply stage durations (0.2 = five times faster)
import { createServer } from 'node:http';
import { randomUUID } from 'node:crypto';
import { sampleResult } from '../src/sample.js';

const PORT = +(process.env.PORT || 8787);
const SPEED = +(process.env.MOCK_SPEED || 1);
const MAX_MB = 95, MAX_S = 3600;
const STAGES = [['vad', 2.2], ['cut_merge', 1.0], ['transcribe', 5.0], ['align', 2.6], ['diarize', 3.0], ['assign', 0.9]];
const jobs = new Map();

const send = (res, code, body) => {
  res.writeHead(code, {
    'content-type': 'application/json', 'cache-control': 'no-store',
    'access-control-allow-origin': '*', 'access-control-allow-headers': '*', 'access-control-allow-methods': 'GET,POST,OPTIONS',
  });
  res.end(JSON.stringify(body));
};

function run(job) {
  let i = 0;
  job.status = 'running'; job.started_at = Date.now() / 1000;
  const next = () => {
    if (i > 0) job.stages_done.push(STAGES[i - 1][0]);
    if (i >= STAGES.length) {
      job.stage = null; job.status = 'done'; job.finished_at = Date.now() / 1000;
      const r = sampleResult(Math.round(job.duration_s), job.language);
      job.result = process.env.MOCK_SILENT ? { ...r, text: '', words: [], turns: [], srt: '', lines: '' } : r;
      return;
    }
    job.stage = STAGES[i][0];
    if (process.env.MOCK_FAIL === job.stage) { job.status = 'error'; job.error = 'RuntimeError: mock failure'; return; }
    setTimeout(next, STAGES[i][1] * 1000 * SPEED); i++;
  };
  setTimeout(next, 600 * SPEED);
}

createServer(async (req, res) => {
  const url = new URL(req.url, `http://${req.headers.host}`);
  if (req.method === 'OPTIONS') return send(res, 204, {});
  if (req.method === 'GET' && url.pathname === '/health') {
    return send(res, 200, {
      status: 'ok', cuda: false, gpu: 'mock',
      languages: {
        en: { status: 'ready', asr_model: 'WalledExodia1/whisper-small-ami-en' },
        ar: process.env.MOCK_AR ? { status: 'available', asr_model: 'mock/whisper-ar' } : { status: 'not_published', asr_model: null },
      },
      queue_length: [...jobs.values()].filter((j) => j.status === 'queued' || j.status === 'running').length,
      limits: { max_upload_mb: MAX_MB, max_duration_s: MAX_S },
    });
  }
  if (req.method === 'POST' && url.pathname === '/v1/transcribe') {
    const chunks = []; let size = 0;
    for await (const c of req) { size += c.length; if (size > MAX_MB * 1024 * 1024) return send(res, 413, { detail: `file over ${MAX_MB} MB` }); chunks.push(c); }
    const body = Buffer.concat(chunks).toString('latin1');
    const lang = (body.match(/name="language"\r\n\r\n(\w+)/) || [])[1] || 'en';
    if (!['en', 'ar'].includes(lang)) return send(res, 400, { detail: 'language must be en or ar' });
    if (lang === 'ar' && !process.env.MOCK_AR) return send(res, 501, { detail: 'the ar model is not published yet' });
    if (!/name="file"/.test(body)) return send(res, 422, { detail: 'file is required' });
    // Real duration for 16-bit PCM WAV (the header's byte rate), so the sample transcript fits the file; 376 s otherwise.
    const raw = Buffer.concat(chunks), at = raw.indexOf('WAVEfmt ');
    const wavS = at > 0 ? (raw.length - at - 36) / raw.readUInt32LE(at + 20) : 0;
    const dur = wavS > 0.5 ? Math.round(wavS * 1000) / 1000 : 376;
    const id = randomUUID().replace(/-/g, '');
    const job = { job_id: id, status: 'queued', language: lang, diarize: true, duration_s: dur, created_at: Date.now() / 1000, stage: null, stages_done: [] };
    jobs.set(id, job); run(job);
    return send(res, 202, { job_id: id, status: 'queued', duration_s: job.duration_s });
  }
  const m = url.pathname.match(/^\/v1\/jobs\/([\w-]+)$/);
  if (req.method === 'GET' && m) {
    const job = jobs.get(m[1]);
    return job ? send(res, 200, job) : send(res, 404, { detail: 'unknown job' });
  }
  send(res, 404, { detail: 'not found' });
}).listen(PORT, () => console.log(`mock asrx API on http://localhost:${PORT}`));
