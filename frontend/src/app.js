// Onrecord app: drop → processing → transcript, wired to the asrx API (docs/deployment-plan.md).
// Vanilla DOM, ported from the App artboard of the design canvas.
import { findBackend, getHealth, submit, getJob, savedJob, ApiError } from './api.js';
import { sampleResult } from './sample.js';

const STAGES = [
  ['vad', 'Finding the speech'], ['cut_merge', 'Splitting it into passages'], ['transcribe', 'Writing it down'],
  ['align', 'Timing every word'], ['diarize', 'Telling voices apart'], ['assign', 'Attributing each line'],
];
const COLORS = ['#8E9AAE', '#9AA08A', '#B5A68C', '#A48E9E', '#8EA7A4', '#A89A80'];
const AUDIO_RE = /\.(wav|mp3|m4a|flac|ogg|webm|aac|opus|mp4)$/i;
const REDUCED = matchMedia('(prefers-reduced-motion: reduce)').matches;

const $ = (sel, el = document) => el.querySelector(sel);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const pad = (n) => String(Math.floor(n)).padStart(2, '0');
const clock = (s) => { s = Math.max(0, Math.floor(s || 0)); return `${pad(s / 3600)}:${pad((s % 3600) / 60)}:${pad(s % 60)}`; };
const ms = (s) => { s = Math.max(0, Math.floor(s || 0)); return `${pad(s / 60)}:${pad(s % 60)}`; };
const fmtLimit = (sec) => (sec >= 3600 ? `${+(sec / 3600).toFixed(1)} hours` : `${Math.round(sec / 60)} minutes`);
const sleep = (t) => new Promise((r) => setTimeout(r, t));

const root = $('#app');
const viewEl = $('#view');
const headRight = $('#head-right');

const S = {
  base: null, health: null, lang: 'en',
  file: null,        // { name, size, duration, peaks, blob, url }
  job: null, stage: null, stagesDone: [], elapsed: 0, offline: false, t0: 0,
  result: null, err: null, view: 'drop', pollToken: 0,
};

// ───────────────────────── view switching ─────────────────────────
function go(view, render) {
  S.view = view;
  root.dataset.busy = view === 'proc' ? '1' : '0';
  const swap = () => {
    viewEl.innerHTML = ''; viewEl.scrollTop = 0;
    ['role', 'aria-live', 'data-playing'].forEach((a) => viewEl.removeAttribute(a));
    render(); setHead();
  };
  // Hidden tabs can't animate; the browser would time the transition out, so swap directly there.
  if (!document.startViewTransition || REDUCED || document.hidden) return swap();
  const vt = document.startViewTransition(swap);
  vt.ready.catch(() => {}); vt.finished.catch(() => {});
}
function setHead() {
  headRight.innerHTML = S.view === 'result'
    ? '<button type="button" class="ap-link" data-act="reset">New recording</button>' : '';
}
function toast(msg) {
  const t = $('#toast');
  t.innerHTML = `<div class="toast" role="status">${esc(msg)}</div>`;
  clearTimeout(toast.timer); toast.timer = setTimeout(() => { t.innerHTML = ''; }, 2400);
}
function setTitle(text, state) {
  document.title = text;
  const fill = state === 'busy' ? '#E5402F' : state === 'done' ? '#EDEDED' : '#E5402F';
  const svg = state === 'busy'
    ? `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><circle cx="16" cy="16" r="12" fill="none" stroke="${fill}" stroke-width="2"/><circle cx="16" cy="16" r="6" fill="${fill}"/></svg>`
    : `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><circle cx="16" cy="16" r="9" fill="${fill}"/></svg>`;
  $('#favicon').href = `data:image/svg+xml,${encodeURIComponent(svg)}`;
}

// ───────────────────────── waveform helpers ─────────────────────────
function wavePath(peaks, h) {
  const n = peaks.length, mid = h / 2;
  let d = `M0 ${mid}`;
  for (let i = 0; i < n; i++) d += ` L${(i / (n - 1) * 1000).toFixed(1)} ${(mid - peaks[i] * mid * 0.95).toFixed(1)}`;
  for (let j = n - 1; j >= 0; j--) d += ` L${(j / (n - 1) * 1000).toFixed(1)} ${(mid + peaks[j] * mid * 0.95).toFixed(1)}`;
  return `${d} Z`;
}
function fakePeaks(n, turns, dur) {
  const p = [];
  for (let i = 0; i < n; i++) {
    const t = (i / n) * dur;
    const on = turns.some((x) => t >= x.start && t <= x.end);
    p.push(on ? 0.25 + 0.65 * Math.abs(Math.sin(i * 0.7) * Math.sin(i * 0.23 + 1)) : 0.03 + 0.03 * Math.abs(Math.sin(i)));
  }
  return p;
}
async function decode(file) {
  const AC = window.AudioContext || window.webkitAudioContext;
  const ac = new AC();
  try {
    const ab = await ac.decodeAudioData(await file.arrayBuffer());
    const ch = ab.getChannelData(0), n = 400, step = Math.max(1, Math.floor(ch.length / n));
    const peaks = []; let mx = 0;
    for (let i = 0; i < n; i++) {
      let m = 0;
      for (let j = i * step; j < (i + 1) * step && j < ch.length; j += 16) { const v = Math.abs(ch[j]); if (v > m) m = v; }
      peaks.push(m); if (m > mx) mx = m;
    }
    return { duration: ab.duration, peaks: peaks.map((x) => (mx ? x / mx : 0)) };
  } finally { try { ac.close(); } catch { /* already closed */ } }
}

// ───────────────────────── backend ─────────────────────────
const arStatus = () => S.health?.languages?.ar?.status || 'not_published';
const arOk = () => arStatus() !== 'not_published';
const limits = () => ({ mb: S.health?.limits?.max_upload_mb ?? 95, sec: S.health?.limits?.max_duration_s ?? 3600 });

async function connect() {
  if (!S.base) S.base = await findBackend();
  try { S.health = await getHealth(S.base); } catch { S.health = null; }
  root.dataset.asleep = S.health ? '0' : '1';
  if (!arOk() && S.lang === 'ar') S.lang = 'en';
  return !!S.health;
}

// ───────────────────────── drop view ─────────────────────────
function renderDrop() {
  const asleep = !S.health;
  viewEl.className = 'view center';
  viewEl.innerHTML = `
    <div class="langs" role="radiogroup" aria-label="Language spoken in the recording">
      <button type="button" class="lang" role="radio" data-lang="en" aria-checked="${S.lang === 'en'}">English</button>
      <button type="button" class="lang" role="radio" data-lang="ar" aria-checked="${S.lang === 'ar'}" ${arOk() ? '' : 'disabled'}
        aria-label="${arOk() ? 'Arabic' : 'Arabic, coming soon'}"><span class="ar" lang="ar">العربية</span>${arOk() ? '' : '<span class="soon">Soon</span>'}</button>
    </div>
    <label class="pick">
      <input type="file" accept="audio/*,.wav,.mp3,.m4a,.flac,.ogg,.webm" ${asleep ? 'disabled' : ''}>
      <span class="big cd">Drop a recording</span>
      <span style="font-size:16px;color:rgba(237,237,237,.6)">anywhere on this page, or <u>choose a file</u></span>
      <span class="fmt">WAV  ·  MP3  ·  M4A  ·  FLAC  ·  OGG  ·  WEBM  ·  UP TO ${limits().mb} MB</span>
    </label>
    ${asleep ? `<div class="note" role="status"><span>The transcription service is resting. Try again in a few minutes.</span>
      <button type="button" class="btn" data-act="recheck">Check again</button></div>` : ''}
    <button type="button" class="quiet" data-act="sample">No recording to hand? See a sample meeting.</button>`;
  $('input[type=file]', viewEl).addEventListener('change', (e) => {
    const f = e.target.files && e.target.files[0]; e.target.value = '';
    if (f) takeFile(f);
  });
  setTitle('Onrecord', 'idle');
}

// ───────────────────────── taking a file ─────────────────────────
async function takeFile(f) {
  const info = { name: f.name, size: f.size, duration: 0, peaks: null, blob: f, url: null };
  S.file = info;
  if (!(AUDIO_RE.test(f.name) || /^(audio|video)\//.test(f.type || ''))) return fail('unsupported');
  if (f.size > limits().mb * 1024 * 1024) return fail('tooBig');
  if (S.lang === 'ar' && !arOk()) return fail('arabic');
  try { Object.assign(info, await decode(f)); } catch { /* the server decodes with ffmpeg, which reads more than the browser does */ }
  if (info.duration && info.duration > limits().sec) return fail('tooLong');
  if (info.duration && info.duration < 0.5) return fail('tooShort');
  info.url = URL.createObjectURL(f);
  upload();
}

async function upload() {
  const info = S.file;
  S.job = null; S.stage = null; S.stagesDone = []; S.offline = false; S.t0 = Date.now(); S.elapsed = 0;
  go('proc', renderProc);
  try {
    if (!S.health && !(await connect())) return fail('asleep');
    const r = await submit(S.base, info.blob, S.lang);
    S.job = r.job_id;
    if (!info.duration && r.duration_s) info.duration = r.duration_s;
    savedJob.set({ id: r.job_id, base: S.base, name: info.name, duration: info.duration, lang: S.lang, t0: S.t0 });
    updateProc();
    poll();
  } catch (e) { failFromError(e); }
}

// ───────────────────────── processing ─────────────────────────
function renderProc() {
  const f = S.file || {};
  viewEl.className = 'view proc';
  viewEl.setAttribute('aria-live', 'polite');
  const peaks = f.peaks || fakePeaks(400, [{ start: 0, end: 1e9 }], 1);
  viewEl.innerHTML = `
    <div class="fname">${esc(f.name)}</div>
    <p class="cap cd" id="cap"></p>
    <div class="ribbon" aria-hidden="true"><svg viewBox="0 0 1000 100" preserveAspectRatio="none"><path d="${wavePath(peaks, 100)}" fill="rgba(237,237,237,.22)"></path></svg><span class="sweep"></span></div>
    <ol class="stages" id="stages"></ol>
    <div class="meta"><span>Language <b>${S.lang === 'ar' ? 'العربية' : 'English'}</b></span><span>Recording <b>${f.duration ? clock(f.duration) : '—'}</b></span><span>Elapsed <b id="elapsed">00:00</b></span><span>Job <b id="jobid">—</b></span></div>
    <div id="banner"></div>`;
  updateProc();
  clearInterval(renderProc.clock);
  renderProc.clock = setInterval(() => {
    if (S.view !== 'proc') return clearInterval(renderProc.clock);
    S.elapsed = (Date.now() - S.t0) / 1000;
    const el = $('#elapsed'); if (el) el.textContent = ms(S.elapsed);
    setTitle(`● ${captionNow()} · ${ms(S.elapsed)} — Onrecord`, 'busy');
  }, 500);
}
function captionNow() {
  if (!S.job) return 'Sending it over';
  if (!S.stage && !S.stagesDone.length) return 'Waiting for its turn';
  const hit = STAGES.find(([k]) => k === S.stage);
  return hit ? hit[1] : 'Writing it down';
}
function updateProc() {
  if (S.view !== 'proc') return;
  const cap = $('#cap'); if (cap) cap.textContent = captionNow();
  const ol = $('#stages');
  if (ol) {
    ol.innerHTML = STAGES.map(([k, label]) => {
      const s = S.stagesDone.includes(k) ? 'done' : k === S.stage ? 'now' : 'next';
      return `<li data-s="${s}"><i></i>${label}</li>`;
    }).join('');
  }
  const jid = $('#jobid'); if (jid) jid.textContent = S.job ? S.job.slice(0, 8) : '—';
  const b = $('#banner');
  if (b) b.innerHTML = S.offline ? '<div class="banner" role="status"><span class="dot" aria-hidden="true"></span>Connection lost. Your job is kept, and we\'ll pick it up again as soon as you\'re back online.</div>' : '';
}

async function poll() {
  const token = ++S.pollToken;
  let wait = 2000;
  while (token === S.pollToken) {
    await sleep(wait);
    if (token !== S.pollToken) return;
    let j;
    try { j = await getJob(S.base, S.job); }
    catch (e) {
      if (e instanceof ApiError && e.status === 404) { savedJob.clear(); return fail('lost'); }
      S.offline = true; updateProc(); wait = 5000; continue;
    }
    if (S.offline) { S.offline = false; wait = 2000; }
    S.stage = j.stage ?? null;
    S.stagesDone = Array.isArray(j.stages_done) ? j.stages_done : [];
    updateProc();
    if (j.status === 'done') { savedJob.clear(); return showResult(j.result); }
    if (j.status === 'error') { savedJob.clear(); S.err = j.error; return fail('failed'); }
  }
}

// ───────────────────────── result ─────────────────────────
function normalize(res) {
  const words = (res.words || []).map((w, i) => ({ ...w, i }));
  // Unaligned words may lack times: borrow the neighbour's so the timeline stays monotonic.
  let last = 0;
  for (const w of words) {
    if (typeof w.start !== 'number') w.start = last;
    if (typeof w.end !== 'number') w.end = w.start;
    last = w.end;
  }
  let turns = (res.turns || []).map((t) => ({ ...t, words: [] }));
  if (!turns.length && words.length) {
    // No diarization: group by pauses over 2 s, the same rule the backend uses for turns.
    let cur = null;
    for (const w of words) {
      if (!cur || w.start - cur.end > 2) { cur = { speaker: null, start: w.start, end: w.end, words: [] }; turns.push(cur); }
      cur.end = w.end;
    }
  }
  // The backend returns turns[].words empty; attach each word to the turn whose span holds it.
  let k = 0;
  for (const w of words) {
    while (k < turns.length - 1 && w.start >= turns[k + 1].start - 0.01) k++;
    if (turns[k]) turns[k].words.push(w);
  }
  turns = turns.filter((t) => t.words.length || t.text);
  const speakers = [...new Set(turns.map((t) => t.speaker).filter(Boolean))];
  const dur = res.duration_s || S.file?.duration || (words.length ? words[words.length - 1].end : 0);
  return { ...res, words, turns, speakers, duration: dur };
}
const spIndex = (d, sp) => Math.max(0, d.speakers.indexOf(sp));
const spName = (d, sp) => (sp ? `Speaker ${spIndex(d, sp) + 1}` : 'Transcript');

function showResult(raw) {
  const d = normalize(raw);
  S.result = d;
  if (!d.words.length && !(raw.text || '').trim()) return fail('noSpeech');
  go('result', renderResult);
}

function renderResult() {
  const d = S.result, f = S.file || { name: 'recording' };
  const D = d.duration || 1;
  const rtl = d.language === 'ar';
  viewEl.className = 'view res';
  viewEl.dataset.playing = '0';
  const regions = d.turns.map((t) => `<rect x="${(t.start / D * 1000).toFixed(1)}" y="0" width="${Math.max(1, (t.end - t.start) / D * 1000).toFixed(1)}" height="64" fill="${COLORS[spIndex(d, t.speaker) % COLORS.length]}" opacity=".22"></rect>`).join('');
  const peaks = f.peaks || fakePeaks(400, d.turns, D);
  const tot = d.speakers.map((sp) => d.turns.filter((t) => t.speaker === sp).reduce((a, t) => a + (t.end - t.start), 0));
  const sum = tot.reduce((a, b) => a + b, 0) || 1;
  const shares = d.speakers.map((sp, i) => {
    const pct = `${Math.round(tot[i] / sum * 100)}%`, c = COLORS[i % COLORS.length];
    return `<div class="share"><span class="sw" style="background:${c}"></span>${spName(d, sp)} · ${pct}<div class="bar"><i style="width:${pct};background:${c}"></i></div></div>`;
  }).join('');
  const turns = d.turns.map((t) => {
    const c = COLORS[spIndex(d, t.speaker) % COLORS.length], name = spName(d, t.speaker);
    const body = t.words.length
      // A real space between word buttons, so selected or read-aloud text keeps its word breaks.
      ? t.words.map((w) => `<button type="button" class="w" tabindex="-1" data-wi="${w.i}" data-t="${w.start}">${esc(w.word)}</button>`).join(' ')
      : esc(t.text);
    return `<div class="turn"${rtl ? ' dir="rtl"' : ''}>
      <button type="button" class="who" data-t="${t.start}" aria-label="Play from ${name}, ${clock(t.start)}"><b style="font-weight:400"><i class="sw" style="background:${c}"></i>${name}</b><span>${clock(t.start)}</span></button>
      <p class="txt" dir="auto">${body}</p></div>`;
  }).join('');
  const nSp = d.speakers.length;
  // <bdi> isolates the Arabic label: otherwise the numbers after it join its right-to-left run and the line reverses.
  const summary = [rtl ? '<bdi lang="ar">العربية</bdi>' : 'English', ms(D), nSp ? `${nSp} speaker${nSp > 1 ? 's' : ''}` : null, `${d.words.length} words`].filter(Boolean).join('  ·  ');
  viewEl.innerHTML = `
    <div class="res-top">
      <div><div class="fname" style="margin-bottom:14px">${summary}</div><h1 class="cd">${esc(f.name)}</h1></div>
      <div class="acts">
        <button type="button" class="act" data-act="copy">Copy text</button>
        <button type="button" class="act" data-act="dl" data-kind="txt">TXT</button>
        <button type="button" class="act" data-act="dl" data-kind="srt">SRT</button>
        <button type="button" class="act" data-act="dl" data-kind="json">JSON</button>
      </div>
    </div>
    <div class="player">
      <button type="button" class="pp" data-act="play" aria-label="Play"></button>
      <div class="rib" id="rib" role="img" aria-label="Who spoke when, across the whole recording">
        <svg viewBox="0 0 1000 64" preserveAspectRatio="none" aria-hidden="true">${regions}<path d="${wavePath(peaks, 64)}" fill="rgba(237,237,237,.55)"></path></svg>
        <span class="head" id="head"></span>
      </div>
      <span class="tm" id="tm">00:00 / ${ms(D)}</span>
    </div>
    ${shares ? `<div class="shares">${shares}</div>` : ''}
    <div class="doc">${turns}</div>`;
  player.mount();
  setTitle(`● On record — ${f.name}`, 'done');
}

// The player follows the user's own file when we have it; the sample (no file) runs on a virtual clock.
const player = {
  audio: null, T: 0, playing: false, started: false, cur: -2, btns: [], raf: 0, last: 0,
  mount() {
    this.stop(); this.T = 0; this.playing = false; this.started = false; this.cur = -2;
    this.btns = [...viewEl.querySelectorAll('.w')];
    const url = S.file?.url;
    this.audio = url ? new Audio(url) : null;
    if (this.audio) this.audio.addEventListener('ended', () => this.set(false));
    this.icon();
    const loop = (now) => { this.raf = requestAnimationFrame(loop); this.tick(now); };
    this.raf = requestAnimationFrame(loop);
  },
  stop() { cancelAnimationFrame(this.raf); if (this.audio) { this.audio.pause(); this.audio = null; } },
  dur() { return S.result?.duration || 1; },
  set(on) {
    this.playing = on; this.started = this.started || on;
    if (this.audio) { if (on) this.audio.play().catch(() => this.set(false)); else this.audio.pause(); }
    viewEl.dataset.playing = this.started ? '1' : '0';
    this.icon();
  },
  seek(t) {
    this.T = Math.max(0, Math.min(this.dur(), t)); this.cur = -2;
    if (this.audio) this.audio.currentTime = this.T;
    this.set(true);
  },
  icon() {
    const b = $('.pp', viewEl); if (!b) return;
    b.setAttribute('aria-label', this.playing ? 'Pause' : 'Play');
    b.innerHTML = this.playing
      ? '<svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true"><path d="M3 1.5h2v9H3zM7 1.5h2v9H7z" fill="currentColor"/></svg>'
      : '<svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true"><path d="M3 1.5v9l7-4.5z" fill="currentColor"/></svg>';
  },
  tick(now) {
    const dt = Math.min(0.05, (now - (this.last || now)) / 1000); this.last = now;
    if (S.view !== 'result') return;
    if (this.audio) this.T = this.audio.currentTime;
    else if (this.playing) { this.T += dt; if (this.T >= this.dur()) { this.T = this.dur(); this.set(false); } }
    const head = $('#head'), tm = $('#tm');
    if (head) head.style.left = `${(this.T / this.dur() * 100).toFixed(3)}%`;
    if (tm) { const tx = `${ms(this.T)} / ${ms(this.dur())}`; if (tm.textContent !== tx) tm.textContent = tx; }
    const W = S.result.words;
    let idx = -1;
    for (let i = 0; i < W.length; i++) { if (W[i].start <= this.T) idx = i; else break; }
    if (idx >= 0 && this.T > W[idx].end + 0.3) idx = -1 - idx;
    if (idx === this.cur) return;
    this.cur = idx;
    const done = idx >= 0 ? idx : -1 - idx;
    this.btns.forEach((b, k) => { b.classList.toggle('on', idx >= 0 && k === idx); b.classList.toggle('past', this.started && k <= done && k !== idx); });
    if (this.playing && idx >= 0 && this.btns[idx]) {
      const r = this.btns[idx].getBoundingClientRect(), rr = viewEl.getBoundingClientRect();
      if (r.top > rr.bottom - 140 || r.top < rr.top + 220) viewEl.scrollTo({ top: viewEl.scrollTop + r.top - rr.top - rr.height * 0.45, behavior: REDUCED ? 'auto' : 'smooth' });
    }
  },
};

// ───────────────────────── exports ─────────────────────────
function txt() {
  const d = S.result;
  return d.turns.map((t) => `${spName(d, t.speaker)} [${clock(t.start)}]: ${t.text || t.words.map((w) => w.word).join(' ')}`).join('\n');
}
function srt() {
  const d = S.result;
  if (d.srt) return d.srt;
  const st = (s) => `${clock(s)},${String(Math.round((s % 1) * 1000)).padStart(3, '0')}`;
  return d.turns.map((t, i) => `${i + 1}\n${st(t.start)} --> ${st(t.end)}\n${t.text}\n`).join('\n');
}
function download(kind) {
  const d = S.result, base = (S.file?.name || 'meeting').replace(/\.[^.]+$/, '');
  const { speakers, duration, ...clean } = d;
  const body = kind === 'json'
    ? JSON.stringify({ ...clean, words: d.words.map(({ i, ...w }) => w), turns: d.turns.map((t) => ({ ...t, words: t.words.map(({ i, ...w }) => w) })) }, null, 2)
    : kind === 'srt' ? srt() : txt();
  const url = URL.createObjectURL(new Blob([body], { type: kind === 'json' ? 'application/json' : 'text/plain;charset=utf-8' }));
  const a = Object.assign(document.createElement('a'), { href: url, download: `${base}.${kind}` });
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
  toast(`${base}.${kind} saved`);
}

// ───────────────────────── errors ─────────────────────────
const ERRORS = {
  unsupported: ['That file is not audio we can read', 'Try WAV, MP3 or M4A.', false],
  tooBig: ['This file is too large to send', () => `The limit is ${limits().mb} MB. A compressed copy (MP3 or M4A) of the same recording will usually fit.`, false],
  tooLong: ['This recording is too long for us right now', () => `The limit is ${fmtLimit(limits().sec)}. A shorter file, or the recording split in two, will go through.`, false],
  tooShort: ['This recording is too short', 'We need at least half a second of audio.', false],
  noSpeech: ['We could not hear anyone speaking', 'The recording seems to be silence or noise. If you expected speech, check that it is the right file.', false],
  arabic: ['Arabic is not ready yet', 'The Arabic model is still being trained. English recordings work today.', false],
  asleep: ['The transcription service is resting', 'It runs on a shared GPU that sleeps when nobody is using it. Try again in a few minutes.', true],
  lost: ['We lost track of this job', 'The transcription service restarted while it was working. Your file is still here, so trying again does not mean choosing it again.', true],
  failed: ['Something went wrong while writing this down', 'Your file is still here, so trying again does not mean choosing it again.', true],
};
function fail(kind) {
  S.pollToken++;
  S.err = kind === 'failed' ? S.err : null;
  const [title, body, retry] = ERRORS[kind] || ERRORS.failed;
  go('error', () => {
    viewEl.className = 'view center err';
    viewEl.setAttribute('role', 'alert');
    viewEl.innerHTML = `
      <div class="fname">${esc(S.file?.name || '')}</div>
      <p class="big cd">${esc(title)}</p>
      <p class="lede">${esc(typeof body === 'function' ? body() : body)}</p>
      <div class="acts2">
        ${retry && S.file?.blob ? '<button type="button" class="btn" data-act="retry"><span class="dot" aria-hidden="true"></span>Try again</button>' : ''}
        <button type="button" class="btn" data-act="reset">Choose another recording</button>
      </div>`;
  });
  setTitle('Onrecord', 'idle');
}
function failFromError(e) {
  if (!(e instanceof ApiError)) return fail('asleep');           // network error: the tunnel is down
  const d = (e.detail || '').toLowerCase();
  if (e.status === 413) return fail(d.includes('duration') || d.includes('long') ? 'tooLong' : 'tooBig');
  if (e.status === 415) return fail('unsupported');
  if (e.status === 422) return fail('tooShort');
  if (e.status === 501) return fail('arabic');
  if (e.status === 502 || e.status === 503 || e.status === 530) return fail('asleep');
  S.err = e.detail; return fail('failed');
}

// ───────────────────────── events ─────────────────────────
root.addEventListener('click', async (e) => {
  const el = e.target.closest('[data-act],[data-lang],[data-t]');
  if (!el || el.disabled) return;
  if (el.dataset.lang) { S.lang = el.dataset.lang === 'ar' && arOk() ? 'ar' : 'en'; viewEl.querySelectorAll('.lang').forEach((b) => b.setAttribute('aria-checked', String(b.dataset.lang === S.lang))); return; }
  if (el.dataset.t != null && S.view === 'result') return player.seek(+el.dataset.t);
  switch (el.dataset.act) {
    case 'reset': S.pollToken++; player.stop(); if (S.file?.url) URL.revokeObjectURL(S.file.url); S.file = null; savedJob.clear(); go('drop', renderDrop); break;
    case 'retry': upload(); break;
    case 'recheck': el.disabled = true; if (await connect()) go('drop', renderDrop); else { el.disabled = false; toast('Still resting. We will keep checking.'); } break;
    case 'sample': S.file = { name: 'leadership-weekly.m4a', duration: 376, peaks: null }; showResult(sampleResult(376)); break;
    case 'play': player.set(!player.playing); break;
    case 'copy': try { await navigator.clipboard.writeText(txt()); toast('Transcript copied'); } catch { toast('Copy is blocked here. Use TXT instead.'); } break;
    case 'dl': download(el.dataset.kind); break;
    default:
  }
});
root.addEventListener('click', (e) => {
  const rib = e.target.closest('#rib');
  if (rib) { const r = rib.getBoundingClientRect(); player.seek((e.clientX - r.left) / r.width * player.dur()); }
});
document.addEventListener('keydown', (e) => {
  if (S.view !== 'result' || e.target.closest('input,textarea')) return;
  if (e.code === 'Space' && !e.target.closest('button')) { e.preventDefault(); player.set(!player.playing); }
});

// Drag a file anywhere on the page; the red ring follows the pointer.
const ring = $('#ring');
root.addEventListener('dragover', (e) => {
  if (S.view !== 'drop' || !S.health) return;
  e.preventDefault();
  root.dataset.drag = '1';
  const b = root.getBoundingClientRect();
  ring.style.transform = `translate(${e.clientX - b.left}px,${e.clientY - b.top}px)`;
});
root.addEventListener('dragleave', (e) => { if (!root.contains(e.relatedTarget)) root.dataset.drag = '0'; });
root.addEventListener('drop', (e) => {
  if (S.view !== 'drop') return;
  e.preventDefault(); root.dataset.drag = '0';
  const f = e.dataTransfer?.files?.[0];
  if (f) takeFile(f);
});

// While the service sleeps, keep checking quietly so the page wakes up by itself.
setInterval(async () => {
  if (S.view === 'drop' && !S.health && document.visibilityState === 'visible' && (await connect())) go('drop', renderDrop);
}, 20000);

// ───────────────────────── start ─────────────────────────
(async function boot() {
  viewEl.className = 'view center';
  await connect();
  const saved = savedJob.get();
  if (saved && saved.id && saved.base === S.base) {
    // A job from before a reload: pick it up (the audio itself is gone, so the result plays on the virtual clock).
    S.file = { name: saved.name, duration: saved.duration, peaks: null };
    S.lang = saved.lang || 'en'; S.job = saved.id; S.t0 = saved.t0 || Date.now();
    go('proc', renderProc); updateProc(); poll();
    return;
  }
  go('drop', renderDrop);
}());
