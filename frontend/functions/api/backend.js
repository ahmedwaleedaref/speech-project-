// Cloudflare Pages Function at /api/backend: where the site finds the Colab backend (docs/deployment-plan.md D5).
// The quick-tunnel URL changes every time Colab restarts, so the notebook registers it here and the site reads it.
//
//   GET    /api/backend   → {url, updated_at}  (public, never cached)
//   POST   /api/backend   {url}  with Authorization: Bearer <REGISTER_SECRET>  → stores it (https only)
//   DELETE /api/backend   with the same header → clears it (the notebook calls this on shutdown)
//
// Bindings (wrangler.toml / dashboard): KV namespace BACKEND, secret REGISTER_SECRET.

const json = (body, status = 200) => new Response(JSON.stringify(body), {
  status, headers: { 'content-type': 'application/json', 'cache-control': 'no-store' },
});

async function authorized(request, env) {
  const got = (request.headers.get('authorization') || '').replace(/^Bearer\s+/i, '');
  const want = env.REGISTER_SECRET || '';
  if (!want || got.length !== want.length) return false;
  // Constant-time compare, so the secret can't be guessed one character at a time.
  const a = new TextEncoder().encode(got), b = new TextEncoder().encode(want);
  let diff = 0;
  for (let i = 0; i < a.length; i++) diff |= a[i] ^ b[i];
  return diff === 0;
}

export async function onRequestGet({ env }) {
  const v = await env.BACKEND.get('url', 'json');
  return json(v || { url: null, updated_at: null });
}

export async function onRequestPost({ request, env }) {
  if (!(await authorized(request, env))) return json({ detail: 'unauthorized' }, 401);
  let url;
  try { ({ url } = await request.json()); } catch { return json({ detail: 'body must be JSON {url}' }, 400); }
  if (!url) { await env.BACKEND.delete('url'); return json({ url: null }); }
  let u;
  try { u = new URL(url); } catch { return json({ detail: 'not a URL' }, 400); }
  if (u.protocol !== 'https:') return json({ detail: 'https only' }, 400);
  const clean = `${u.origin}${u.pathname}`.replace(/\/+$/, '');
  const v = { url: clean, updated_at: new Date().toISOString() };
  await env.BACKEND.put('url', JSON.stringify(v));
  return json(v);
}

export async function onRequestDelete({ request, env }) {
  if (!(await authorized(request, env))) return json({ detail: 'unauthorized' }, 401);
  await env.BACKEND.delete('url');
  return json({ url: null });
}
