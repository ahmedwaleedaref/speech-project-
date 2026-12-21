// Onrecord landing: scroll-driven film, dots, subtitles. Ported from the design canvas (Main.dc.html).
// RING, MOTION, HALF, GW, GH come from /media/data.js (loaded before this module).
/* global RING, MOTION, HALF, GW, GH */
class Mini {
  constructor(root) { this.root = root; this.props = {}; this.state = {}; }
  setState(patch) {
    this.state = Object.assign({}, this.state, patch);
    this.root.setAttribute('data-still', this.isStill() ? '1' : '0');
  }
}

function cnClamp(x, a, b) { return x < a ? a : (x > b ? b : x); }
function cnSmooth(a, b, x) { var t = cnClamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); }

var CN_VS = [
  'precision highp float;',
  'attribute vec2 aGrid; attribute float aLum; attribute vec2 aSeed; attribute float aLane;',
  'uniform vec2 uRes; uniform vec4 uRect; uniform float uCell; uniform float uT;',
  'uniform float uA; uniform float uB; uniform float uC; uniform float uD; uniform float uE; uniform float uDpr;',
  'uniform vec3 uMouse; uniform vec4 uW0; uniform vec4 uW1; uniform vec4 uW2; uniform vec4 uW3; uniform vec3 uLines; uniform vec2 uLineX; uniform float uG;',
  'varying float vA; varying float vSize;',
  'vec2 wave(vec4 w, vec2 p, inout float sz, inout float glow){',
  '  float age = uT - w.z;',
  '  if (w.w <= 0.0 || age < 0.0 || age > 4.0) return vec2(0.0);',
  '  vec2 dv = p - w.xy; float dd = length(dv); float z = (dd - age*640.0)/68.0;',
  '  float k = exp(-z*z)*exp(-age*0.85)*w.w; sz *= 1.0 + k*0.9; glow += k;',
  '  return dv/max(dd, 1.0)*k*26.0; }',
  'float envWave(float u, float t){',
  '  float a = sin(u*17.0 - t*0.9)*0.5 + 0.5; float b = sin(u*41.0 + 1.7 - t*1.6)*0.5 + 0.5; float c = sin(u*5.3 + t*0.35)*0.5 + 0.5;',
  '  float bursts = smoothstep(0.15, 0.85, c); float edge = smoothstep(0.0, 0.08, u)*(1.0 - smoothstep(0.92, 1.0, u));',
  '  return edge*(0.1 + 0.9*bursts*(0.35 + 0.65*a*b)); }',
  'float laneAct(float lane, float u, float t){',
  '  float x = u*6.0 + t*0.18; float k = floor(x); float f = fract(x);',
  '  float spk = mod(k*2.0 + floor(k/3.0), 3.0); float on = 1.0 - step(0.5, abs(spk - lane));',
  '  return on*smoothstep(0.0, 0.14, f)*(1.0 - smoothstep(0.86, 1.0, f)); }',
  'float ease(float x){ x = clamp(x, 0.0, 1.0); return x*x*(3.0 - 2.0*x); }',
  'float stag(float p, float s){ return ease(p*1.6 - s*0.6); }',
  'void main(){',
  '  float u = aGrid.x;',
  '  vec2 pHalf = uRect.xy + aGrid*uRect.zw;',
  '  float sHalf = uCell*(0.06 + 0.9*sqrt(aLum));',
  '  vec2 drift = vec2(sin(uT*0.3 + aSeed.x*6.2831), cos(uT*0.27 + aSeed.y*6.2831))*uCell*2.0;',
  '  float pad = uRes.x*0.12;',
  '  float xW = mix(pad, uRes.x - pad, u) + (aSeed.x - 0.5)*uCell*0.5;',
  '  vec2 pWave = vec2(xW, uRes.y*0.46 + (aSeed.y*2.0 - 1.0)*envWave(u, uT)*uRes.y*0.16);',
  '  float laneY = uRes.y*(0.32 + 0.12*aLane);',
  '  float evT = 0.04 + 0.96*laneAct(aLane, u, uT)*envWave(u*1.3 + aLane*0.37, uT*1.1);',
  '  vec2 pThr = vec2(xW, laneY + (aSeed.y*2.0 - 1.0)*evT*uRes.y*0.04);',
  '  float b = stag(uB, aSeed.x); float c = stag(uC, aSeed.y); float d = stag(uD, aSeed.x);',
  '  vec2 p = mix(pHalf, pHalf + drift, b); p = mix(p, pWave, c); p = mix(p, pThr, d);',
  '  float sz = mix(sHalf, uCell*0.26, b); sz = mix(sz, uCell*0.3, c);',
  '  float li = floor(aSeed.y*3.0); float ly = li < 0.5 ? uLines.x : (li < 1.5 ? uLines.y : uLines.z);',
  '  vec2 pLine = vec2(mix(uLineX.x, uLineX.y, clamp(u + (aSeed.x - 0.5)/192.0, 0.0, 1.0)), ly);',
  '  float g2 = stag(uG, aSeed.x);',
  '  p = mix(p, pLine, g2); sz = mix(sz, 1.6, g2);',
  '  float glow = 0.0;',
  '  vec2 off = wave(uW0, p, sz, glow) + wave(uW1, p, sz, glow) + wave(uW2, p, sz, glow) + wave(uW3, p, sz, glow);',
  '  vec2 dm = p - uMouse.xy; float md = length(dm);',
  '  off += dm/max(md, 1.0)*exp(-md*md/(120.0*120.0))*uMouse.z*16.0;',
  '  p += off*(1.0 - g2*0.8);',
  '  float alpha = mix(0.9, 0.75, c);',
  '  alpha *= mix(1.0, aLane < 0.5 ? 1.0 : (aLane < 1.5 ? 0.6 : 0.35), d*(1.0 - g2));',
  '  alpha = mix(min(1.0, alpha + glow*0.4), 0.4, g2);',
  '  alpha *= uA*(1.0 - uE);',
  '  vec2 clip = (p/uRes)*2.0 - 1.0;',
  '  gl_Position = vec4(clip.x, -clip.y, 0.0, 1.0);',
  '  gl_PointSize = max(sz, 0.0)*uDpr; vSize = gl_PointSize; vA = alpha; }'
].join('\n');
var CN_FS = [
  'precision mediump float; varying float vA; varying float vSize;',
  'void main(){ float r = length(gl_PointCoord - 0.5); float aa = 1.0/max(vSize, 1.0);',
  '  float a = vA*(1.0 - smoothstep(0.5 - aa, 0.5, r)); gl_FragColor = vec4(vec3(0.93)*a, a); }'
].join('\n');

function cnGL(canvas) {
  var gl = canvas.getContext('webgl', { alpha: true, premultipliedAlpha: true, antialias: false });
  if (!gl) return null;
  function sh(type, src) { var s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) { console.warn(gl.getShaderInfoLog(s)); return null; } return s; }
  var v = sh(gl.VERTEX_SHADER, CN_VS), f = sh(gl.FRAGMENT_SHADER, CN_FS);
  if (!v || !f) return null;
  var P = gl.createProgram(); gl.attachShader(P, v); gl.attachShader(P, f); gl.linkProgram(P);
  if (!gl.getProgramParameter(P, gl.LINK_STATUS)) return null;
  var GWn = (typeof GW !== 'undefined') ? GW : 192, GHn = (typeof GH !== 'undefined') ? GH : 108, N = GWn * GHn;
  var lum = new Uint8Array(N);
  try { var s1 = atob(HALF); for (var i = 0; i < N; i++) lum[i] = s1.charCodeAt(i); } catch (e) { for (var j = 0; j < N; j++) lum[j] = 60; }
  var data = new Float32Array(N * 6), seed = 11;
  function rnd() { seed = (seed * 16807) % 2147483647; return (seed - 1) / 2147483646; }
  for (var gy = 0; gy < GHn; gy++) for (var gx = 0; gx < GWn; gx++) {
    var k = gy * GWn + gx, o = k * 6;
    data[o] = (gx + 0.5) / GWn; data[o + 1] = (gy + 0.5) / GHn; data[o + 2] = lum[k] / 255;
    data[o + 3] = rnd(); data[o + 4] = rnd(); data[o + 5] = Math.floor(rnd() * 3);
  }
  var buf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
  var A = {}, U = {};
  ['aGrid', 'aLum', 'aSeed', 'aLane'].forEach(function (n) { A[n] = gl.getAttribLocation(P, n); });
  ['uRes', 'uRect', 'uCell', 'uT', 'uA', 'uB', 'uC', 'uD', 'uE', 'uDpr', 'uMouse', 'uW0', 'uW1', 'uW2', 'uW3', 'uLines', 'uLineX', 'uG'].forEach(function (n) { U[n] = gl.getUniformLocation(P, n); });
  gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  return {
    draw: function (u) {
      gl.viewport(0, 0, canvas.width, canvas.height); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
      if (u.a < 0.001 || u.e > 0.999) return;
      gl.useProgram(P); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.enableVertexAttribArray(A.aGrid); gl.vertexAttribPointer(A.aGrid, 2, gl.FLOAT, false, 24, 0);
      gl.enableVertexAttribArray(A.aLum); gl.vertexAttribPointer(A.aLum, 1, gl.FLOAT, false, 24, 8);
      gl.enableVertexAttribArray(A.aSeed); gl.vertexAttribPointer(A.aSeed, 2, gl.FLOAT, false, 24, 12);
      gl.enableVertexAttribArray(A.aLane); gl.vertexAttribPointer(A.aLane, 1, gl.FLOAT, false, 24, 20);
      gl.uniform2f(U.uRes, u.W, u.H); gl.uniform4f(U.uRect, u.rect.x, u.rect.y, u.rect.w, u.rect.h);
      gl.uniform1f(U.uCell, u.rect.w / GWn); gl.uniform1f(U.uT, u.t);
      gl.uniform1f(U.uA, u.a); gl.uniform1f(U.uB, u.b); gl.uniform1f(U.uC, u.c); gl.uniform1f(U.uD, u.d); gl.uniform1f(U.uE, u.e); gl.uniform1f(U.uDpr, u.dpr);
      gl.uniform3f(U.uMouse, u.mouse[0], u.mouse[1], u.mouse[2]);
      gl.uniform4fv(U.uW0, u.waves[0]); gl.uniform4fv(U.uW1, u.waves[1]); gl.uniform4fv(U.uW2, u.waves[2]); gl.uniform4fv(U.uW3, u.waves[3]);
      gl.uniform3f(U.uLines, u.lines[0], u.lines[1], u.lines[2]); gl.uniform2f(U.uLineX, u.lineX[0], u.lineX[1]); gl.uniform1f(U.uG, u.g);
      gl.drawArrays(gl.POINTS, 0, N);
    }
  };
}

class Landing extends Mini {
  isStill() { var s = this.state || {}; return !!(this.props.reducedMotion || s.prm); }
  renderVals() {
    var self = this;
    if (!this.setRootFn) this.setRootFn = function (el) { if (el) self.root = el; };
    return { setRoot: this.setRootFn, stillAttr: this.isStill() ? '1' : '0', yes: true };
  }

  componentDidMount() {
    var self = this, root = this.root || document.querySelector('[data-k="root"]');
    if (!root) return;
    this.root = root;
    function q(k) { return root.querySelector('[data-k="' + k + '"]'); }
    function qa(k) { return Array.prototype.slice.call(root.querySelectorAll('[data-k="' + k + '"]')); }
    var E = this.E = { scroll: q('scroll'), stage: q('stage'), video: q('video'), stills: [q('still0'), q('still1'), q('still2')], gl: q('gl'),
      film: q('film'), cue: q('cue'), title: q('title'), lines: [q('line0'), q('line1')], answer: q('answer'), subs: qa('sub'), steps: q('steps'), pre: q('pre'), bar: q('bar') };
    E.scroll.tabIndex = 0;
    var ring = (typeof RING !== 'undefined' && RING) ? RING.slice() : null;
    this.focusSrc = ring;
    if (ring) { var last = null, i; for (i = 0; i < ring.length; i++) { if (ring[i]) last = ring[i]; else ring[i] = last; } last = null; for (i = ring.length - 1; i >= 0; i--) { if (ring[i]) last = ring[i]; else ring[i] = last; } }
    this.motion = (typeof MOTION !== 'undefined' && MOTION && MOTION.length === 383) ? MOTION : null;
    this.t0 = performance.now(); this.frac = 0; this.pre = 'load'; this.timers = [];
    try { this.G = cnGL(E.gl); } catch (e) { this.G = null; }
    this.mouse = { x: -9999, y: -9999, t: 0, on: 0 }; this.lines = [0, 0, 0]; this.lineX = [0, 1];
    this.waves = [[0, 0, -1, 0], [0, 0, -1, 0], [0, 0, -1, 0], [0, 0, -1, 0]]; this.wi = 0;
    root.addEventListener('pointermove', function (e) { var b = E.stage.getBoundingClientRect(); self.mouse.x = e.clientX - b.left; self.mouse.y = e.clientY - b.top; self.mouse.t = performance.now(); }, { passive: true });
    root.addEventListener('pointerleave', function () { self.mouse.t = 0; });
    E.stage.addEventListener('pointerdown', function (e) {
      if (!self.wavesOn) return;
      var b = E.stage.getBoundingClientRect();
      self.waves[self.wi % 4] = [e.clientX - b.left, e.clientY - b.top, (performance.now() - self.t0) / 1000, 1]; self.wi++;
    });
    var v = E.video; v.muted = true; v.playsInline = true; v.setAttribute('playsinline', '');
    this.onBuf = function () {
      var f = 0; if (v.readyState >= 4) f = 1; else if (v.duration > 0 && v.buffered.length) f = v.buffered.end(v.buffered.length - 1) / v.duration;
      self.frac = Math.max(self.frac, f); E.bar.style.width = (self.frac * 100).toFixed(1) + '%';
      if (self.frac > 0.97 || (v.readyState >= 3 && self.frac > 0.4)) self.reveal();
    };
    ['progress', 'loadeddata', 'canplay', 'canplaythrough'].forEach(function (ev) { v.addEventListener(ev, self.onBuf); });
    // never hold anyone longer than about three seconds, whatever the network or the frame rate does
    this.timers.push(setTimeout(function () { self.reveal(); }, 3200));
    if (window.matchMedia) {
      this.mq = window.matchMedia('(prefers-reduced-motion: reduce)');
      this.onMq = function () { self.setState({ prm: self.mq.matches }); };
      if (this.mq.addEventListener) this.mq.addEventListener('change', this.onMq);
      if (this.mq.matches) this.setState({ prm: true });
    }
    this.resize();
    if (window.ResizeObserver) { this.ro = new ResizeObserver(function () { self.resize(); }); this.ro.observe(root); }
    this.loop = function (now) { self.raf = requestAnimationFrame(self.loop); try { self.tick(now); } catch (e) { if (!self.warned) { self.warned = true; console.warn(e); } } };
    this.raf = requestAnimationFrame(this.loop);
  }

  componentWillUnmount() {
    cancelAnimationFrame(this.raf);
    (this.timers || []).forEach(clearTimeout);
    if (this.ro) this.ro.disconnect();
    if (this.mq && this.mq.removeEventListener) this.mq.removeEventListener('change', this.onMq);
  }

  resize() {
    this.W = this.root.clientWidth; this.H = this.root.clientHeight; this.dpr = Math.min(2, window.devicePixelRatio || 1);
    this.E.gl.width = Math.round(this.W * this.dpr); this.E.gl.height = Math.round(this.H * this.dpr); this.key = '';
  }

  reveal() {
    if (this.pre !== 'load') return;
    var self = this, E = this.E;
    this.pre = 'done'; E.bar.style.width = '100%';
    this.timers.push(setTimeout(function () { E.pre.setAttribute('data-s', 'done'); self.root.setAttribute('data-intro', '1'); }, 350));
    this.timers.push(setTimeout(function () { E.pre.setAttribute('data-s', 'gone'); }, 2200));
  }

  frameAt(fp) {
    var M = this.motion; if (!M) return fp * 382;
    var lo = 0, hi = 382;
    while (hi - lo > 1) { var mid = (lo + hi) >> 1; if (M[mid] <= fp) lo = mid; else hi = mid; }
    var span = M[hi] - M[lo]; return lo + (span > 0 ? (fp - M[lo]) / span : 0);
  }

  rectFor(fidx) {
    var W = this.W, H = this.H, rw, rh;
    if (W / H > 16 / 9) { rw = W; rh = W * 9 / 16; } else { rh = H; rw = H * 16 / 9; }
    var ox = (W - rw) / 2;
    if (W / H < 1.2 && this.focusSrc) {
      var target = cnClamp(W * 0.5 - this.focusSrc[fidx][0] * rw, W - rw, 0);
      this.fx = this.fx == null ? target : this.fx + (target - this.fx) * 0.2; ox = this.fx;
    }
    var r = { x: ox, y: (H - rh) / 2, w: rw, h: rh }, k = ox.toFixed(1) + rw.toFixed(1);
    if (k !== this.rk) { this.rk = k; [this.E.video].concat(this.E.stills).forEach(function (el) { el.style.left = r.x + 'px'; el.style.top = r.y + 'px'; el.style.width = r.w + 'px'; el.style.height = r.h + 'px'; }); }
    return r;
  }

  // The film plays forward instead of jumping frame to frame: seeking on every scroll step makes the decoder
  // stutter. It follows the (eased) scroll at up to twice normal speed and never jumps ahead; if you scroll faster
  // than that, it simply keeps playing calmly. Going backwards it steps back a few frames at a time.
  followFilm(v, fidx) {
    var tg = (fidx + 0.5) / 24, d = tg - v.currentTime;
    if (d > 0.05) {
      v.playbackRate = cnClamp(d * 1.5, 0.5, 2);
      if (v.paused) { var p = v.play(); if (p && p.catch) p.catch(function () {}); }
    } else {
      if (!v.paused) v.pause();
      if (d < -0.15 && !v.seeking) { try { v.currentTime = tg; } catch (e) {} }
    }
  }

  tick(now) {
    var E = this.E, W = this.W, H = this.H; if (!W || !H) return;
    var still = this.isStill(), t = still ? 0 : (now - this.t0) / 1000;
    // Real elapsed time (up to half a second), so the easing keeps its pace on slow devices too.
    var dt = Math.min(0.5, (now - (this.lastNow || now)) / 1000); this.lastNow = now;
    var st = E.scroll.scrollTop, s = st / H;
    // Everything follows an eased copy of the scroll position (about a fifth of a second behind), so a wheel notch
    // becomes a glide instead of a jump. Reduced motion keeps the raw position.
    if (!still) {
      this.ss = this.ss == null ? s : this.ss + (s - this.ss) * (1 - Math.exp(-dt * 4));
      if (Math.abs(s - this.ss) < 0.0005) this.ss = s;
      s = this.ss;
    }
    // Timeline in screens scrolled: 1.6 screens of film, then the dot sequence, then the steps and the call to action.
    var fp = cnClamp((s - 0.05) / 1.6, 0, 1), si = fp < 0.34 ? 0 : (fp < 0.72 ? 1 : 2);
    var fidx = still ? [0, 191, 382][si] : Math.round(this.frameAt(fp));
    var rect = this.rectFor(fidx);
    var A, B, C, D, G, EE;
    if (still) { A = s >= 1.7 ? 1 : 0; B = 0; C = 0; D = s >= 2.5 ? 1 : 0; G = s >= 2.8 ? 1 : 0; EE = G; }
    else { A = cnSmooth(1.7, 1.95, s); B = cnSmooth(1.95, 2.15, s); C = cnSmooth(2.15, 2.4, s); D = cnSmooth(2.5, 2.75, s); G = cnSmooth(2.8, 3.1, s); EE = cnSmooth(3.4, 3.65, s); }
    this.wavesOn = !still && A > 0.6 && G < 0.3;
    var v = E.video;
    if (still || !this.G) {
      var idx = still ? (A < 1 ? si : -1) : (A > 0.5 && EE < 0.5 ? 2 : -1);
      E.stills.forEach(function (im, i) { var on = i === idx ? '1' : '0'; if (im.getAttribute('data-on') !== on) im.setAttribute('data-on', on); });
      v.style.opacity = (!still && A <= 0.5) ? '1' : '0';
    } else {
      v.style.opacity = (1 - A).toFixed(3);
    }
    if (!still && A < 1 && v.readyState >= 1) this.followFilm(v, fidx);
    else if (!v.paused) v.pause();
    var ho = 1 - cnSmooth(0.06, 0.5, s);
    E.cue.style.visibility = ho < 0.02 ? 'hidden' : 'visible'; E.cue.style.filter = 'opacity(' + ho.toFixed(3) + ')';
    E.title.style.opacity = ho.toFixed(3); E.title.style.transform = 'translateY(' + (-40 * (1 - ho)).toFixed(1) + 'px)';
    // One statement over the film; its answer ("Now they are.") arrives a beat later.
    var o = cnSmooth(0.45, 0.75, s) * (1 - cnSmooth(1.38, 1.65, s));
    E.lines[0].style.opacity = o.toFixed(3); E.lines[0].style.letterSpacing = (0.2 + (1 - o) * 0.1).toFixed(3) + 'em';
    E.answer.style.opacity = cnSmooth(0.8, 1.05, s).toFixed(3);
    var o3 = cnSmooth(2.05, 2.32, s) * (1 - cnSmooth(2.42, 2.66, s));
    E.lines[1].style.opacity = o3.toFixed(3);
    E.subs.forEach(function (el, k) {
      var so = cnSmooth(2.98 + k * 0.1, 3.2 + k * 0.1, s);
      el.style.opacity = so.toFixed(3); el.style.transform = 'translateY(' + ((1 - so) * 14).toFixed(1) + 'px)';
    });
    if (s > 2.4 && s < 3.9) {
      var sb = E.stage.getBoundingClientRect(), ys = [];
      E.subs.forEach(function (el) { var r = el.getBoundingClientRect(); ys.push(r.bottom - sb.top + 10); });
      var cr = E.subs[0].parentNode.getBoundingClientRect();
      this.lines = ys; this.lineX = [cr.left - sb.left, cr.right - sb.left];
    }
    if (s > 3.3) {
      var rb = this.root.getBoundingClientRect(), r = E.steps.getBoundingClientRect();
      var on = (r.top < rb.top + H * 0.75 && r.bottom > rb.top + H * 0.25) ? '1' : '0';
      if (E.steps.getAttribute('data-in') !== on) E.steps.setAttribute('data-in', on);
    }
    if (!this.G || st > 4.7 * H) return;
    if (still) { var key = [A, D, G, W, H].join(','); if (key === this.key) return; this.key = key; }
    var mOn = (!still && now - this.mouse.t < 1500) ? 1 : 0;
    this.mouse.on += (mOn - this.mouse.on) * 0.08;
    var none = [0, 0, -1, 0];
    this.G.draw({ t: t, W: W, H: H, dpr: this.dpr, rect: rect, a: A, b: B, c: C, d: D, e: EE, g: G,
      mouse: [this.mouse.x, this.mouse.y, this.mouse.on * (1 - G)], waves: still ? [none, none, none, none] : this.waves,
      lines: this.lines, lineX: this.lineX });
  }
}

const root = document.querySelector('[data-k="root"]');
if (root) {
  const page = new Landing(root);
  page.props.reducedMotion = new URLSearchParams(location.search).has('still');
  page.componentDidMount();
}
