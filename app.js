// User interface for the dyke thermal model. All numerics are done in the solver/ package (Pyodide, Web Worker).
'use strict';

// ---------- constants (must match solver/parameters.py) ----------
const XMAX = 30, ZMAX = 20, XCORE = [7, 23], ZCORE = [0, 17];
const CH = { cx: 15, cz: 14.5, rx: 5, rz: 2 };
const ROCKS = { Granite: 1.2, Basalt: 0.7, Gneiss: 1.3, Sandstone: 1.1, Limestone: 0.9, Shale: 0.5, Quartzite: 2.0, 'Rock salt': 3.0 };
const BC_OPTS = [['fixed', 'Fixed temperature'], ['insulating', 'Insulating (no heat flow)']];
const BASE_FPS = 25;
const $ = (id) => document.getElementById(id);

// ---------- state ----------
const P = { x0: 15, z0: 12.5, dip: 90, width: 200, length: 10, Tm: 1200, Tc: 800, Th: 15, tend: 200, rock: 'Granite',
            bcTop: 'fixed', bcSides: 'fixed', bcBottom: 'fixed', scheme: 'implicit', mode: 'adaptive', tol: 3, dtfix: 50, frames: 'log',
            rch: true, rchT: 1250, rchN: 3, rcht0: 40, rchdur: 5, rchint: 50, rchrate: 0.5, cond: true, condw: 1 };
const D = { speed: 2 };                       // display settings
let res = null;                               // {meta, frames}
let runs = [];                                // history of chamber curves
let playing = false, fpos = 0, lastTs = 0, shownFrame = -1, stale = false, busy = false;

// ---------- canvas geometry (shared by setup + heat canvases) ----------
const CW = 640, CHT = 420, ML = 46, MR = 14, MT = 30, MB = 34;
const S = Math.min((CW - ML - MR) / XMAX, (CHT - MT - MB) / ZMAX);
const RW = Math.round(XMAX * S), RH = Math.round(ZMAX * S);
const X0 = Math.round(ML + (CW - ML - MR - RW) / 2), Y0 = MT;
const px = (x) => X0 + x * S, py = (z) => Y0 + z * S;

// ---------- colour map ----------
const STOPS = [[0, [20, 12, 74]], [0.2, [75, 26, 122]], [0.4, [161, 41, 122]], [0.6, [232, 80, 58]], [0.8, [245, 166, 35]], [1, [255, 243, 176]]];
const LUT = new Uint32Array(256);
(function () {
  for (let i = 0; i < 256; i++) {
    const f = i / 255; let k = 0; while (k < STOPS.length - 2 && f > STOPS[k + 1][0]) k++;
    const [f0, c0] = STOPS[k], [f1, c1] = STOPS[k + 1], w = (f - f0) / (f1 - f0);
    const c = c0.map((v, j) => Math.round(v + w * (c1[j] - v)));
    LUT[i] = (255 << 24) | (c[2] << 16) | (c[1] << 8) | c[0];
  }
})();
const rgb = (i) => `rgb(${LUT[i] & 255},${(LUT[i] >> 8) & 255},${(LUT[i] >> 16) & 255})`;

// ---------- helpers ----------
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
function fmtTime(t) { return t < 1e3 ? t.toFixed(t < 10 ? 1 : 0) + ' yr' : t < 1e6 ? (t / 1e3).toFixed(1) + ' kyr' : (t / 1e6).toFixed(2) + ' Myr'; }
function fmtNum(v) { const a = Math.abs(v); if (a === 0) return '0'; if (a >= 1e6) return (v / 1e6) + 'M'; if (a >= 1e3) return (v / 1e3) + 'k'; if (a < 0.01) return v.toExponential(0); return +v.toPrecision(3) + ''; }
function bsearch(a, v) { let lo = 0, hi = a.length - 2; while (lo < hi) { const m = (lo + hi + 1) >> 1; if (a[m] <= v) lo = m; else hi = m - 1; } return lo; }
function dirs(dip) { const t = dip * Math.PI / 180; return { d: [Math.cos(t), -Math.sin(t)], n: [Math.sin(t), Math.cos(t)] }; }
function tempBC(kind, name) { return kind === 'fixed' ? `${name}: T = ${P.Th} °C` : `${name}: insulating`; }

// ---------- worker ----------
const worker = new Worker('worker.js');
worker.onmessage = (e) => {
  const m = e.data;
  if (m.type === 'status') setStatus(m.msg);
  else if (m.type === 'ready') { setStatus('Python ready.'); $('btnRun').disabled = false; runSim(); }
  else if (m.type === 'progress') { $('progress').firstElementChild.style.width = (100 * m.frac) + '%'; setStatus(`Running… ${(100 * m.frac).toFixed(0)}%  t = ${fmtTime(m.t)}, Δt = ${m.dt.toPrecision(3)} yr`); }
  else if (m.type === 'result') onResult(m.meta, m.frames);
  else if (m.type === 'error') { busy = false; $('btnRun').disabled = false; setStatus('Error: ' + m.msg); }
};
worker.onerror = (e) => setStatus('Worker error: ' + e.message);
function setStatus(s) { $('status').textContent = s; }

function runSim() {
  if (busy) return;
  busy = true; playing = false; $('btnPlay').textContent = '▶ Play';
  $('btnRun').disabled = true; $('banner').style.display = 'none';
  setStatus('Running…'); $('progress').firstElementChild.style.width = '0%';
  worker.postMessage({ type: 'run', params: {
    x0: P.x0, z0: P.z0, dip: P.dip, length: P.length, width_m: P.width, T_magma: P.Tm, T_chamber: P.Tc, T_host: P.Th,
    t_end_kyr: P.tend, rock: P.rock, bc_top: P.bcTop, bc_sides: P.bcSides, bc_bottom: P.bcBottom,
    scheme: P.scheme, step_mode: P.mode, tol_pct: P.tol, dt_fixed: P.dtfix, frame_spacing: P.frames,
    recharge: P.rch, rch_T: P.rchT, rch_n: P.rchN, rch_t0_kyr: P.rcht0, rch_dur_kyr: P.rchdur, rch_interval_kyr: P.rchint,
    rch_rate: P.rchrate, rch_conduit: P.cond, rch_conduit_w: P.condw } });
  runParams = { ...P };
}
let runParams = null;

function onResult(meta, frames) {
  busy = false; stale = false;
  meta.hist_t = meta.hist_t.map(Number); meta.hist_c = meta.hist_c.map(v => v === null ? NaN : v); meta.hist_d = meta.hist_d.map(v => v === null ? NaN : v);
  res = { meta, frames, P: runParams, vmax: Math.ceil((Math.max(P.Tm, P.Tc, P.Th) + 20) / 100) * 100, vmin: Math.min(0, Math.floor(Math.min(P.Tm, P.Tc, P.Th) / 100) * 100) };
  buildMap(); drawBar();
  const col = ['#4e9af1', '#f08a3c', '#5fd08a', '#d66ad6', '#e5d54a', '#41c9c9', '#ff6a5f', '#a0a0ff'][runs.length % 8];
  runs.push({ label: `#${runs.length + 1} ${P.rock}, ${P.scheme}, angle ${P.dip}°, w ${P.width} m, L ${P.length} km` + (P.rch ? `, recharge ×${P.rchN} @${P.rchT} °C` : ', no recharge'), t: meta.hist_t.slice(1), c: meta.hist_c.slice(1), color: col });
  $('tslider').max = meta.nframes - 1; $('tslider').disabled = false;
  $('btnRun').disabled = false; $('btnPlay').disabled = false; $('btnReset').disabled = false;
  const dts = meta.hist_dt.filter(v => v);
  setStatus(`Done: ${meta.nsteps} steps, Δt ${Math.min(...dts).toPrecision(2)} → ${Math.max(...dts).toPrecision(3)} yr, ${meta.nfact} matrix factorisations, grid ${meta.nx}×${meta.nz}`);
  if (meta.unstable_t !== null) {
    const b = $('banner'); b.style.display = 'block';
    b.textContent = `NUMERICALLY UNSTABLE: the ${meta.scheme} scheme with Δt = ${meta.dt_used.toPrecision(3)} yr exceeds its stability limit (Δt ≤ ${meta.dt_stab.toPrecision(3)} yr) and blew up at t ≈ ${fmtTime(meta.unstable_t)}.`;
  }
  fpos = 0; shownFrame = -1; setFrame(0); drawSchematic(); updateLegend();
}

// ---------- pixel -> grid maps ----------
let colI, colW, rowI, rowW;
function buildMap() {
  const xs = res.meta.x, zs = res.meta.z;
  colI = new Int32Array(RW); colW = new Float32Array(RW); rowI = new Int32Array(RH); rowW = new Float32Array(RH);
  for (let c = 0; c < RW; c++) { const v = (c + 0.5) / S, i = bsearch(xs, v); colI[c] = i; colW[c] = clamp((v - xs[i]) / (xs[i + 1] - xs[i]), 0, 1); }
  for (let r = 0; r < RH; r++) { const v = (r + 0.5) / S, i = bsearch(zs, v); rowI[r] = i; rowW[r] = clamp((v - zs[i]) / (zs[i + 1] - zs[i]), 0, 1); }
}
function sampleAt(fi, xq, zq) {         // bilinear sample of frame fi at physical (x,z) in km
  const { x, z, nx } = res.meta, F = res.frames, o = fi * res.meta.nz * nx;
  xq = clamp(xq, 0, XMAX); zq = clamp(zq, 0, ZMAX);
  const i = bsearch(x, xq), j = bsearch(z, zq), wx = (xq - x[i]) / (x[i + 1] - x[i]), wz = (zq - z[j]) / (z[j + 1] - z[j]);
  const a = F[o + j * nx + i], b = F[o + j * nx + i + 1], c = F[o + (j + 1) * nx + i], d = F[o + (j + 1) * nx + i + 1];
  return (a * (1 - wx) + b * wx) * (1 - wz) + (c * (1 - wx) + d * wx) * wz;
}

// ---------- drawing: temperature field ----------
const heatCtx = $('cvHeat').getContext('2d');
let vals = new Float32Array(RW * RH);
const img = heatCtx.createImageData(RW, RH), img32 = new Uint32Array(img.data.buffer);
function drawHeat(fi) {
  const ctx = heatCtx; ctx.clearRect(0, 0, CW, CHT);
  const { nx, nz } = res.meta, F = res.frames, o = fi * nz * nx, v0 = res.vmin, sc = 255 / (res.vmax - res.vmin);
  for (let r = 0; r < RH; r++) {
    const iz = rowI[r], wz = rowW[r], b0 = o + iz * nx, b1 = b0 + nx;
    for (let c = 0; c < RW; c++) {
      const ix = colI[c], wx = colW[c];
      vals[r * RW + c] = (F[b0 + ix] * (1 - wx) + F[b0 + ix + 1] * wx) * (1 - wz) + (F[b1 + ix] * (1 - wx) + F[b1 + ix + 1] * wx) * wz;
    }
  }
  for (let k = 0; k < vals.length; k++) img32[k] = LUT[clamp(Math.round((vals[k] - v0) * sc), 0, 255)];
  if ($('chkCont').checked) {
    const lv = [[+$('lvl1').value, 0xFFFFFF00 | 0xFF000000], [+$('lvl2').value, 0xFFFFFFFF]];  // cyan-ish / white
    for (const [L, colr] of [[lv[0][0], 0xFFE0E040], [lv[1][0], 0xFFFFFFFF]]) {
      for (let r = 0; r < RH - 1; r++) for (let c = 0; c < RW - 1; c++) {
        const k = r * RW + c, a = vals[k] < L;
        if (a !== (vals[k + 1] < L) || a !== (vals[k + RW] < L)) img32[k] = colr;
      }
    }
  }
  ctx.putImageData(img, X0, Y0);
  // axes
  ctx.strokeStyle = '#555'; ctx.strokeRect(X0 + 0.5, Y0 + 0.5, RW, RH);
  ctx.fillStyle = '#9a988f'; ctx.font = '11px system-ui'; ctx.textAlign = 'center';
  for (let x = 0; x <= XMAX; x += 5) { ctx.fillText(x, px(x), Y0 + RH + 14); }
  ctx.fillText('x (km)', X0 + RW / 2, Y0 + RH + 28);
  ctx.textAlign = 'right';
  for (let zz = 0; zz <= ZMAX; zz += 5) ctx.fillText(zz, X0 - 6, py(zz) + 4);
  ctx.save(); ctx.translate(12, Y0 + RH / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = 'center'; ctx.fillText('depth (km)', 0, 0); ctx.restore();
  ctx.textAlign = 'left'; ctx.fillStyle = '#dcdad2'; ctx.font = '13px system-ui';
  ctx.fillText(`t = ${fmtTime(res.meta.times[fi])}`, X0 + 8, Y0 + 18);
  // outlines of chamber, dyke and the transect used by the profile / width card
  const g = res.P, th = dirs(g.dip);
  ctx.strokeStyle = 'rgba(120,230,255,.8)'; ctx.setLineDash([4, 3]); ctx.lineWidth = 1;
  ctx.beginPath(); ctx.ellipse(px(CH.cx), py(CH.cz), CH.rx * S, CH.rz * S, 0, 0, 7); ctx.stroke();
  if (g.rch && g.cond) ctx.strokeRect(px(CH.cx - g.condw / 2), py(CH.cz), g.condw * S, (ZMAX - CH.cz) * S);
  const poly = dykePoly(g); ctx.beginPath(); poly.forEach(([x, z], i) => i ? ctx.lineTo(px(x), py(z)) : ctx.moveTo(px(x), py(z))); ctx.closePath(); ctx.stroke();
  const mid = [g.x0 + th.d[0] * g.length / 2, g.z0 + th.d[1] * g.length / 2];
  ctx.strokeStyle = 'rgba(255,255,255,.6)'; ctx.beginPath();
  ctx.moveTo(px(mid[0] - 3 * th.n[0]), py(mid[1] - 3 * th.n[1])); ctx.lineTo(px(mid[0] + 3 * th.n[0]), py(mid[1] + 3 * th.n[1])); ctx.stroke(); ctx.setLineDash([]);
}
function dykePoly(g) {
  const th = dirs(g.dip), hw = g.width / 2000, L = g.length;
  return [[g.x0 - th.n[0] * hw, g.z0 - th.n[1] * hw], [g.x0 + th.n[0] * hw, g.z0 + th.n[1] * hw],
          [g.x0 + th.d[0] * L + th.n[0] * hw, g.z0 + th.d[1] * L + th.n[1] * hw], [g.x0 + th.d[0] * L - th.n[0] * hw, g.z0 + th.d[1] * L - th.n[1] * hw]];
}
function drawBar() {
  const c = $('cvBar'), ctx = c.getContext('2d'); ctx.clearRect(0, 0, c.width, c.height);
  const bx = X0, bw = RW, grad = ctx.createLinearGradient(bx, 0, bx + bw, 0);
  for (let i = 0; i <= 10; i++) grad.addColorStop(i / 10, rgb(Math.round(i / 10 * 255)));
  ctx.fillStyle = grad; ctx.fillRect(bx, 2, bw, 10);
  ctx.fillStyle = '#9a988f'; ctx.font = '11px system-ui'; ctx.textAlign = 'center';
  const step = (res.vmax - res.vmin) > 800 ? 200 : 100;
  for (let v = res.vmin; v <= res.vmax; v += step) ctx.fillText(v + ' °C', bx + (v - res.vmin) / (res.vmax - res.vmin) * bw, 25);
}

// ---------- drawing: schematic (setup) ----------
function drawSchematic() {
  const cv = $('cvSetup'), ctx = cv.getContext('2d'); ctx.clearRect(0, 0, CW, CHT);
  ctx.fillStyle = '#2a2a2e'; ctx.fillRect(X0, Y0, RW, RH);
  ctx.setLineDash([]); ctx.strokeStyle = '#555'; ctx.lineWidth = 1; ctx.strokeRect(X0 + .5, Y0 + .5, RW, RH);
  ctx.setLineDash([3, 3]); ctx.strokeStyle = '#777'; ctx.strokeRect(px(XCORE[0]), py(ZCORE[0]), (XCORE[1] - XCORE[0]) * S, (ZCORE[1] - ZCORE[0]) * S); ctx.setLineDash([]);
  // plume feeder conduit
  if (P.rch) {
    ctx.fillStyle = '#ffcf70';
    if (P.cond) ctx.fillRect(px(CH.cx - P.condw / 2), py(CH.cz), P.condw * S, (ZMAX - CH.cz) * S);
    const ax = px(CH.cx), ay = py(ZMAX) - 4; ctx.beginPath(); ctx.moveTo(ax - 7, ay); ctx.lineTo(ax + 7, ay); ctx.lineTo(ax, ay - 12); ctx.fill();
  }
  // chamber
  ctx.fillStyle = '#f0a020'; ctx.beginPath(); ctx.ellipse(px(CH.cx), py(CH.cz), CH.rx * S, CH.rz * S, 0, 0, 7); ctx.fill();
  ctx.fillStyle = '#2a2a2e'; ctx.font = '12px system-ui'; ctx.textAlign = 'center'; ctx.fillText(`Chamber ${P.Tc} °C`, px(CH.cx), py(CH.cz) + 4);
  if (P.rch) { ctx.fillStyle = '#ffcf70'; ctx.textAlign = 'left'; ctx.fillText(`Plume recharge ${P.rchT} °C × ${P.rchN}`, px(CH.cx + 0.9), py(ZMAX - 0.9)); ctx.textAlign = 'center'; }
  // dyke
  const poly = dykePoly({ x0: P.x0, z0: P.z0, dip: P.dip, length: P.length, width: Math.max(P.width, 120) });
  ctx.fillStyle = '#e04848'; ctx.beginPath(); poly.forEach(([x, z], i) => i ? ctx.lineTo(px(x), py(z)) : ctx.moveTo(px(x), py(z))); ctx.closePath(); ctx.fill();
  const th = dirs(P.dip), tip = [P.x0 + th.d[0] * P.length, P.z0 + th.d[1] * P.length];
  ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.arc(px(P.x0), py(P.z0), 4, 0, 7); ctx.fill();
  // angle arc
  ctx.strokeStyle = '#ddd'; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(px(P.x0), py(P.z0)); ctx.lineTo(px(P.x0 + 2.5), py(P.z0)); ctx.stroke(); ctx.setLineDash([]);
  ctx.beginPath(); ctx.arc(px(P.x0), py(P.z0), 1.2 * S, 0, -P.dip * Math.PI / 180, true); ctx.stroke();
  ctx.fillStyle = '#fff'; ctx.textAlign = tip[0] > 20 ? 'right' : 'left';
  ctx.fillText(`Dyke ${P.Tm} °C, angle ${P.dip}°`, px(clamp(tip[0], 1, 29)) + (tip[0] > 20 ? -6 : 6), py(clamp(tip[1], 1, 19)) + (tip[1] < 2 ? 14 : -4));
  ctx.fillStyle = '#9a988f'; ctx.textAlign = 'left';
  ctx.fillText('Host rock', X0 + 8, Y0 + 16); ctx.fillText(`${XMAX} × ${ZMAX} km · κ = ${ROCKS[P.rock]}×10⁻⁶ m²/s · T = ${P.Th} °C`, X0 + 8, Y0 + 31);
  // boundary conditions
  const edge = (kind, x1, y1, x2, y2) => { ctx.strokeStyle = kind === 'fixed' ? '#e8683a' : '#6ec6ff'; ctx.lineWidth = 4; ctx.setLineDash(kind === 'fixed' ? [] : [8, 5]); ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke(); ctx.setLineDash([]); ctx.lineWidth = 1; };
  edge(P.bcTop, X0, Y0, X0 + RW, Y0); edge(P.bcBottom, X0, Y0 + RH, X0 + RW, Y0 + RH);
  edge(P.bcSides, X0, Y0, X0, Y0 + RH); edge(P.bcSides, X0 + RW, Y0, X0 + RW, Y0 + RH);
  ctx.fillStyle = '#c9c7bf'; ctx.font = '12px system-ui'; ctx.textAlign = 'center';
  ctx.fillText(tempBC(P.bcTop, 'Top'), X0 + RW / 2, Y0 - 9); ctx.fillText(tempBC(P.bcBottom, 'Bottom'), X0 + RW / 2, Y0 + RH + 20);
  const side = P.bcSides === 'fixed' ? `T = ${P.Th} °C` : 'insulating';
  ctx.save(); ctx.translate(X0 - 10, Y0 + RH / 2); ctx.rotate(-Math.PI / 2); ctx.fillText('Left: ' + side, 0, 0); ctx.restore();
  ctx.save(); ctx.translate(X0 + RW + 12, Y0 + RH / 2); ctx.rotate(Math.PI / 2); ctx.fillText('Right: ' + side, 0, 0); ctx.restore();
  // stale marker
  if (stale && res) { ctx.fillStyle = '#f0b040'; ctx.textAlign = 'right'; ctx.fillText('settings changed — press Run', X0 + RW - 8, Y0 + RH - 8); }
}

// mouse placement of the dyke
const setupCv = $('cvSetup'); let dragging = false;
function toDomain(e) { const r = setupCv.getBoundingClientRect(), k = CW / r.width; return [((e.clientX - r.left) * k - X0) / S, ((e.clientY - r.top) * k - Y0) / S]; }
setupCv.addEventListener('pointerdown', (e) => {
  const [x, z] = toDomain(e); if (x < 0 || x > XMAX || z < 0 || z > ZMAX) return;
  dragging = true; setupCv.setPointerCapture(e.pointerId); P.x0 = +x.toFixed(2); P.z0 = +z.toFixed(2); markStale(); drawSchematic();
});
setupCv.addEventListener('pointermove', (e) => {
  if (!dragging) return; const [x, z] = toDomain(e), dx = x - P.x0, dz = z - P.z0, len = Math.hypot(dx, dz); if (len < 0.3) return;
  setParam('dip', Math.round((Math.atan2(-dz, dx) * 180 / Math.PI + 360) % 360)); setParam('length', clamp(Math.round(len * 2) / 2, 1, 18));
});
setupCv.addEventListener('pointerup', () => { dragging = false; });

// ---------- controls ----------
const ui = {};
function addSlider(parent, key, label, min, max, step, fmt, opts = {}) {
  const row = document.createElement('div'); row.className = 'row';
  row.innerHTML = `<label>${label}</label><input type="range" min="${min}" max="${max}" step="${step}"><span class="val"></span>`;
  parent.appendChild(row);
  const inp = row.querySelector('input'), out = row.querySelector('.val');
  const get = () => opts.tf ? opts.tf(+inp.value) : +inp.value;
  inp.value = opts.inv ? opts.inv(opts.init ?? P[key]) : (opts.init ?? P[key]);
  const upd = () => { const v = get(); out.textContent = fmt(v); return v; };
  inp.addEventListener('input', () => { const v = upd(); if (opts.target) opts.target(v); else { P[key] = v; markStale(); drawSchematic(); if (/^(rch|tend)/.test(key)) rchUpdate(); } });
  upd(); ui[key] = { inp, out, row, fmt, inv: opts.inv };
}
function setParam(key, v) { P[key] = v; const u = ui[key]; u.inp.value = u.inv ? u.inv(v) : v; u.out.textContent = u.fmt(v); markStale(); drawSchematic(); }
function markStale() { if (res) { stale = true; } }

const gr = $('colRch');
addSlider(gr, 'rchT', 'Recharge magma T', 600, 1500, 10, v => v + ' °C');
addSlider(gr, 'rchN', 'Number of events', 1, 10, 1, v => v);
addSlider(gr, 'rcht0', 'First event at', 0, 500, 5, v => v + ' kyr');
addSlider(gr, 'rchdur', 'Event duration', 0.5, 100, 0.5, v => v + ' kyr');
addSlider(gr, 'rchint', 'Recurrence interval', 1, 300, 1, v => v + ' kyr');
addSlider(gr, 'rchrate', 'Mixing rate', 0.05, 5, 0.05, v => v.toFixed(2) + ' /kyr');
{ const row = document.createElement('label'); row.style.display = 'block'; row.style.margin = '4px 0';
  row.innerHTML = '<input type="checkbox" id="chkCond" checked> Include feeder conduit below the chamber'; gr.appendChild(row); }
addSlider(gr, 'condw', 'Conduit width', 0.2, 5, 0.1, v => v.toFixed(1) + ' km');
const rchNote = document.createElement('div'); rchNote.className = 'sub'; gr.appendChild(rchNote);
function rchUpdate() {
  const gap = Math.max(P.rchint, P.rchdur * 1.001), f = 1 - Math.exp(-P.rchrate * P.rchdur);
  const last = P.rcht0 + (P.rchN - 1) * gap;
  rchNote.textContent = P.rch
    ? `Each event closes ${(100 * f).toFixed(0)}% of the gap between chamber and recharge magma (1 − e^(−rate·duration)). Events start at ${P.rcht0} … ${last} kyr` + (last >= P.tend ? ' (events starting after the run duration are ignored).' : '.')
    : 'Recharge is off.';
  for (const k of ['rchT', 'rchN', 'rcht0', 'rchdur', 'rchint', 'rchrate', 'condw']) ui[k].inp.disabled = !P.rch;
  ui.condw.inp.disabled = !P.rch || !P.cond;
}
$('chkRch').addEventListener('change', (e) => { P.rch = e.target.checked; rchUpdate(); markStale(); drawSchematic(); });
$('chkCond').addEventListener('change', (e) => { P.cond = e.target.checked; rchUpdate(); markStale(); drawSchematic(); });
const g1 = $('colGeom');
addSlider(g1, 'dip', 'Angle (0–360°)', 0, 360, 1, v => v + '°');
addSlider(g1, 'width', 'Dyke width', 50, 1500, 10, v => v + ' m');
addSlider(g1, 'length', 'Dyke length', 1, 18, 0.5, v => v + ' km');
addSlider(g1, 'Tm', 'Magma temp', 400, 1500, 10, v => v + ' °C');
addSlider(g1, 'Tc', 'Chamber temp', 400, 1500, 10, v => v + ' °C');
addSlider(g1, 'Th', 'Host rock temp', 0, 700, 5, v => v + ' °C');
addSlider(g1, 'tend', 'Duration', 10, 1000, 10, v => v + ' kyr');
{ const row = document.createElement('div'); row.className = 'row sel'; row.innerHTML = '<label>Host rock</label><select id="rock"></select>'; g1.appendChild(row);
  $('rock').innerHTML = Object.entries(ROCKS).map(([k, v]) => `<option value="${k}">${k} (κ = ${v}×10⁻⁶ m²/s)</option>`).join('');
  $('rock').addEventListener('change', (e) => { P.rock = e.target.value; markStale(); drawSchematic(); }); }
const hint = document.createElement('div'); hint.className = 'sub'; hint.textContent = '0° = right, 90° = vertical up, 180° = left, 270° = down.'; g1.appendChild(hint);

for (const [id, key] of [['bcTop', 'bcTop'], ['bcSides', 'bcSides'], ['bcBottom', 'bcBottom']]) {
  $(id).innerHTML = BC_OPTS.map(([v, t]) => `<option value="${v}">${t}</option>`).join('');
  $(id).addEventListener('change', (e) => { P[key] = e.target.value; markStale(); drawSchematic(); });
}
addSlider($('dispSliders'), 'speed', 'Speed', 0.5, 8, 0.5, v => v + '×', { init: D.speed, target: (v) => { D.speed = v; } });
addSlider($('timeSliders'), 'tol', 'Adaptive tolerance', 1, 10, 0.5, v => v + '% ΔT');
addSlider($('timeSliders'), 'dtfix', 'Fixed Δt', 0, 3.7, 0.05, v => v.toPrecision(3) + ' yr', { tf: v => Math.pow(10, v), inv: v => Math.log10(v), init: 50 });
$('scheme').addEventListener('change', (e) => { P.scheme = e.target.value; modeUI(); markStale(); });
$('stepMode').addEventListener('change', (e) => { P.mode = e.target.value; modeUI(); markStale(); });
function modeUI() {
  ui.tol.row.style.display = P.mode === 'adaptive' && P.scheme !== 'explicit' ? '' : 'none';
  ui.dtfix.row.style.display = P.mode === 'fixed' ? '' : 'none';
  $('schemeNote').textContent = P.scheme === 'explicit'
    ? 'Explicit: stable only if Δt ≤ the limit (r ≤ 0.25 on a uniform grid). Adaptive mode uses 0.9 × the limit; try a Fixed Δt above it to see instability.'
    : P.scheme === 'implicit' ? 'Implicit (backward Euler): unconditionally stable, so Δt can grow far beyond the explicit limit.'
      : 'Crank–Nicolson: unconditionally stable and 2nd-order in time, but can ring near the sharp initial contacts.';
}
modeUI(); rchUpdate();
$('frames').addEventListener('change', (e) => { P.frames = e.target.value; markStale(); });

// ---------- play / scrub ----------
$('btnRun').onclick = runSim;
$('btnPlay').onclick = () => { if (!res) return; if (!playing && fpos >= res.meta.nframes - 1) fpos = 0; playing = !playing; $('btnPlay').textContent = playing ? '⏸ Pause' : '▶ Play'; };
$('btnReset').onclick = () => { playing = false; $('btnPlay').textContent = '▶ Play'; fpos = 0; setFrame(0); };
$('tslider').addEventListener('input', (e) => { fpos = +e.target.value; setFrame(fpos); });
$('chkCont').onchange = () => { if (res) { shownFrame = -1; setFrame(fpos); } };
for (const id of ['lvl1', 'lvl2']) $(id).onchange = () => { $('cWk').textContent = `Width above ${$('lvl1').value} °C across dyke midpoint`; if (res) { shownFrame = -1; setFrame(fpos); } };
$('btnClear').onclick = () => { runs = runs.slice(-1); updateLegend(); if (res) drawCharts(Math.round(fpos)); };   // keep only the current run
function loop(ts) {
  if (playing && res) {
    fpos = Math.min(res.meta.nframes - 1, fpos + (ts - lastTs) / 1000 * BASE_FPS * D.speed);
    if (fpos >= res.meta.nframes - 1) { playing = false; $('btnPlay').textContent = '▶ Play'; }
    setFrame(fpos);
  }
  lastTs = ts; requestAnimationFrame(loop);
}
requestAnimationFrame(loop);

function setFrame(f) {
  const fi = Math.round(f); $('tslider').value = fi;
  if (fi === shownFrame || !res) return; shownFrame = fi;
  $('tlabel').textContent = fmtTime(res.meta.times[fi]);
  drawHeat(fi); updateCards(fi); drawCharts(fi);
}

// ---------- cards ----------
function histIdx(t) { const h = res.meta.hist_t; let lo = 0, hi = h.length - 1; while (lo < hi) { const m = (lo + hi + 1) >> 1; if (h[m] <= t) lo = m; else hi = m - 1; } return lo; }
function transect(fi, n, half) {
  const g = res.P, th = dirs(g.dip), mid = [g.x0 + th.d[0] * g.length / 2, g.z0 + th.d[1] * g.length / 2], u = [], T = [];
  for (let i = 0; i < n; i++) { const s = -half + 2 * half * i / (n - 1); u.push(s); T.push(sampleAt(fi, mid[0] + th.n[0] * s, mid[1] + th.n[1] * s)); }
  return { u, T, mid };
}
function updateCards(fi) {
  const m = res.meta, t = m.times[fi], g = res.P, tr = transect(fi, 601, 3), c0 = Math.floor(300);
  $('cDyke').textContent = sampleAt(fi, tr.mid[0], tr.mid[1]).toFixed(0) + ' °C'; $('cDykeN').textContent = `at ${(g.length / 2).toFixed(1)} km along the dyke`;
  $('cCh').textContent = sampleAt(fi, CH.cx, CH.cz).toFixed(0) + ' °C';
  const hi = histIdx(t); $('cChN').textContent = `mean ${m.hist_c[hi].toFixed(0)} °C (start ${m.hist_c[0].toFixed(0)})`;
  const thr = +$('lvl1').value; $('cWk').textContent = `Width above ${thr} °C across dyke midpoint`;
  let a = c0, b = c0;
  if (tr.T[c0] >= thr) { while (a > 0 && tr.T[a - 1] >= thr) a--; while (b < 600 && tr.T[b + 1] >= thr) b++; const w = (b - a) * (6 / 600) * 1000; $('cW').textContent = w >= 1000 ? (w / 1000).toFixed(2) + ' km' : w.toFixed(0) + ' m'; }
  else $('cW').textContent = 'none';
  const dt = m.hist_dt[hi], r = m.kappa * dt / (m.dx_min * m.dx_min), rEl = $('cR');
  rEl.textContent = r.toPrecision(2); rEl.className = 'v';
  const note = $('cRN'); note.className = 'n';
  if (m.scheme === 'explicit') { if (m.unstable_t !== null && t >= m.unstable_t * 0.999) { rEl.className = 'v bad'; note.className = 'n bad'; note.textContent = 'unstable — exceeds the limit'; } else { rEl.className = r <= 0.25 ? 'v ok' : 'v bad'; note.className = r <= 0.25 ? 'n ok' : 'n bad'; note.textContent = r <= 0.25 ? 'below the 0.25 limit' : 'above the 0.25 limit'; } }
  else if (r <= 0.25) { rEl.className = 'v ok'; note.className = 'n ok'; note.textContent = 'below the 0.25 limit'; }
  else { rEl.className = 'v warn'; note.className = 'n warn'; note.textContent = 'above 0.25 — fine: ' + (m.scheme === 'implicit' ? 'implicit' : 'Crank–Nicolson') + ' is unconditionally stable'; }
  const ev = m.events, k = ev.findIndex(e => t >= e[0] && t < e[1]), rc = $('cRch');
  if (!ev.length) { rc.textContent = 'off'; rc.className = 'v'; $('cRchN').textContent = 'no events in this run'; }
  else if (k >= 0) { rc.textContent = `#${k + 1} active`; rc.className = 'v warn'; $('cRchN').textContent = `${m.rch_T} °C magma · ends ${fmtTime(ev[k][1])}`; }
  else { const nxt = ev.find(e => e[0] > t); rc.className = 'v'; rc.textContent = nxt ? 'waiting' : 'finished';
    $('cRchN').textContent = nxt ? `next at ${fmtTime(nxt[0])} (${ev.indexOf(nxt) + 1}/${ev.length})` : `${ev.length} event${ev.length > 1 ? 's' : ''} done`; }
  $('cDt').textContent = dt >= 1000 ? (dt / 1000).toPrecision(3) + ' kyr' : dt.toPrecision(3) + ' yr';
  $('cDtN').textContent = `step ${hi} of ${m.nsteps} · explicit limit ${m.dt_stab.toPrecision(3)} yr`;
}

// ---------- charts ----------
function niceTicks(a, b, n) { const span = b - a, s0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(s0))), r = s0 / mag, st = (r < 1.5 ? 1 : r < 3 ? 2 : r < 7 ? 5 : 10) * mag, t = []; for (let v = Math.ceil(a / st) * st; v <= b + 1e-9; v += st) t.push(+v.toPrecision(12)); return t; }
function chart(cv, o) {
  const ctx = cv.getContext('2d'), W = cv.width, H = cv.height, l = 58, r = 14, tp = 10, bt = 34;
  ctx.clearRect(0, 0, W, H); ctx.font = '11px system-ui';
  const pts = o.series.flatMap(s => s.x.map((x, i) => [x, s.y[i]])).filter(p => p[0] !== null && p[1] !== null && isFinite(p[0]) && isFinite(p[1]) && (!o.xlog || p[0] > 0) && (!o.ylog || p[1] > 0));
  if (o.hline) o.hline.forEach(h => pts.push([pts.length ? pts[0][0] : 1, h.y]));
  if (!pts.length) return;
  let xa = Math.min(...pts.map(p => p[0])), xb = Math.max(...pts.map(p => p[0])), ya = Math.min(...pts.map(p => p[1])), yb = Math.max(...pts.map(p => p[1]));
  if (o.xlim) [xa, xb] = o.xlim;
  if (!o.ylog) { const pad = (yb - ya) * 0.06 || 1; ya -= pad; yb += pad; } else { ya = Math.pow(10, Math.floor(Math.log10(ya))); yb = Math.pow(10, Math.ceil(Math.log10(yb))); if (ya === yb) yb *= 10; }
  if (o.xlog) { xa = Math.pow(10, Math.floor(Math.log10(xa))); xb = Math.pow(10, Math.ceil(Math.log10(xb))); }
  const fx = (x) => l + ((o.xlog ? Math.log10(x / xa) / Math.log10(xb / xa) : (x - xa) / (xb - xa))) * (W - l - r);
  const fy = (y) => H - bt - ((o.ylog ? Math.log10(y / ya) / Math.log10(yb / ya) : (y - ya) / (yb - ya))) * (H - bt - tp);
  const ticks = (a, b, log) => { if (!log) return niceTicks(a, b, 5); const t = []; for (let e = Math.round(Math.log10(a)); e <= Math.round(Math.log10(b)); e++) t.push(Math.pow(10, e)); return t; };
  ctx.strokeStyle = '#33333a'; ctx.fillStyle = '#9a988f'; ctx.lineWidth = 1;
  ctx.textAlign = 'center'; for (const v of ticks(xa, xb, o.xlog)) { const X = fx(v); ctx.beginPath(); ctx.moveTo(X, tp); ctx.lineTo(X, H - bt); ctx.stroke(); ctx.fillText(fmtNum(v), X, H - bt + 14); }
  ctx.textAlign = 'right'; for (const v of ticks(ya, yb, o.ylog)) { const Y = fy(v); ctx.beginPath(); ctx.moveTo(l, Y); ctx.lineTo(W - r, Y); ctx.stroke(); ctx.fillText(fmtNum(v), l - 5, Y + 4); }
  ctx.textAlign = 'center'; ctx.fillText(o.xlabel, (l + W - r) / 2, H - 6);
  ctx.save(); ctx.translate(12, (tp + H - bt) / 2); ctx.rotate(-Math.PI / 2); ctx.fillText(o.ylabel, 0, 0); ctx.restore();
  ctx.save(); ctx.beginPath(); ctx.rect(l, tp, W - l - r, H - bt - tp); ctx.clip();
  for (const [b0, b1] of (o.bands || [])) { const x0 = fx(Math.max(b0, xa)), x1 = fx(Math.max(b1, xa)); ctx.fillStyle = 'rgba(255,170,50,.20)'; ctx.fillRect(x0, tp, Math.max(x1 - x0, 1.5), H - bt - tp); }
  for (const h of (o.hline || [])) { ctx.strokeStyle = h.color; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(l, fy(h.y)); ctx.lineTo(W - r, fy(h.y)); ctx.stroke(); ctx.setLineDash([]); ctx.fillStyle = h.color; ctx.textAlign = 'left'; ctx.fillText(h.label, l + 6, fy(h.y) - 4); }
  for (const s of o.series) {
    ctx.strokeStyle = s.color; ctx.lineWidth = s.w || 1.8; ctx.beginPath(); let pen = false;
    s.x.forEach((x, i) => { const y = s.y[i]; if (y === null || !isFinite(y) || (o.xlog && x <= 0) || (o.ylog && y <= 0)) { pen = false; return; } const X = fx(x), Y = fy(y); if (pen) ctx.lineTo(X, Y); else ctx.moveTo(X, Y); pen = true; });
    ctx.stroke();
  }
  if (o.vline !== undefined && (!o.xlog || o.vline > 0)) { const X = fx(clamp(o.vline, xa, xb)); ctx.strokeStyle = '#fff'; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(X, tp); ctx.lineTo(X, H - bt); ctx.stroke(); ctx.setLineDash([]); }
  ctx.restore();
  ctx.fillStyle = '#9a988f'; ctx.textAlign = 'left';
  (o.labels || []).forEach((s, i) => { ctx.fillStyle = s.color; ctx.fillText('— ' + s.text, l + 8, tp + 14 + i * 14); });
}
function drawCharts(fi) {
  const m = res.meta, t = m.times[fi], ht = m.hist_t.slice(1), xl = m.frame_spacing === 'log', bands = m.events, vl = xl ? Math.max(t, 1) : t;
  chart($('ch1'), { series: runs.map((r, i) => ({ x: r.t, y: r.c, color: r.color, w: i === runs.length - 1 ? 2.6 : 1.3 })), xlog: xl, bands, xlabel: 'time (yr)', ylabel: 'chamber mean T (°C)', vline: vl });
  chart($('ch2'), { series: [{ x: ht, y: m.hist_dt.slice(1), color: '#4e9af1' }], xlog: xl, ylog: true, bands, xlabel: 'time (yr)', ylabel: 'time step Δt (yr)', vline: vl,
    hline: [{ y: m.dt_stab, color: '#f0b040', label: 'explicit stability limit' }] });
  chart($('ch3'), { series: [{ x: ht, y: m.hist_c.slice(1), color: '#f08a3c' }, { x: ht, y: m.hist_d.slice(1), color: '#e04848' }], xlog: xl, bands, xlabel: 'time (yr)', ylabel: 'mean T (°C)', vline: vl,
    hline: [{ y: res.P.Th, color: '#888', label: 'host rock' }], labels: [{ color: '#f08a3c', text: 'chamber' }, { color: '#e04848', text: 'dyke' }] });
  const tr = transect(fi, 241, 3);
  chart($('ch4'), { series: [{ x: tr.u, y: tr.T, color: '#ff8a5f', w: 2.2 }], xlabel: 'distance across dyke (km)', ylabel: 'T (°C)', xlim: [-3, 3], vline: 0,
    hline: [{ y: +$('lvl1').value, color: '#5ad', label: `${$('lvl1').value} °C` }] });
}
function updateLegend() { $('legend').innerHTML = runs.map(r => `<span><b style="color:${r.color}">■</b> ${r.label}</span>`).join(''); }

drawSchematic();
