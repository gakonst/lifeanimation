// lifeanimation — WebGPU port of the evo simulator.
// Every cell owns a recurrent brain (24 inputs -> NH recurrent hidden -> 12 outputs).
// Each step: diffuse the energy/signal field, every cell thinks in parallel, then cells act in
// 16 interleaved phases (4x4 lattice) so that no two acting cells touch the same slots.

const NI = 24, NO = 12, EMAX = 3.0, NSUN = 6, NLIN = 4096;

const qs = new URLSearchParams(location.search);
const N = +(qs.get('n') || 512);
const NH = +(qs.get('h') || 32);
const SEED = +(qs.get('seed') || 7);
const INIT = +(qs.get('init') || 0.05);
const SUN = +(qs.get('sun') || 0.03);
const ROW = Math.ceil((NI + NH + 1) / 4) * 4;
const P1 = NH * ROW, P2 = NO * NH, NP = P1 + P2 + NO, NPV = NP / 4;
const NPE = NH * (NI + NH + 1) + NO * NH + NO; // real params (NP includes row padding)

const $ = (id) => document.getElementById(id);
const hud = $('stats');
function fail(msg) { $('err').textContent = msg; $('err').style.display = 'block'; throw new Error(msg); }

if (!navigator.gpu) fail('WebGPU is not available in this browser. Try recent Chrome/Edge (desktop), or Safari 26+.');
const adapter = (await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })) || (await navigator.gpu.requestAdapter());
if (!adapter) fail('No WebGPU adapter found.');
const L = adapter.limits;
const device = await adapter.requestDevice({
  requiredLimits: {
    maxStorageBufferBindingSize: L.maxStorageBufferBindingSize,
    maxBufferSize: L.maxBufferSize,
    maxStorageBuffersPerShaderStage: Math.min(L.maxStorageBuffersPerShaderStage, 10),
    maxComputeWorkgroupsPerDimension: L.maxComputeWorkgroupsPerDimension,
  },
});
device.lost.then((i) => { fail('GPU device lost: ' + i.message); });
device.addEventListener('uncapturederror', (e) => { console.error(e.error.message); $('err').textContent = e.error.message; $('err').style.display = 'block'; });

const maxBytes = Math.min(L.maxStorageBufferBindingSize, L.maxBufferSize);
const capMem = Math.floor(maxBytes / (NP * 4));
const CAP = Math.max(1024, Math.min(+(qs.get('cap') || Infinity), Math.floor(N * N * 0.75), capMem));
if (N % 4) fail('n must be a multiple of 4');

// ---------- WGSL ----------
const TYPES = {
  prm: 'P', ph: 'vec4u', view: 'V',
  grid: 'array<u32>', f: 'array<vec4f>', f2: 'array<vec4f>', cells: 'array<Cell>', outb: 'array<f32>',
  h: 'array<f32>', w: 'array<vec4f>', freeL: 'array<u32>', deadL: 'array<u32>', births: 'array<vec4u>',
  ctr: 'array<atomic<u32>>', ind: 'array<u32>',
};
const HEAD = `
const EMPTY = 0xffffffffu;
const NO = ${NO}u; const NH = ${NH}u; const ROW4 = ${ROW / 4}u; const NPV = ${NPV}u;
const P1V = ${P1 / 4}u; const P2V = ${P2 / 4}u; const EMAX = ${EMAX};
struct Cell { e:f32, age:u32, diet:f32, aging:f32, mrate:f32, acted:u32, tr:f32, tg:f32, tb:f32, p0:f32, p1:f32, p2:f32 }
struct P { n:u32, cap:u32, seed:u32, nlin:u32, sunAmp:f32, sigma:f32, initFrac:f32, seasonT:f32,
           sa: array<vec4f, ${NSUN}>, sb: array<vec4f, ${NSUN}> }
struct V { off:vec2f, scale:f32, n:f32, res:vec2f, pad:vec2f }
var<private> rs: u32;
fn pcg(v: u32) -> u32 { let s = v * 747796405u + 2891336453u; let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
fn rf() -> f32 { rs = pcg(rs); return f32(rs >> 8u) / 16777216.0; }
fn rn() -> f32 { return (rf() + rf() + rf() + rf() - 2.0) * 1.732; }
fn rb(k: u32) -> u32 { return min(u32(rf() * f32(k)), k - 1u); }
fn tnh(x0: f32) -> f32 { let x = clamp(x0, -3.0, 3.0); let x2 = x * x; return clamp(x * (27.0 + x2) / (27.0 + 9.0 * x2), -1.0, 1.0); }
fn kin(a: vec3f, b: vec3f) -> bool { let d = a - b; return dot(d, d) < 0.0225; }
fn dirv(ox: f32, oy: f32) -> u32 { if (abs(ox) > abs(oy)) { return select(3u, 1u, ox > 0.0); } return select(0u, 2u, oy > 0.0); }
`;
function decl(binds) {
  return binds.map(([name, mode], i) => {
    const t = TYPES[name];
    if (mode === 'u') return `@group(0) @binding(${i}) var<uniform> ${name}: ${t};`;
    return `@group(0) @binding(${i}) var<storage, ${mode === 'r' ? 'read' : 'read_write'}> ${name}: ${t};`;
  }).join('\n');
}
const tagof = 'fn tagof(i: u32) -> vec3f { let c = cells[i]; return vec3f(c.tr, c.tg, c.tb); }';

const K = {};
K.field = [[['prm', 'u'], ['f', 'r'], ['f2', 'rw'], ['ctr', 'rw']], `
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) g: vec3u) {
  let n = prm.n; if (g.x >= n || g.y >= n) { return; }
  let x = g.x; let y = g.y; let nf = f32(n);
  let t = f32(atomicLoad(&ctr[10]));
  let c = f[y*n+x]; let l = f[y*n+(x+n-1u)%n]; let r = f[y*n+(x+1u)%n]; let u = f[((y+n-1u)%n)*n+x]; let d = f[((y+1u)%n)*n+x];
  var sun = 0.0012 * prm.sunAmp / 0.03;
  let s2 = 2.0 * prm.sigma * prm.sigma;
  for (var k = 0u; k < ${NSUN}u; k++) {
    let a = prm.sa[k]; let b = prm.sb[k];
    var cx = nf * fract(0.5 + 0.5 * sin(a.x + t * a.z));
    let cy = nf * fract(0.5 + 0.5 * cos(a.y + t * a.w));
    cx = (cx + t * a.z * 40.0) % nf;
    let amp = prm.sunAmp * b.y * max(0.5 + 0.5 * sin(t * 6.283 / prm.seasonT + b.x), 0.0);
    var dx = abs(f32(x) - cx); if (dx > nf * 0.5) { dx = nf - dx; }
    var dy = abs(f32(y) - cy); if (dy > nf * 0.5) { dy = nf - dy; }
    sun += amp * exp(-dx*dx/s2) * exp(-dy*dy/s2);
  }
  let rates = vec4f(0.12, 0.2, 0.2, 0.2); let decay = vec4f(0.997, 0.93, 0.93, 0.93);
  var o = (c + rates * (l + r + u + d - 4.0 * c)) * decay;
  o.x = min(o.x + sun, 2.0);
  f2[y*n+x] = o;
}`];

K.think = [[['prm', 'u'], ['grid', 'r'], ['f', 'r'], ['cells', 'r'], ['outb', 'rw'], ['h', 'rw'], ['w', 'r'], ['ctr', 'rw']], `
${tagof}
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) g: vec3u) {
  let n = prm.n; if (g.x >= n || g.y >= n) { return; }
  let x = g.x; let y = g.y; let s = y*n+x;
  let id = grid[s]; if (id == EMPTY) { return; }
  let step = atomicLoad(&ctr[10]);
  rs = pcg(s ^ pcg(step * 31u + prm.seed));
  let c = cells[id]; let me = vec3f(c.tr, c.tg, c.tb);
  atomicAdd(&ctr[4], 1u); atomicAdd(&ctr[8], u32(c.diet * 1000.0));
  let xm = (x+n-1u)%n; let xp = (x+1u)%n; let ym = (y+n-1u)%n; let yp = (y+1u)%n;
  var inp: array<vec4f, ROW4>;
  var a: array<f32, 24>;
  a[0] = c.e / EMAX; a[1] = min(f32(c.age) * c.aging, 4.0);
  let fc = f[s]; let fl = f[y*n+xm]; let fr = f[y*n+xp]; let fu = f[ym*n+x]; let fd = f[yp*n+x];
  a[2] = fc.x * 3.0; a[3] = (fr.x - fl.x) * 20.0; a[4] = (fd.x - fu.x) * 20.0;
  a[5] = fc.y * 4.0; a[6] = fc.z * 4.0; a[7] = fc.w * 4.0;
  a[8] = (fr.y - fl.y) * 10.0; a[9] = (fd.y - fu.y) * 10.0;
  a[10] = (fr.z - fl.z) * 10.0; a[11] = (fd.z - fu.z) * 10.0;
  a[12] = (fr.w - fl.w) * 10.0; a[13] = (fd.w - fu.w) * 10.0;
  let nb4 = array<u32, 4>(ym*n+x, y*n+xp, yp*n+x, y*n+xm);
  for (var j = 0u; j < 4u; j++) {
    let q = grid[nb4[j]];
    var v = 0.0;
    if (q != EMPTY) { v = select(-1.0, 1.0, kin(me, tagof(q))); }
    a[14u+j] = v;
  }
  let nb8 = array<u32, 8>(ym*n+xm, ym*n+x, ym*n+xp, y*n+xm, y*n+xp, yp*n+xm, yp*n+x, yp*n+xp);
  var kc = 0.0; var fcn = 0.0; var fe = 0.0;
  for (var j = 0u; j < 8u; j++) {
    let q = grid[nb8[j]];
    if (q != EMPTY) { if (kin(me, tagof(q))) { kc += 1.0; } else { fcn += 1.0; fe = max(fe, cells[q].e); } }
  }
  a[18] = kc / 8.0; a[19] = fcn / 8.0; a[20] = fe / EMAX; a[21] = c.diet;
  a[22] = rn() * 0.5; a[23] = sin(f32(step) * 6.283 / prm.seasonT);
  for (var i = 0u; i < 6u; i++) { inp[i] = vec4f(a[4u*i], a[4u*i+1u], a[4u*i+2u], a[4u*i+3u]); }
  let hb = id * NH;
  for (var j = 0u; j < NH; j++) { let k = 24u + j; inp[k/4u][k%4u] = h[hb+j]; }
  { let k = 24u + NH; inp[k/4u][k%4u] = 1.0; }
  let wb = id * NPV;
  var hn: array<vec4f, ${NH / 4}>;
  for (var j = 0u; j < NH; j++) {
    var acc = 0.0; let rb0 = wb + j * ROW4;
    for (var q = 0u; q < ROW4; q++) { acc += dot(w[rb0+q], inp[q]); }
    let v = tnh(acc); hn[j/4u][j%4u] = v; h[hb+j] = v;
  }
  let ob = id * NO;
  for (var k = 0u; k < NO; k++) {
    var acc = 0.0; let rb0 = wb + P1V + k * (NH / 4u);
    for (var q = 0u; q < NH / 4u; q++) { acc += dot(w[rb0+q], hn[q]); }
    acc += w[wb + P1V + P2V + k/4u][k%4u];
    outb[ob+k] = tnh(acc);
  }
}`];

K.act = [[['prm', 'u'], ['ph', 'u'], ['grid', 'rw'], ['f', 'rw'], ['cells', 'rw'], ['outb', 'rw'], ['freeL', 'r'], ['deadL', 'rw'], ['births', 'rw'], ['ctr', 'rw']], `
${tagof}
fn nb(s: u32, n: u32) -> array<u32, 4> { let x = s % n; let y = s / n;
  return array<u32, 4>(((y+n-1u)%n)*n+x, y*n+(x+1u)%n, ((y+1u)%n)*n+x, y*n+(x+n-1u)%n); }
fn kill(i: u32) { let d = atomicAdd(&ctr[3], 1u); deadL[d] = i; }
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let n = prm.n; let q4 = n / 4u; if (g.x >= q4 || g.y >= q4) { return; }
  let x = g.x * 4u + ph.x; let y = g.y * 4u + ph.y; let s = y*n+x;
  let id = grid[s]; if (id == EMPTY) { return; }
  let step = atomicLoad(&ctr[10]);
  if (cells[id].acted == step) { return; }
  rs = pcg(s ^ pcg(step * 16u + ph.z + prm.seed * 7919u));
  var c = cells[id]; c.acted = step; c.age += 1u;
  var o: array<f32, 12>; for (var k = 0u; k < NO; k++) { o[k] = outb[id*NO+k]; }
  let me = vec3f(c.tr, c.tg, c.tb); let dt = c.diet; var e = c.e;
  let n4 = nb(s, n);
  var fs = f[s];
  let take = fs.x * 0.5 * (1.0 - dt) * (1.0 - dt);
  fs.x -= take; e += take * 0.9;
  fs.y += max(o[4], 0.0) * 0.25; fs.z += max(o[5], 0.0) * 0.25; fs.w += max(o[6], 0.0) * 0.25;
  f[s] = fs;
  let sticky = o[7] > 0.0;
  if (sticky) {
    for (var j = 0u; j < 4u; j++) {
      let q = grid[n4[j]];
      if (q != EMPTY) { if (outb[q*NO+7u] > 0.0 && kin(me, tagof(q))) {
        let ge = cells[q].e; let d = (e - ge) * 0.25; e -= d; cells[q].e = ge + d;
      } }
    }
  }
  if (o[2] > 0.0 && dt > 0.05) {
    let pref = dirv(o[10], o[11]); let st = rb(4u); var tgt = 4u;
    for (var j = 0u; j < 5u; j++) {
      let d = select((st + j) % 4u, pref, j == 0u);
      let q = grid[n4[d]];
      if (q != EMPTY) { if (!kin(me, tagof(q))) { tgt = d; break; } }
    }
    if (tgt < 4u) {
      let vs = n4[tgt]; let v = grid[vs]; let vt = tagof(v);
      var def = 0.0;
      if (outb[v*NO+7u] > 0.0) {
        let vn = nb(vs, n);
        for (var j = 0u; j < 4u; j++) { let q = grid[vn[j]]; if (q != EMPTY) { if (outb[q*NO+7u] > 0.0 && kin(vt, tagof(q))) { def += 1.0; } } }
      }
      let ve = cells[v].e;
      let bite = min(0.4 * dt / (1.0 + 0.6 * def), ve);
      cells[v].e = ve - bite; e += bite * (0.45 + 0.4 * dt) - 0.003;
      atomicAdd(&ctr[7], 1u);
      if (ve - bite <= 0.0) { grid[vs] = EMPTY; cells[v].acted = step; kill(v); }
    }
  }
  var moved = false;
  if (o[3] > 0.0 && e > 0.7) {
    let pref = dirv(o[8], o[9]); let st = rb(4u); var tgt = 4u;
    for (var j = 0u; j < 5u; j++) { let d = select((st + j) % 4u, pref, j == 0u); if (grid[n4[d]] == EMPTY) { tgt = d; break; } }
    if (tgt < 4u) {
      let fc = atomicLoad(&ctr[1]);
      let fi = atomicAdd(&ctr[0], 1u);
      if (fi < fc) {
        let cid = freeL[fc - 1u - fi]; let cs = n4[tgt];
        e -= 0.1; e *= 0.5;
        grid[cs] = cid;
        var ch: Cell;
        ch.e = e; ch.age = 0u; ch.acted = step;
        let mr = clamp(c.mrate * exp(0.15 * rn()), 0.002, 0.08); ch.mrate = mr;
        ch.tr = clamp(c.tr + rn() * 0.012, 0.0, 1.0); ch.tg = clamp(c.tg + rn() * 0.012, 0.0, 1.0); ch.tb = clamp(c.tb + rn() * 0.012, 0.0, 1.0);
        ch.diet = clamp(dt + rn() * 0.02, 0.0, 1.0);
        ch.aging = clamp(c.aging * exp(0.1 * rn()), 0.0002, 0.02);
        cells[cid] = ch;
        for (var k = 0u; k < NO; k++) { outb[cid*NO+k] = 0.0; }
        let bi = atomicAdd(&ctr[2], 1u);
        births[bi] = vec4u(id, cid, bitcast<u32>(mr), pcg(rs ^ 0x9e3779b9u));
        moved = true;
      }
    }
  }
  var cur = s;
  if (!moved && max(abs(o[0]), abs(o[1])) > 0.3 && (!sticky || rf() < 0.1)) {
    let qq = n4[dirv(o[0], o[1])];
    if (grid[qq] == EMPTY) { grid[qq] = id; grid[s] = EMPTY; cur = qq; e -= 0.004; }
  }
  let ag = f32(c.age) * c.aging;
  e -= (0.004 + 0.004 * dt) * (1.0 + ag * ag);
  if (e <= 0.0) { grid[cur] = EMPTY; f[cur].x += 0.08; kill(id); c.e = 0.0; } else { c.e = min(e, EMAX); }
  cells[id] = c;
}`];

K.prep = [[['ctr', 'rw'], ['ind', 'rw']], `
@compute @workgroup_size(1) fn main() {
  let b = atomicLoad(&ctr[2]); let d = atomicLoad(&ctr[3]);
  ind[0] = min(b, 65535u); ind[1] = (b + 65534u) / 65535u; ind[2] = 1u;
  let dw = (d + 255u) / 256u;
  ind[3] = min(dw, 65535u); ind[4] = (dw + 65534u) / 65535u; ind[5] = 1u;
  atomicAdd(&ctr[5], b); atomicAdd(&ctr[6], d);
}`];

K.bcopy = [[['births', 'r'], ['w', 'rw'], ['h', 'rw'], ['ctr', 'rw']], `
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) l: vec3u) {
  let bi = wg.y * 65535u + wg.x; if (bi >= atomicLoad(&ctr[2])) { return; }
  let b = births[bi]; let src = b.x * NPV; let dst = b.y * NPV; let mr = bitcast<f32>(b.z);
  for (var j = l.x; j < NPV; j += 64u) {
    var v = w[src + j];
    rs = pcg(b.w ^ pcg(j));
    for (var c = 0u; c < 4u; c++) { if (rf() < mr) { v[c] += rn() * 0.2; } }
    w[dst + j] = v;
  }
  for (var j = l.x; j < NH; j += 64u) { h[b.y * NH + j] = 0.0; }
}`];

K.rebuild = [[['freeL', 'rw'], ['deadL', 'r'], ['ctr', 'rw']], `
@compute @workgroup_size(256) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) l: vec3u) {
  let i = (wg.y * 65535u + wg.x) * 256u + l.x;
  if (i >= atomicLoad(&ctr[3])) { return; }
  let fc = atomicLoad(&ctr[1]); let used = min(atomicLoad(&ctr[0]), fc);
  freeL[fc - used + i] = deadL[i];
}`];

K.finalize = [[['ctr', 'rw']], `
@compute @workgroup_size(1) fn main() {
  let fc = atomicLoad(&ctr[1]); let used = min(atomicLoad(&ctr[0]), fc);
  atomicStore(&ctr[1], fc - used + atomicLoad(&ctr[3]));
  atomicStore(&ctr[0], 0u); atomicStore(&ctr[2], 0u); atomicStore(&ctr[3], 0u);
  atomicStore(&ctr[11], atomicLoad(&ctr[4])); atomicStore(&ctr[12], atomicLoad(&ctr[8]));
  atomicStore(&ctr[4], 0u); atomicStore(&ctr[8], 0u);
  atomicAdd(&ctr[10], 1u);
}`];

K.initPlace = [[['prm', 'u'], ['grid', 'rw'], ['f', 'rw'], ['cells', 'rw'], ['deadL', 'rw'], ['ctr', 'rw']], `
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) g: vec3u) {
  let n = prm.n; if (g.x >= n || g.y >= n) { return; }
  let s = g.y * n + g.x;
  f[s] = vec4f(0.3, 0.0, 0.0, 0.0);
  rs = pcg(s ^ pcg(prm.seed * 0x632be5abu));
  grid[s] = EMPTY;
  if (rf() >= prm.initFrac) { return; }
  let id = atomicAdd(&ctr[9], 1u); if (id >= prm.cap) { return; }
  let lin = rb(prm.nlin);
  var r2 = pcg(lin * 9973u + prm.seed);
  var c: Cell;
  r2 = pcg(r2); c.tr = f32(r2 >> 8u) / 16777216.0;
  r2 = pcg(r2); c.tg = f32(r2 >> 8u) / 16777216.0;
  r2 = pcg(r2); c.tb = f32(r2 >> 8u) / 16777216.0;
  r2 = pcg(r2); let d0 = f32(r2 >> 8u) / 16777216.0;
  r2 = pcg(r2); c.diet = d0 * f32(r2 >> 8u) / 16777216.0;
  c.e = 0.6; c.age = rb(200u); c.aging = 0.001 + 0.003 * rf(); c.mrate = 0.01; c.acted = 0u;
  cells[id] = c; grid[s] = id; deadL[id] = lin;
}`];

K.initW = [[['prm', 'u'], ['w', 'rw'], ['deadL', 'r'], ['ctr', 'rw']], `
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) l: vec3u) {
  let id = wg.z * 65535u + wg.y; let j = wg.x * 64u + l.x;
  if (id >= min(atomicLoad(&ctr[9]), prm.cap) || j >= NPV) { return; }
  rs = pcg((deadL[id] * 0x9e3779b9u) ^ pcg(j + prm.seed * 131u));
  w[id * NPV + j] = vec4f(rn(), rn(), rn(), rn()) * 0.35;
}`];

K.initFree = [[['prm', 'u'], ['freeL', 'rw'], ['ctr', 'rw']], `
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g: vec3u) {
  let placed = min(atomicLoad(&ctr[9]), prm.cap); let nfree = prm.cap - placed;
  let i = g.x;
  if (i < nfree) { freeL[i] = prm.cap - 1u - i; }
  if (i == 0u) { atomicStore(&ctr[1], nfree); atomicStore(&ctr[10], 1u); }
}`];

const RENDER = `
${HEAD}
@group(0) @binding(0) var<uniform> view: V;
@group(0) @binding(1) var<storage, read> grid: array<u32>;
@group(0) @binding(2) var<storage, read> cells: array<Cell>;
@group(0) @binding(3) var<storage, read> f: array<vec4f>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)); return vec4f(p * 2.0 - 1.0, 0.0, 1.0); }
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let n = i32(view.n);
  let gp = floor(view.off + pos.xy * view.scale);
  let gx = ((i32(gp.x) % n) + n) % n; let gy = ((i32(gp.y) % n) + n) % n;
  let s = u32(gy * n + gx);
  let id = grid[s];
  var col: vec3f;
  if (id == EMPTY) {
    let e = min(f[s].x, 1.0);
    col = vec3f(243.0 - 10.0 * e, 238.0 - 4.0 * e, 224.0 - 30.0 * e);
  } else {
    let c = cells[id]; let d = c.diet;
    let k = (1.0 - 0.82 * d * sqrt(d)) * (0.75 + 0.25 * min(c.e / EMAX, 1.0));
    col = vec3f(35.0 + 185.0 * c.tr, 45.0 + 165.0 * c.tg, 30.0 + 160.0 * c.tb) * k;
  }
  return vec4f(clamp(col / 255.0, vec3f(0.0), vec3f(1.0)), 1.0);
}`;

// ---------- buffers ----------
const S = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, CS = GPUBufferUsage.COPY_SRC;
const mk = (size, usage = S) => device.createBuffer({ size: Math.max(16, Math.ceil(size / 16) * 16), usage });
const B = {
  prm: mk(32 + 2 * NSUN * 16, GPUBufferUsage.UNIFORM | CD),
  view: mk(32, GPUBufferUsage.UNIFORM | CD),
  grid: mk(N * N * 4), f: mk(N * N * 16, S | CD), f2: mk(N * N * 16, S | CS),
  cells: mk(CAP * 48), outb: mk(CAP * NO * 4), h: mk(CAP * NH * 4), w: mk(CAP * NP * 4),
  freeL: mk(CAP * 4), deadL: mk(CAP * 4), births: mk(CAP * 16),
  ctr: mk(64, S | CD | CS), ind: mk(32, S | GPUBufferUsage.INDIRECT),
};
const phases = [];
for (let p = 0; p < 16; p++) {
  const o = [0, 10, 5, 15, 2, 8, 7, 13, 1, 11, 4, 14, 3, 9, 6, 12][p];
  const b = mk(16, GPUBufferUsage.UNIFORM | CD);
  device.queue.writeBuffer(b, 0, new Uint32Array([o % 4, o >> 2, p, 0]));
  phases.push(b);
}
const readback = device.createBuffer({ size: 64, usage: GPUBufferUsage.MAP_READ | CD });

{
  let st = (SEED * 2654435761) >>> 0 || 1;
  const rnd = () => { st ^= st << 13; st >>>= 0; st ^= st >>> 17; st ^= st << 5; st >>>= 0; return st / 4294967296; };
  const buf = new ArrayBuffer(32 + 2 * NSUN * 16);
  const u = new Uint32Array(buf), fl = new Float32Array(buf);
  u[0] = N; u[1] = CAP; u[2] = SEED; u[3] = NLIN;
  fl[4] = SUN; fl[5] = N * 0.11; fl[6] = INIT; fl[7] = 1500;
  for (let k = 0; k < NSUN; k++) {
    const a = 8 + k * 4, b = 8 + NSUN * 4 + k * 4;
    fl[a] = rnd() * 6.283; fl[a + 1] = rnd() * 6.283; fl[a + 2] = 0.0003 + 0.0006 * rnd(); fl[a + 3] = 0.0003 + 0.0006 * rnd();
    fl[b] = rnd() * 6.283; fl[b + 1] = 0.5 + rnd();
  }
  device.queue.writeBuffer(B.prm, 0, buf);
}

// ---------- pipelines ----------
const P = {};
for (const [name, [binds, code]] of Object.entries(K)) {
  const module = device.createShaderModule({ code: HEAD + decl(binds) + code, label: name });
  const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' }, label: name });
  const bg = (extra = {}) => device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: binds.map(([b], i) => ({ binding: i, resource: { buffer: extra[b] || B[b] } })),
  });
  P[name] = { pipeline, bg: name === 'act' ? phases.map((ph) => bg({ ph })) : [bg()] };
}
const rmod = device.createShaderModule({ code: RENDER, label: 'render' });
// ?headless renders into an offscreen texture (for automated tests where canvas presentation is unavailable)
const HEADLESS = qs.has('headless');
const fmt = HEADLESS ? 'rgba8unorm' : navigator.gpu.getPreferredCanvasFormat();
let ctx = null, offTex = null;
if (!HEADLESS) { ctx = $('c').getContext('webgpu'); ctx.configure({ device, format: fmt, alphaMode: 'opaque' }); }
const rpipe = device.createRenderPipeline({
  layout: 'auto', vertex: { module: rmod, entryPoint: 'vs' },
  fragment: { module: rmod, entryPoint: 'fs', targets: [{ format: fmt }] }, primitive: { topology: 'triangle-list' },
});
const rbg = device.createBindGroup({ layout: rpipe.getBindGroupLayout(0), entries: [B.view, B.grid, B.cells, B.f].map((buffer, i) => ({ binding: i, resource: { buffer } })) });

const wg = (a, b) => Math.ceil(a / b);
function disp(pass, name, x, y = 1, z = 1, i = 0) { pass.setPipeline(P[name].pipeline); pass.setBindGroup(0, P[name].bg[i]); pass.dispatchWorkgroups(x, y, z); }

{
  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  disp(pass, 'initPlace', wg(N, 16), wg(N, 16));
  disp(pass, 'initW', wg(NPV, 64), Math.min(CAP, 65535), wg(CAP, 65535));
  disp(pass, 'initFree', wg(CAP, 256));
  pass.end();
  device.queue.submit([enc.finish()]);
}

function step(enc) {
  let pass = enc.beginComputePass();
  disp(pass, 'field', wg(N, 16), wg(N, 16));
  pass.end();
  enc.copyBufferToBuffer(B.f2, 0, B.f, 0, N * N * 16);
  pass = enc.beginComputePass();
  disp(pass, 'think', wg(N, 16), wg(N, 16));
  for (let p = 0; p < 16; p++) disp(pass, 'act', wg(N / 4, 8), wg(N / 4, 8), 1, p);
  disp(pass, 'prep', 1);
  pass.setPipeline(P.bcopy.pipeline); pass.setBindGroup(0, P.bcopy.bg[0]); pass.dispatchWorkgroupsIndirect(B.ind, 0);
  pass.setPipeline(P.rebuild.pipeline); pass.setBindGroup(0, P.rebuild.bg[0]); pass.dispatchWorkgroupsIndirect(B.ind, 12);
  disp(pass, 'finalize', 1);
  pass.end();
}

// ---------- view / input ----------
const canvas = $('c');
const view = { ox: 0, oy: 0, scale: 1 };
function resize() { const dpr = devicePixelRatio || 1; canvas.width = Math.floor(innerWidth * dpr); canvas.height = Math.floor(innerHeight * dpr); }
function fit() { resize(); const m = Math.min(canvas.width, canvas.height); view.scale = N / m; view.ox = -(canvas.width * view.scale - N) / 2; view.oy = -(canvas.height * view.scale - N) / 2; }
fit();
addEventListener('resize', () => { const cx = view.ox + canvas.width * view.scale / 2, cy = view.oy + canvas.height * view.scale / 2; resize(); view.ox = cx - canvas.width * view.scale / 2; view.oy = cy - canvas.height * view.scale / 2; });
canvas.addEventListener('wheel', (e) => {
  e.preventDefault(); const dpr = devicePixelRatio || 1; const px = e.offsetX * dpr, py = e.offsetY * dpr;
  const gx = view.ox + px * view.scale, gy = view.oy + py * view.scale;
  view.scale = Math.min(Math.max(view.scale * Math.exp(e.deltaY * 0.0015), 1 / 64), N / 64);
  view.ox = gx - px * view.scale; view.oy = gy - py * view.scale;
}, { passive: false });
let drag = null;
canvas.addEventListener('pointerdown', (e) => { drag = { x: e.clientX, y: e.clientY }; canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener('pointermove', (e) => { if (!drag) return; const dpr = devicePixelRatio || 1; view.ox -= (e.clientX - drag.x) * dpr * view.scale; view.oy -= (e.clientY - drag.y) * dpr * view.scale; drag = { x: e.clientX, y: e.clientY }; });
canvas.addEventListener('pointerup', () => { drag = null; });
canvas.addEventListener('dblclick', fit);

// ---------- controls ----------
let spf = +(qs.get('spf') || 2), paused = false;
const spfEl = $('spf'); spfEl.value = spf; $('spfv').textContent = spf;
spfEl.oninput = () => { spf = +spfEl.value; $('spfv').textContent = spf; };
$('pause').onclick = () => { paused = !paused; $('pause').textContent = paused ? 'play' : 'pause'; };
$('n').value = N; $('h').value = NH; $('seed').value = SEED;
$('go').onclick = () => { const u = new URL(location.href); u.searchParams.set('n', $('n').value); u.searchParams.set('h', $('h').value); u.searchParams.set('seed', $('seed').value); u.searchParams.set('spf', spf); location.href = u; };
addEventListener('keydown', (e) => { if (e.key === ' ' && e.target === document.body) { e.preventDefault(); $('pause').click(); } });

// ---------- loop ----------
let mapping = false, frames = 0, stepsDone = 0, t0 = performance.now(), sps = 0, lastStats = null;
const fmtN = (x) => x >= 1e9 ? (x / 1e9).toFixed(2) + 'B' : x >= 1e6 ? (x / 1e6).toFixed(2) + 'M' : x >= 1e3 ? (x / 1e3).toFixed(1) + 'k' : '' + x;
function showStats() {
  if (!lastStats) return;
  const c = lastStats; const pop = c[11];
  hud.textContent =
    `step ${c[10]}  ·  ${sps.toFixed(1)} steps/s\n` +
    `cells ${fmtN(pop)} / ${fmtN(CAP)}  ·  brain params ${fmtN(pop * NPE)}\n` +
    `births ${fmtN(c[5])}  deaths ${fmtN(c[6])}  bites ${fmtN(c[7])}\n` +
    `avg diet ${(pop ? c[12] / 1000 / pop : 0).toFixed(3)}  (0 = plant, 1 = predator)\n` +
    `grid ${N}²  ·  ${NI}→${NH}→${NO} rnn = ${NPE.toLocaleString()} params/cell`;
}
function target() {
  if (!HEADLESS) return ctx.getCurrentTexture();
  if (!offTex || offTex.width !== canvas.width || offTex.height !== canvas.height)
    offTex = device.createTexture({ size: [canvas.width, canvas.height], format: fmt, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  return offTex;
}
window.__snap = async () => {
  const w = offTex.width, h = offTex.height, bpr = Math.ceil(w * 4 / 256) * 256;
  const buf = device.createBuffer({ size: bpr * h, usage: GPUBufferUsage.MAP_READ | CD });
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture: offTex }, { buffer: buf, bytesPerRow: bpr }, [w, h]);
  device.queue.submit([enc.finish()]);
  await buf.mapAsync(GPUMapMode.READ);
  const src = new Uint8Array(buf.getMappedRange()); const img = new ImageData(w, h);
  for (let y = 0; y < h; y++) img.data.set(src.subarray(y * bpr, y * bpr + w * 4), y * w * 4);
  buf.unmap();
  const c2 = document.createElement('canvas'); c2.width = w; c2.height = h; c2.getContext('2d').putImageData(img, 0, 0);
  return c2.toDataURL('image/png');
};
let inflight = 0;
function frame() {
  if (inflight >= 2) { requestAnimationFrame(frame); return; }
  const enc = device.createCommandEncoder();
  if (!paused) { for (let i = 0; i < spf; i++) step(enc); stepsDone += spf; }
  device.queue.writeBuffer(B.view, 0, new Float32Array([view.ox, view.oy, view.scale, N, canvas.width, canvas.height, 0, 0]));
  const rp = enc.beginRenderPass({ colorAttachments: [{ view: target().createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0.95, 0.93, 0.88, 1] }] });
  rp.setPipeline(rpipe); rp.setBindGroup(0, rbg); rp.draw(3); rp.end();
  const doRead = !mapping && frames % 10 === 0;
  if (doRead) enc.copyBufferToBuffer(B.ctr, 0, readback, 0, 64);
  device.queue.submit([enc.finish()]);
  inflight++; device.queue.onSubmittedWorkDone().then(() => { inflight--; });
  if (doRead) {
    mapping = true;
    readback.mapAsync(GPUMapMode.READ).then(() => {
      lastStats = new Uint32Array(readback.getMappedRange().slice(0)); readback.unmap(); mapping = false;
      const now = performance.now(); if (now - t0 > 1000) { sps = stepsDone * 1000 / (now - t0); t0 = now; stepsDone = 0; }
      showStats();
      window.__stats = Array.from(lastStats);
    });
  }
  frames++;
  requestAnimationFrame(frame);
}
$('info').textContent = `max buffer ${(maxBytes / 2 ** 30).toFixed(2)} GiB → room for ${fmtN(CAP)} cells (${(CAP * NP * 4 / 2 ** 30).toFixed(2)} GiB of brains)`;
requestAnimationFrame(frame);
