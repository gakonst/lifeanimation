
use rayon::prelude::*;
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const NI: usize = 24;
const NH: usize = 32;
const NO: usize = 12;
const ROW: usize = 64; // NI + NH + 1 padded
const P1: usize = NH * ROW;
const P2: usize = NO * NH;
const NP: usize = P1 + P2 + NO;
const EMPTY: u32 = u32::MAX;
const EMAX: f32 = 3.0;
const TILE: usize = 64;
const NSUN: usize = 6;

#[derive(Clone, Copy)]
struct SP<T>(*mut T);
unsafe impl<T> Send for SP<T> {}
unsafe impl<T> Sync for SP<T> {}
impl<T> SP<T> {
    #[inline(always)]
    unsafe fn at(&self, i: usize) -> &mut T { &mut *self.0.add(i) }
    #[inline(always)]
    fn p(&self) -> *mut T { self.0 }
}

struct Rng(u64);
impl Rng {
    fn new(s: u64) -> Self { let mut r = Rng(s.wrapping_mul(0x9E3779B97F4A7C15) ^ 0xD1B54A32D192ED03); r.next(); r }
    #[inline(always)]
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0xa0761d6478bd642f);
        let t = (self.0 as u128).wrapping_mul((self.0 ^ 0xe7037ed1a0b428db) as u128);
        ((t >> 64) ^ t) as u64
    }
    #[inline(always)]
    fn f(&mut self) -> f32 { (self.next() >> 40) as f32 / 16777216.0 }
    #[inline(always)]
    fn n(&mut self) -> f32 {
        let a = self.next();
        let s = ((a & 0xffff) + ((a >> 16) & 0xffff) + ((a >> 32) & 0xffff) + (a >> 48)) as f32;
        (s / 65536.0 - 2.0) * 1.732
    }
    #[inline(always)]
    fn below(&mut self, n: u32) -> u32 { (((self.next() >> 32) * n as u64) >> 32) as u32 }
}

#[inline(always)]
fn tanh_f(x: f32) -> f32 {
    let x = x.clamp(-3.0, 3.0);
    let x2 = x * x;
    (x * (27.0 + x2) / (27.0 + 9.0 * x2)).clamp(-1.0, 1.0)
}

#[inline(always)]
fn dot<const N: usize>(a: &[f32], b: &[f32; N]) -> f32 {
    let a = &a[..N];
    let mut acc = [0f32; 16];
    for c in 0..N / 16 {
        for l in 0..16 { acc[l] += a[c * 16 + l] * b[c * 16 + l]; }
    }
    acc.iter().sum()
}

#[inline(always)]
fn kin(a: &[f32; 3], b: &[f32; 3]) -> bool {
    let d0 = a[0] - b[0]; let d1 = a[1] - b[1]; let d2 = a[2] - b[2];
    d0 * d0 + d1 * d1 + d2 * d2 < 0.0225
}

struct W {
    n: usize,
    cap: usize,
    grid: Vec<u32>,
    f: Vec<[f32; 4]>,
    f2: Vec<[f32; 4]>,
    energy: Vec<f32>,
    age: Vec<u32>,
    tag: Vec<[f32; 3]>,
    diet: Vec<f32>,
    aging: Vec<f32>,
    mrate: Vec<f32>,
    pos: Vec<u32>,
    acted: Vec<u32>,
    out: Vec<[f32; NO]>,
    h: Vec<[f32; NH]>,
    w: Vec<f32>,
    free: Vec<u32>,
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: usize = a[1].parse().unwrap();
    let cap: usize = a[2].parse().unwrap();
    let steps: u32 = a[3].parse().unwrap();
    let fe: u32 = a[4].parse().unwrap();
    let seed: u64 = a[5].parse().unwrap();
    let ds: usize = a.get(6).map(|s| s.parse().unwrap()).unwrap_or(1);
    let init_frac: f32 = std::env::var("INIT").ok().map(|s| s.parse().unwrap()).unwrap_or(0.05);
    let sun_amp: f32 = std::env::var("SUN").ok().map(|s| s.parse().unwrap()).unwrap_or(0.03);
    assert!(n % (2 * TILE) == 0);
    let nn = n * n;
    eprintln!("grid {}x{} cap {} params/cell {} threads {}", n, n, cap, NP, rayon::current_num_threads());
    let t0 = Instant::now();
    let mut wd = W {
        n, cap,
        grid: vec![EMPTY; nn],
        f: vec![[0.3, 0.0, 0.0, 0.0]; nn],
        f2: vec![[0.0; 4]; nn],
        energy: vec![0.0; cap], age: vec![0; cap], tag: vec![[0.0; 3]; cap], diet: vec![0.0; cap],
        aging: vec![0.0; cap], mrate: vec![0.0; cap], pos: vec![EMPTY; cap], acted: vec![0; cap],
        out: vec![[0.0; NO]; cap], h: vec![[0.0; NH]; cap],
        w: Vec::new(), free: Vec::new(),
    };
    wd.w = vec![0f32; cap * NP];
    eprintln!("alloc {:.1}s, brains {:.1} GB", t0.elapsed().as_secs_f32(), (cap * NP * 4) as f64 / 1e9);
    // seed population
    let mut rng = Rng::new(seed);
    let n0 = ((nn as f32) * init_frac) as usize;
    let n0 = n0.min(cap);
    let lineages = 4096usize;
    let mut proto: Vec<([f32; 3], f32)> = Vec::new();
    for _ in 0..lineages { proto.push(([rng.f(), rng.f(), rng.f()], rng.f() * rng.f())); }
    {
        let wp = SP(wd.w.as_mut_ptr());
        (0..lineages).into_par_iter().for_each(|l| {
            let mut r = Rng::new(seed ^ (l as u64 * 7919 + 13));
            let base = unsafe { std::slice::from_raw_parts_mut(wp.p().add(l * NP), NP) };
            for j in 0..NP { base[j] = r.n() * 0.35; }
        });
    }
    let mut placed = 0usize;
    while placed < n0 {
        let s = rng.below(nn as u32) as usize;
        if wd.grid[s] != EMPTY { continue; }
        let id = placed;
        let l = rng.below(lineages as u32) as usize;
        wd.grid[s] = id as u32; wd.pos[id] = s as u32;
        wd.energy[id] = 0.6; wd.age[id] = rng.below(200);
        wd.tag[id] = proto[l].0; wd.diet[id] = proto[l].1;
        wd.aging[id] = 0.001 + 0.003 * rng.f(); wd.mrate[id] = 0.01;
        if id >= lineages {
            let (lo, hi) = wd.w.split_at_mut(id * NP);
            hi[..NP].copy_from_slice(&lo[l * NP..l * NP + NP]);
        }
        placed += 1;
    }
    wd.free = (placed as u32..cap as u32).rev().collect();
    eprintln!("seeded {} cells in {:.1}s", placed, t0.elapsed().as_secs_f32());

    // suns
    let mut sun_ph = Vec::new();
    for _ in 0..NSUN { sun_ph.push([rng.f() * 6.283, rng.f() * 6.283, 0.0003 + 0.0006 * rng.f(), 0.0003 + 0.0006 * rng.f(), rng.f() * 6.283, 0.5 + rng.f()]); }
    let sigma = n as f32 * 0.11;
    let mut gx = vec![vec![0f32; n]; NSUN];
    let mut gy = vec![vec![0f32; n]; NSUN];
    let mut amp = [0f32; NSUN];

    let stdout = std::io::stdout();
    let mut outw = std::io::BufWriter::with_capacity(1 << 24, stdout.lock());
    let fw = n / ds;
    let mut frame = vec![0u8; fw * fw * 3];
    let (mut births, mut deaths, mut eats) = (0u64, 0u64, 0u64);
    let (mut tf, mut tt, mut ta, mut tr) = (0f64, 0f64, 0f64, 0f64);
    let tstart = Instant::now();
    let tiles_side = n / TILE;
    let season_t = 1500.0f32;

    for step in 1..=steps {
        // ---- fields
        let t1 = Instant::now();
        let tt_f = step as f32;
        for k in 0..NSUN {
            let p = sun_ph[k];
            let cx = n as f32 * (0.5 + 0.5 * (p[0] + tt_f * p[2]).sin()).fract();
            let cy = n as f32 * (0.5 + 0.5 * (p[1] + tt_f * p[3]).cos()).fract();
            let cx = (cx + tt_f * p[2] * 40.0) % n as f32;
            amp[k] = sun_amp * p[5] * (0.5 + 0.5 * (tt_f * 6.283 / season_t + p[4]).sin()).max(0.0);
            for i in 0..n {
                let mut dx = (i as f32 - cx).abs(); if dx > n as f32 / 2.0 { dx = n as f32 - dx; }
                let mut dy = (i as f32 - cy).abs(); if dy > n as f32 / 2.0 { dy = n as f32 - dy; }
                gx[k][i] = (-dx * dx / (2.0 * sigma * sigma)).exp();
                gy[k][i] = (-dy * dy / (2.0 * sigma * sigma)).exp();
            }
        }
        {
            let f = &wd.f;
            let gx = &gx; let gy = &gy; let amp = &amp;
            wd.f2.par_chunks_mut(n).enumerate().for_each(|(y, row)| {
                let ym = (y + n - 1) % n; let yp = (y + 1) % n;
                let mut gyk = [0f32; NSUN];
                for k in 0..NSUN { gyk[k] = gy[k][y] * amp[k]; }
                for x in 0..n {
                    let xm = (x + n - 1) % n; let xp = (x + 1) % n;
                    let c = f[y * n + x]; let l = f[y * n + xm]; let r = f[y * n + xp]; let u = f[ym * n + x]; let d = f[yp * n + x];
                    let mut sun = 0.0012 * sun_amp / 0.03;
                    for k in 0..NSUN { sun += gx[k][x] * gyk[k]; }
                    let mut o = [0f32; 4];
                    let rates = [0.12f32, 0.2, 0.2, 0.2];
                    let decay = [0.997f32, 0.93, 0.93, 0.93];
                    for ch in 0..4 {
                        let lap = l[ch] + r[ch] + u[ch] + d[ch] - 4.0 * c[ch];
                        o[ch] = (c[ch] + rates[ch] * lap) * decay[ch];
                    }
                    o[0] = (o[0] + sun).min(2.0);
                    row[x] = o;
                }
            });
        }
        std::mem::swap(&mut wd.f, &mut wd.f2);
        tf += t1.elapsed().as_secs_f64();

        // ---- alive list (spatial order)
        let t2 = Instant::now();
        let alive: Vec<u32> = wd.grid.par_chunks(n * 8).flat_map_iter(|c| c.iter().copied().filter(|&v| v != EMPTY).collect::<Vec<_>>()).collect();
        // ---- think
        {
            let grid = &wd.grid; let f = &wd.f; let tag = &wd.tag; let energy = &wd.energy; let age = &wd.age; let diet = &wd.diet; let aging = &wd.aging; let pos = &wd.pos; let w = &wd.w;
            let outp = SP(wd.out.as_mut_ptr()); let hp = SP(wd.h.as_mut_ptr());
            let season = (tt_f * 6.283 / season_t).sin();
            alive.par_chunks(1024).for_each(|ch| {
                let mut rng = Rng::new((step as u64) << 32 ^ ch[0] as u64);
                for &id in ch {
                    let id = id as usize;
                    let s = pos[id] as usize; let x = s % n; let y = s / n;
                    let xm = (x + n - 1) % n; let xp = (x + 1) % n; let ym = (y + n - 1) % n; let yp = (y + 1) % n;
                    let mut inp = [0f32; ROW];
                    let me = tag[id];
                    inp[0] = energy[id] / EMAX;
                    inp[1] = (age[id] as f32 * aging[id]).min(4.0);
                    let c = f[s];
                    let fl = f[y * n + xm]; let fr = f[y * n + xp]; let fu = f[ym * n + x]; let fd = f[yp * n + x];
                    inp[2] = c[0] * 3.0;
                    inp[3] = (fr[0] - fl[0]) * 20.0; inp[4] = (fd[0] - fu[0]) * 20.0;
                    for k in 0..3 { inp[5 + k] = c[k + 1] * 4.0; inp[8 + 2 * k] = (fr[k + 1] - fl[k + 1]) * 10.0; inp[9 + 2 * k] = (fd[k + 1] - fu[k + 1]) * 10.0; }
                    let nb4 = [ym * n + x, y * n + xp, yp * n + x, y * n + xm];
                    for (j, &q) in nb4.iter().enumerate() {
                        let g = grid[q];
                        inp[14 + j] = if g == EMPTY { 0.0 } else if kin(&me, &tag[g as usize]) { 1.0 } else { -1.0 };
                    }
                    let nb8 = [ym * n + xm, ym * n + x, ym * n + xp, y * n + xm, y * n + xp, yp * n + xm, yp * n + x, yp * n + xp];
                    let (mut kc, mut fc, mut fe_) = (0f32, 0f32, 0f32);
                    for &q in nb8.iter() {
                        let g = grid[q];
                        if g != EMPTY { let g = g as usize; if kin(&me, &tag[g]) { kc += 1.0 } else { fc += 1.0; fe_ = fe_.max(energy[g]); } }
                    }
                    inp[18] = kc / 8.0; inp[19] = fc / 8.0; inp[20] = fe_ / EMAX; inp[21] = diet[id];
                    inp[22] = rng.n() * 0.5; inp[23] = season;
                    let h = unsafe { hp.at(id) };
                    inp[NI..NI + NH].copy_from_slice(h);
                    inp[NI + NH] = 1.0;
                    let wb = &w[id * NP..id * NP + NP];
                    let mut hn = [0f32; NH];
                    for j in 0..NH { hn[j] = tanh_f(dot::<ROW>(&wb[j * ROW..], &inp)); }
                    let o = unsafe { outp.at(id) };
                    for k in 0..NO { o[k] = tanh_f(dot::<NH>(&wb[P1 + k * NH..], &hn) + wb[P1 + P2 + k]); }
                    *h = hn;
                }
            });
        }
        tt += t2.elapsed().as_secs_f64();

        // ---- act (tile checkerboard)
        let t3 = Instant::now();
        let free_idx = AtomicUsize::new(0);
        {
            let free = &wd.free;
            let grid = SP(wd.grid.as_mut_ptr()); let f = SP(wd.f.as_mut_ptr());
            let energy = SP(wd.energy.as_mut_ptr()); let age = SP(wd.age.as_mut_ptr()); let tag = SP(wd.tag.as_mut_ptr());
            let diet = SP(wd.diet.as_mut_ptr()); let aging = SP(wd.aging.as_mut_ptr()); let mrate = SP(wd.mrate.as_mut_ptr());
            let pos = SP(wd.pos.as_mut_ptr()); let acted = SP(wd.acted.as_mut_ptr()); let outp = SP(wd.out.as_mut_ptr());
            let hp = SP(wd.h.as_mut_ptr()); let wp = SP(wd.w.as_mut_ptr());
            let free_idx = &free_idx;
            let mut all_dead: Vec<u32> = Vec::new();
            for phase in 0..4 {
                let (px, py) = (phase % 2, phase / 2);
                let tiles: Vec<(usize, usize)> = (0..tiles_side / 2).flat_map(|a| (0..tiles_side / 2).map(move |b| (2 * a + px, 2 * b + py))).collect();
                let res: Vec<(Vec<u32>, u64, u64)> = tiles.par_iter().map(|&(tx, ty)| unsafe {
                    let mut rng = Rng::new(seed ^ ((step as u64) << 24) ^ ((tx * 1031 + ty) as u64) << 1);
                    let mut dead: Vec<u32> = Vec::new();
                    let (mut nb, mut ne) = (0u64, 0u64);
                    for yy in 0..TILE {
                        let y = ty * TILE + yy;
                        for xx in 0..TILE {
                            let x = tx * TILE + xx;
                            let s = y * n + x;
                            let id = *grid.at(s);
                            if id == EMPTY { continue; }
                            let id = id as usize;
                            if *acted.at(id) == step { continue; }
                            *acted.at(id) = step;
                            let o = *outp.at(id);
                            let me = *tag.at(id);
                            let dt = *diet.at(id);
                            let mut e = *energy.at(id);
                            *age.at(id) += 1;
                            let nb4 = [((y + n - 1) % n) * n + x, y * n + (x + 1) % n, ((y + 1) % n) * n + x, y * n + (x + n - 1) % n];
                            let dirv = |ox: f32, oy: f32| -> usize { if ox.abs() > oy.abs() { if ox > 0.0 { 1 } else { 3 } } else if oy > 0.0 { 2 } else { 0 } };
                            // photosynthesis
                            let fs = f.at(s);
                            let take = fs[0] * 0.5 * (1.0 - dt) * (1.0 - dt);
                            fs[0] -= take; e += take * 0.9;
                            for k in 0..3 { fs[k + 1] += o[4 + k].max(0.0) * 0.25; }
                            let sticky = o[7] > 0.0;
                            // adhesion: pool energy with sticky kin
                            if sticky {
                                for &q in nb4.iter() {
                                    let g = *grid.at(q);
                                    if g == EMPTY { continue; }
                                    let g = g as usize;
                                    if (*outp.at(g))[7] > 0.0 && kin(&me, &*tag.at(g)) {
                                        let ge = energy.at(g);
                                        let d = (e - *ge) * 0.25;
                                        e -= d; *ge += d;
                                    }
                                }
                            }
                            // predation
                            if o[2] > 0.0 && dt > 0.05 {
                                let pref = dirv(o[10], o[11]);
                                let mut tgt = usize::MAX;
                                let st = rng.below(4) as usize;
                                for j in 0..5 {
                                    let d = if j == 0 { pref } else { (st + j) % 4 };
                                    let g = *grid.at(nb4[d]);
                                    if g != EMPTY && !kin(&me, &*tag.at(g as usize)) { tgt = d; break; }
                                }
                                if tgt != usize::MAX {
                                    let vs = nb4[tgt];
                                    let v = *grid.at(vs) as usize;
                                    // victim's sticky kin defend
                                    let vx = vs % n; let vy = vs / n;
                                    let vn = [((vy + n - 1) % n) * n + vx, vy * n + (vx + 1) % n, ((vy + 1) % n) * n + vx, vy * n + (vx + n - 1) % n];
                                    let vt = *tag.at(v);
                                    let mut def = 0.0f32;
                                    if (*outp.at(v))[7] > 0.0 { for &q in vn.iter() { let g = *grid.at(q); if g != EMPTY && (*outp.at(g as usize))[7] > 0.0 && kin(&vt, &*tag.at(g as usize)) { def += 1.0; } } }
                                    let ve = energy.at(v);
                                    let bite = (0.4 * dt / (1.0 + 0.6 * def)).min(*ve);
                                    *ve -= bite; e += bite * (0.45 + 0.4 * dt); ne += 1;
                                    e -= 0.003;
                                    if *ve <= 0.0 {
                                        *grid.at(vs) = EMPTY; *pos.at(v) = EMPTY; *acted.at(v) = step; dead.push(v as u32);
                                    }
                                }
                            }
                            // division
                            let mut moved = false;
                            if o[3] > 0.0 && e > 0.7 {
                                let pref = dirv(o[8], o[9]);
                                let st = rng.below(4) as usize;
                                let mut tgt = usize::MAX;
                                for j in 0..5 { let d = if j == 0 { pref } else { (st + j) % 4 }; if *grid.at(nb4[d]) == EMPTY { tgt = d; break; } }
                                if tgt != usize::MAX {
                                    let fi = free_idx.fetch_add(1, Ordering::Relaxed);
                                    if fi < free.len() {
                                        let c = free[fi] as usize;
                                        let cs = nb4[tgt];
                                        e -= 0.1; let half = e * 0.5; e = half;
                                        *grid.at(cs) = c as u32; *pos.at(c) = cs as u32; *energy.at(c) = half; *age.at(c) = 0; *acted.at(c) = step;
                                        let mr = (*mrate.at(id) * (0.15 * rng.n()).exp()).clamp(0.002, 0.08);
                                        *mrate.at(c) = mr;
                                        let mut ct = me; for k in 0..3 { ct[k] = (ct[k] + rng.n() * 0.012).clamp(0.0, 1.0); }
                                        *tag.at(c) = ct;
                                        *diet.at(c) = (dt + rng.n() * 0.02).clamp(0.0, 1.0);
                                        *aging.at(c) = (*aging.at(id) * (0.1 * rng.n()).exp()).clamp(0.0002, 0.02);
                                        *hp.at(c) = [0.0; NH];
                                        *outp.at(c) = [0.0; NO];
                                        let src = std::slice::from_raw_parts(wp.p().add(id * NP), NP);
                                        let dst = std::slice::from_raw_parts_mut(wp.p().add(c * NP), NP);
                                        dst.copy_from_slice(src);
                                        let m = (mr * NP as f32) as u32 + (rng.f() < (mr * NP as f32).fract()) as u32;
                                        for _ in 0..m { let j = rng.below(NP as u32) as usize; dst[j] += rng.n() * 0.2; }
                                        nb += 1; moved = true;
                                    }
                                }
                            }
                            // movement
                            let mut cur = s;
                            if !moved && o[0].abs().max(o[1].abs()) > 0.3 && (!sticky || rng.f() < 0.1) {
                                let d = dirv(o[0], o[1]);
                                let q = nb4[d];
                                if *grid.at(q) == EMPTY { *grid.at(q) = id as u32; *grid.at(s) = EMPTY; *pos.at(id) = q as u32; cur = q; e -= 0.004; }
                            }
                            let a = *age.at(id) as f32 * *aging.at(id);
                            e -= (0.004 + 0.004 * dt) * (1.0 + a * a);
                            if e <= 0.0 {
                                *grid.at(cur) = EMPTY; *pos.at(id) = EMPTY; f.at(cur)[0] += 0.08; dead.push(id as u32);
                            } else { *energy.at(id) = e.min(EMAX); }
                        }
                    }
                    (dead, nb, ne)
                }).collect();
                for (d, b, e) in res { deaths += d.len() as u64; all_dead.extend(d); births += b; eats += e; }
            }
            let used = free_idx.load(Ordering::Relaxed).min(wd.free.len());
            let keep = wd.free.len() - used;
            // free list: pop from the start => rebuild
            let mut nf: Vec<u32> = wd.free[used..].to_vec();
            let _ = keep;
            nf.extend(all_dead);
            wd.free = nf;
        }
        ta += t3.elapsed().as_secs_f64();

        // ---- render
        if step % fe == 0 {
            let t4 = Instant::now();
            let grid = &wd.grid; let tag = &wd.tag; let diet = &wd.diet; let f = &wd.f; let energy = &wd.energy;
            frame.par_chunks_mut(fw * 3).enumerate().for_each(|(fy, row)| {
                for fx in 0..fw {
                    let mut acc = [0f32; 3];
                    for sy in 0..ds { for sx in 0..ds {
                        let s = (fy * ds + sy) * n + fx * ds + sx;
                        let g = grid[s];
                        let c = if g == EMPTY {
                            let e = f[s][0].min(1.0);
                            [243.0 - 10.0 * e, 238.0 - 4.0 * e, 224.0 - 30.0 * e]
                        } else {
                            let g = g as usize; let t = tag[g]; let d = diet[g];
                            let k = (1.0 - 0.82 * d * d.sqrt()) * (0.75 + 0.25 * (energy[g] / EMAX).min(1.0));
                            [(35.0 + 185.0 * t[0]) * k, (45.0 + 165.0 * t[1]) * k, (30.0 + 160.0 * t[2]) * k]
                        };
                        for i in 0..3 { acc[i] += c[i]; }
                    }}
                    let inv = 1.0 / (ds * ds) as f32;
                    for i in 0..3 { row[fx * 3 + i] = (acc[i] * inv).clamp(0.0, 255.0) as u8; }
                }
            });
            outw.write_all(&frame).unwrap();
            tr += t4.elapsed().as_secs_f64();
        }
        if step % 100 == 0 || step == 1 {
            let pop = alive.len();
            let md: f32 = alive.par_iter().map(|&i| wd.diet[i as usize]).sum::<f32>() / pop.max(1) as f32;
            let el = tstart.elapsed().as_secs_f64();
            eprintln!("step {} pop {} births {} deaths {} eats {} diet {:.3} sps {:.2} fields {:.1}ms think {:.1}ms act {:.1}ms render {:.1}ms",
                step, pop, births, deaths, eats, md, step as f64 / el, tf * 1e3 / step as f64, tt * 1e3 / step as f64, ta * 1e3 / step as f64, tr * 1e3 / step as f64);
            if pop == 0 { break; }
        }
    }
    outw.flush().unwrap();
    eprintln!("done in {:.1}s", tstart.elapsed().as_secs_f64());
}
