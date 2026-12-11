//! The slab models (memory_pool_model: attn_kind "compressed", slab_slabs):
//! compressed attention over a small latent cache, and the slab memory.
//!
//! Attention: a producer layer turns every `m` tokens into one C-wide entry;
//! every layer of its group attends over those entries and over its own last
//! `swa` token latents. The per-head key / value projections are folded into
//! the query and the output, so the cache holds only the C-wide latents.
//!
//! Slab memory: a router picks slabs; the token attends over their rows,
//! either all of them, or only the `rows_read` rows an int8 copy of the keys
//! (in RAM) ranks highest, re-scored with their exact keys read from
//! slabs.bin. The second is the row-pool read for a model kept on disk.

use crate::format::{Config, SlabInfo};
use crate::kernels::{self, dot_f32};
use crate::mmap::Mmap;
use crate::model::{Linear, TopK};
use crate::threads::{SyncPtr, ThreadPool};
use anyhow::{ensure, Context, Result};
use std::path::Path;

pub struct Producer {
    /// [2C, d]: value latent, pooling logits
    pub pool: Linear,
    pub bias: &'static [f32], // [m, C]
    pub norm: &'static [f32], // [C]
}

pub struct CompressedAttn {
    pub producer: Option<Producer>,
    pub local: Linear, // [C, d]
    pub local_norm: &'static [f32],
    pub query: Linear,                  // [H dh, d]
    pub key_up: &'static [f32],         // [H, C - R, dh - R]
    pub value_up: &'static [f32],       // [H, dh, C]
    pub out: Linear,                    // [d, H dh]
}

/// One sequence's attention cache, per layer.
#[derive(Default)]
pub struct Cache {
    /// entries [N, C] (producer layers only)
    ent: Vec<Vec<f32>>,
    /// value latents and pooling logits [< m, 2C] of the unfinished block
    pend: Vec<Vec<f32>>,
    /// window latents of the last (up to swa - 1) tokens before this call
    win: Vec<Vec<f32>>,
}

impl Cache {
    pub fn new(layers: usize) -> Self {
        Cache { ent: vec![Vec::new(); layers], pend: vec![Vec::new(); layers], win: vec![Vec::new(); layers] }
    }

    /// Bytes held now (f32 latents).
    pub fn bytes(&self) -> usize {
        self.ent.iter().chain(&self.pend).chain(&self.win).map(|v| v.len() * 4).sum()
    }
}

/// Rotate pairs (i, i + R/2) of x [R] by position * inv[i].
fn rotate(x: &mut [f32], pos: usize, inv: &[f32]) {
    let half = inv.len();
    for i in 0..half {
        let (sin, cos) = (pos as f32 * inv[i]).sin_cos();
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * cos - b * sin;
        x[i + half] = b * cos + a * sin;
    }
}

fn rms_norm(x: &mut [f32], scale: &[f32]) {
    let r = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + 1e-6).sqrt();
    x.iter_mut().zip(scale).for_each(|(v, &s)| *v *= r * s);
}

/// x as an FP8 E4M3 number would hold it (round to nearest, ties to even).
fn e4m3(x: f32) -> f32 {
    let a = x.abs();
    if a == 0.0 {
        return 0.0;
    }
    let exp = (((a.to_bits() >> 23) as i32) - 127).max(-6);
    let step = f32::from_bits(((exp - 3 + 127) as u32) << 23);
    ((a / step).round_ties_even() * step).min(448.0).copysign(x)
}

/// The FP4 cache format: E2M1 values, one E4M3 scale per 16 channels.
fn fp4(x: &mut [f32]) {
    const STEPS: [(f32, f32); 7] = [(0.25, 0.5), (0.75, 0.5), (1.25, 0.5), (1.75, 0.5), (2.5, 1.0), (3.5, 1.0), (5.0, 2.0)];
    for block in x.chunks_mut(16) {
        let mut s = e4m3(block.iter().fold(0f32, |m, v| m.max(v.abs())) / 6.0);
        if s <= 0.0 {
            s = 1.0;
        }
        for v in block {
            let a = (v.abs() / s).min(6.0);
            let q: f32 = STEPS.iter().filter(|&&(t, _)| a > t).map(|&(_, st)| st).sum();
            *v = (q * s).copysign(*v);
        }
    }
}

fn fp8_row(x: &mut [f32]) {
    let s = x.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-12) / 448.0;
    x.iter_mut().for_each(|v| *v = e4m3(*v / s) * s);
}

impl CompressedAttn {
    /// out [T, d] = attention of layer `li` over h [T, d], tokens at `pos`..
    #[allow(clippy::too_many_arguments)]
    pub fn forward(&self, tp: &ThreadPool, cfg: &Config, li: usize, pos: usize, h: &[f32], cache: &mut Cache, out: &mut [f32]) {
        let (d, nh, c, r, m, w) = (cfg.d_model, cfg.n_heads, cfg.kv_latent, cfg.kv_rope_dim, cfg.kv_compress, cfg.kv_swa);
        let (dh, t_n) = (d / nh, h.len() / d);
        let n = dh - r;
        let inv = cfg.inv_freqs(r / 2);

        if let Some(p) = &self.producer {
            let mut kvz = vec![0f32; t_n * 2 * c];
            p.pool.forward(tp, h, &mut kvz);
            let pend = &mut cache.pend[li];
            pend.extend_from_slice(&kvz);
            let blocks = pend.len() / (2 * c * m);
            for b in 0..blocks {
                let blk = &pend[b * 2 * c * m..(b + 1) * 2 * c * m];
                let mut ent = vec![0f32; c];
                let mut wts = vec![0f32; m];
                for ch in 0..c {
                    for k in 0..m {
                        wts[k] = blk[k * 2 * c + c + ch] + p.bias[k * c + ch];
                    }
                    kernels::softmax_inplace(&mut wts);
                    ent[ch] = (0..m).map(|k| wts[k] * blk[k * 2 * c + ch]).sum();
                }
                rms_norm(&mut ent, p.norm);
                let j = cache.ent[li].len() / c;
                rotate(&mut ent[c - r..], j * m + m - 1, &inv);
                if cfg.kv_fp4 {
                    fp4(&mut ent);
                }
                cache.ent[li].extend_from_slice(&ent);
            }
            pend.drain(..blocks * 2 * c * m);
        }

        // this layer's window latents: the cached tail, then this call's
        let mut lv = vec![0f32; t_n * c];
        self.local.forward(tp, h, &mut lv);
        for (t, row) in lv.chunks_mut(c).enumerate() {
            rms_norm(row, self.local_norm);
            rotate(&mut row[c - r..], pos + t, &inv);
            if cfg.kv_fp8_window {
                fp8_row(row);
            }
        }
        let first = pos - cache.win[li].len() / c; // position of the first cached latent
        cache.win[li].extend_from_slice(&lv);

        let mut q = vec![0f32; t_n * d];
        self.query.forward(tp, h, &mut q);
        let scale = cfg.logit_scale() / (dh as f32).sqrt();
        for (t, row) in q.chunks_mut(d).enumerate() {
            for head in row.chunks_mut(dh) {
                rotate(&mut head[n..], pos + t, &inv);
                head.iter_mut().for_each(|v| *v *= scale);
            }
        }

        let (ent, win) = (&cache.ent[li - li % cfg.kv_share.max(1)], &cache.win[li]);
        let mut att = vec![0f32; t_n * d];
        let ap = SyncPtr(att.as_mut_ptr());
        tp.run(t_n * nh, |task| {
            let (t, head) = (task / nh, task % nh);
            let p = pos + t;
            let qh = &q[t * d + head * dh..t * d + (head + 1) * dh];
            let ku = &self.key_up[head * (c - r) * n..(head + 1) * (c - r) * n];
            let mut qf = Vec::with_capacity(c);
            qf.extend(ku.chunks_exact(n).map(|row| dot_f32(row, &qh[..n])));
            qf.extend_from_slice(&qh[n..]);
            // visible: entries complete by p, the last w latents up to p, and a sink (score 0, value 0)
            let ne = (p + 1) / m;
            let (lo, hi) = ((p + 1).saturating_sub(w), p + 1);
            let keys = || ent[..ne * c].chunks_exact(c).chain(win[(lo - first) * c..(hi - first) * c].chunks_exact(c));
            let mut s: Vec<f32> = keys().map(|k| dot_f32(&qf, k)).collect();
            s.push(0.0);
            kernels::softmax_inplace(&mut s);
            let mut lat = vec![0f32; c];
            for (k, &p) in keys().zip(&s) {
                kernels::axpy_f32(&mut lat, p, k);
            }
            let vu = &self.value_up[head * dh * c..(head + 1) * dh * c];
            let o = unsafe { ap.slice(t * d + head * dh, dh) };
            o.iter_mut().zip(vu.chunks_exact(c)).for_each(|(o, row)| *o = dot_f32(row, &lat));
        });
        self.out.forward(tp, &att, out);

        let keep = (w - 1) * c;
        let win = &mut cache.win[li];
        if win.len() > keep {
            win.drain(..win.len() - keep);
        }
    }
}

pub struct SlabMem {
    pub query: Linear,        // [d_key, d]
    pub router: Linear,       // [S, d]
    pub bias: &'static [f32], // [S]
    pub gate: Linear,
    pub out: Linear,
}

/// The slab tables: slabs.bin (mapped) and the int8 key copy (in RAM).
pub struct Slabs {
    map: Mmap,
    pub info: SlabInfo,
    keys_q8: Vec<i8>,
    key_scales: Vec<f32>,
    /// rows read per picked slab (0: the whole slab)
    pub rows_read: usize,
}

impl Slabs {
    pub fn open(dir: &Path, info: SlabInfo, rows_read: usize) -> Result<Self> {
        let map = Mmap::open(&dir.join("slabs.bin"))?;
        let total = info.layers * info.slabs * info.rows;
        ensure!(map.len() == total * info.row_bytes(), "slabs.bin size");
        let rows_read = if rows_read >= info.rows { 0 } else { rows_read };
        let (mut keys_q8, mut key_scales) = (Vec::new(), Vec::new());
        if rows_read > 0 {
            let raw = std::fs::read(dir.join("keys.q8")).context("keys.q8")?;
            ensure!(raw.len() == total * (info.d_key + 4), "keys.q8 size");
            let (q, s) = raw.split_at(total * info.d_key);
            keys_q8 = q.iter().map(|&b| b as i8).collect();
            key_scales = s.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            map.advise(libc::MADV_RANDOM);
        }
        Ok(Slabs { map, info, keys_q8, key_scales, rows_read })
    }

    /// Bytes of slab rows read per token and memory layer.
    pub fn bytes_per_read(&self, top_k: usize) -> usize {
        top_k * if self.rows_read == 0 { self.info.rows } else { self.rows_read } * self.info.row_bytes()
    }

    fn row(&self, i: usize) -> (&[u16], &[u16]) {
        let n = self.info.row_bytes();
        // rows are even-sized, so every row of the page-aligned map is u16-aligned
        let r = unsafe { std::slice::from_raw_parts(self.map.ptr().add(i * n) as *const u16, n / 2) };
        r.split_at(self.info.d_key)
    }

    /// o [d_value] = softmax(q . K / sqrt(d_key)) V over the rows of one slab (global slab id `s`).
    fn attend(&self, s: usize, q: &[f32], o: &mut [f32]) {
        let (rows, dk) = (self.info.rows, self.info.d_key);
        let ids: Vec<usize> = if self.rows_read == 0 {
            (s * rows..(s + 1) * rows).collect()
        } else {
            let mut sc: Vec<(f32, usize)> = (s * rows..(s + 1) * rows)
                .map(|i| {
                    let k = &self.keys_q8[i * dk..(i + 1) * dk];
                    (q.iter().zip(k).map(|(&a, &b)| a * b as f32).sum::<f32>() * self.key_scales[i], i)
                })
                .collect();
            sc.select_nth_unstable_by(self.rows_read - 1, |a, b| b.0.total_cmp(&a.0));
            sc.truncate(self.rows_read);
            let mut ids: Vec<usize> = sc.into_iter().map(|x| x.1).collect();
            ids.sort_unstable(); // read the file in order
            ids
        };
        let mut w = vec![0f32; ids.len()];
        for (wc, ic) in w.chunks_mut(4).zip(ids.chunks(4)) {
            let four = std::array::from_fn(|i| self.row(ic[i.min(ic.len() - 1)]).0);
            let v = kernels::dot4_bf16(four, q);
            wc.copy_from_slice(&v[..wc.len()]);
        }
        let scale = 1.0 / (dk as f32).sqrt();
        w.iter_mut().for_each(|v| *v *= scale);
        kernels::softmax_inplace(&mut w);
        for (&i, &p) in ids.iter().zip(&w) {
            kernels::axpy_bf16(o, p, self.row(i).1);
        }
    }
}

impl SlabMem {
    /// y[t] += out(read(h[t]) * silu(gate(h[t]))) for memory layer number `mi`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(&self, tp: &ThreadPool, cfg: &Config, slabs: &Slabs, mi: usize, h: &[f32], y: &mut [f32]) {
        let (d, dv, dk, k) = (cfg.d_model, slabs.info.d_value, slabs.info.d_key, cfg.slab_top_k);
        let (t_n, ns) = (h.len() / d, slabs.info.slabs);
        let mut q = vec![0f32; t_n * dk];
        self.query.forward(tp, h, &mut q);
        let mut logits = vec![0f32; t_n * ns];
        self.router.forward(tp, h, &mut logits);
        // pick by logit + balance bias; weigh by the clean logits
        let mut ids = vec![0usize; t_n * k];
        let mut wts = vec![0f32; t_n * k];
        for t in 0..t_n {
            let l = &logits[t * ns..(t + 1) * ns];
            let mut top = TopK::new(k);
            for (i, (&x, &b)) in l.iter().zip(self.bias).enumerate() {
                top.push(x + b, i as u32);
            }
            let w = &mut wts[t * k..(t + 1) * k];
            for (j, &(_, i)) in top.items.iter().enumerate() {
                ids[t * k + j] = i as usize;
                w[j] = l[i as usize];
            }
            kernels::softmax_inplace(w);
        }
        let mut o = vec![0f32; t_n * k * dv];
        let op = SyncPtr(o.as_mut_ptr());
        tp.run(t_n * k, |task| {
            let out = unsafe { op.slice(task * dv, dv) };
            let t = task / k;
            slabs.attend(mi * ns + ids[task], &q[t * dk..(t + 1) * dk], out);
        });
        let mut gate = vec![0f32; t_n * dv];
        self.gate.forward(tp, h, &mut gate);
        let mut mem = vec![0f32; t_n * dv];
        for t in 0..t_n {
            let m = &mut mem[t * dv..(t + 1) * dv];
            for j in 0..k {
                kernels::axpy_f32(m, wts[t * k + j], &o[(t * k + j) * dv..(t * k + j + 1) * dv]);
            }
            m.iter_mut().zip(&gate[t * dv..(t + 1) * dv]).for_each(|(a, &g)| *a *= kernels::silu(g));
        }
        let mut z = vec![0f32; t_n * d];
        self.out.forward(tp, &mem, &mut z);
        y.iter_mut().zip(&z).for_each(|(a, b)| *a += b);
    }
}
