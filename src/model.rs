//! The forward pass on CPU, step for step as memory_pool_model/model.py
//! computes it at inference (no dropout, no routing noise).
//!
//! Per layer:  x += attn(LN(x));  h = LN(x);
//!             y = ffn(h)                       (unless the pool replaced it)
//!             y += mem_out(read(h) * silu(mem_gate(h)))   (memory layers)
//!             x += y
//! In a memory layer the router runs first and its pool rows are requested
//! at once; the FFN and gate are computed while they are read.

use crate::format::{Config, DType, Manifest, TensorInfo, Q8_BLOCK};
use crate::kernels::{self, dot4_bf16, dot4_f32};
use crate::mmap::Mmap;
use crate::pool::{self, Pool};
use crate::slab::{Cache, CompressedAttn, Producer, SlabMem, Slabs};
use crate::threads::{SyncPtr, ThreadPool};
use anyhow::{bail, ensure, Context, Result};
use std::path::Path;
use std::time::{Duration, Instant};

/// Time per kind of work, summed over calls (MPE_PROFILE=1 prints it).
pub mod prof {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    pub const NAMES: [&str; 6] = ["matmul q8", "matmul f32/bf16", "quantize", "attention core", "layer norm", "gelu"];
    pub static NS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
    #[inline]
    pub fn time<R>(k: usize, f: impl FnOnce() -> R) -> R {
        let t = std::time::Instant::now();
        let r = f();
        NS[k].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        r
    }
    /// (rows, cols, tokens) -> (calls, ns), when MPE_PROFILE is set
    pub static SHAPES: std::sync::Mutex<std::collections::BTreeMap<(usize, usize, usize), (u64, u64)>> = std::sync::Mutex::new(std::collections::BTreeMap::new());
    pub fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("MPE_PROFILE").is_some())
    }
    pub fn shapes() -> Vec<String> {
        let mut m = SHAPES.lock().unwrap();
        let v = m.iter().map(|(&(r, c, t), &(n, ns))| {
            let ms = ns as f64 / 1e6 / n as f64;
            format!("{r}x{c} T={t}: {n} calls, {ms:.2} ms each, {:.1} GMAC/s", (r * c * t) as f64 / (ms * 1e6))
        }).collect();
        m.clear();
        v
    }
    pub struct Guard(usize, std::time::Instant);
    impl Guard {
        pub fn new(k: usize) -> Self {
            Guard(k, std::time::Instant::now())
        }
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            NS[self.0].fetch_add(self.1.elapsed().as_nanos() as u64, Relaxed);
        }
    }
    pub fn take() -> Vec<(&'static str, f64)> {
        NAMES.iter().zip(&NS).map(|(n, c)| (*n, c.swap(0, Relaxed) as f64 / 1e6)).collect()
    }
}

/// A weight matrix of `rows` output rows, `cols` inputs each.
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub dtype: DType,
    ptr: *const u8,
    /// Q8: one f32 scale per block of 32 values
    scales: *const f32,
}
unsafe impl Send for Mat {}
unsafe impl Sync for Mat {}

/// One token's input to a matrix (f32; the Q8 copy is in Acts).
#[derive(Clone, Copy)]
pub struct Act<'a> {
    pub f: &'a [f32],
}

/// Inputs of T tokens, quantized once if the matrix is Q8.
pub struct Acts<'a> {
    f: &'a [f32],
    q: Vec<i8>,
    /// block scales of each group of 4 tokens, [group][block][4] (a short
    /// last group repeats its last token)
    qs4: Vec<f32>,
    cols: usize,
}

impl<'a> Acts<'a> {
    pub fn new(tp: &ThreadPool, x: &'a [f32], cols: usize, quantize: bool) -> Self {
        if !quantize {
            return Acts { f: x, q: Vec::new(), qs4: Vec::new(), cols };
        }
        prof::time(2, || Self::quantized(tp, x, cols))
    }

    fn quantized(tp: &ThreadPool, x: &'a [f32], cols: usize) -> Self {
        let quantize = true;
        let (mut q, mut qs4) = (Vec::new(), Vec::new());
        if quantize {
            let t = x.len() / cols;
            let nb = cols / Q8_BLOCK;
            q = vec![0i8; x.len()];
            let mut qs = vec![0f32; x.len() / Q8_BLOCK];
            // tokens in parallel (prefill); each writes its own rows of q and qs
            let (qp, sp) = (SyncPtr(q.as_mut_ptr()), SyncPtr(qs.as_mut_ptr()));
            tp.for_chunks(t, 4, 1, |lo, hi| {
                let (qq, ss) = unsafe { (qp.slice(lo * cols, (hi - lo) * cols), sp.slice(lo * nb, (hi - lo) * nb)) };
                crate::format::quantize_q8(&x[lo * cols..hi * cols], qq, ss);
            });
            qs4 = vec![0f32; t.div_ceil(4) * nb * 4];
            for g in 0..t.div_ceil(4) {
                for b in 0..nb {
                    for k in 0..4 {
                        qs4[(g * nb + b) * 4 + k] = qs[(4 * g + k).min(t - 1) * nb + b];
                    }
                }
            }
        }
        Acts { f: x, q, qs4, cols }
    }
    pub fn tokens(&self) -> usize {
        self.f.len() / self.cols
    }
    pub fn get(&self, t: usize) -> Act<'_> {
        Act { f: &self.f[t * self.cols..(t + 1) * self.cols] }
    }
    fn q(&self, t: usize) -> &[i8] {
        &self.q[t * self.cols..(t + 1) * self.cols]
    }
}

impl Mat {
    fn row_bf16(&self, r: usize) -> &[u16] {
        unsafe { std::slice::from_raw_parts((self.ptr as *const u16).add(r * self.cols), self.cols) }
    }
    fn row_f32(&self, r: usize) -> &[f32] {
        unsafe { std::slice::from_raw_parts((self.ptr as *const f32).add(r * self.cols), self.cols) }
    }
    /// Q8: the whole tensor's packed int8 data and scales
    fn q8(&self) -> (&[i8], &[f32]) {
        let n = self.rows * self.cols;
        unsafe { (std::slice::from_raw_parts(self.ptr as *const i8, n), std::slice::from_raw_parts(self.scales, n / Q8_BLOCK)) }
    }
    /// out[r] = row r . x for r in lo..hi (f32 / bf16 matrices)
    pub fn rows_dot(&self, x: Act, lo: usize, hi: usize, out: &mut [f32]) {
        let mut r = lo;
        while r < hi {
            // the last group repeats row hi-1 when fewer than 4 rows are left
            let rr = [r, (r + 1).min(hi - 1), (r + 2).min(hi - 1), (r + 3).min(hi - 1)];
            let v = match self.dtype {
                DType::Bf16 => dot4_bf16(rr.map(|i| self.row_bf16(i)), x.f),
                DType::F32 => dot4_f32(rr.map(|i| self.row_f32(i)), x.f),
                DType::Q8 => unreachable!("Q8 matrices go through mat_forward"),
            };
            let n = (hi - r).min(4);
            out[r - lo..r - lo + n].copy_from_slice(&v[..n]);
            r += n;
        }
    }
    pub fn embedding(&self, tok: usize, out: &mut [f32]) {
        match self.dtype {
            DType::Bf16 => self.row_bf16(tok).iter().zip(out).for_each(|(&w, o)| *o = kernels::bf16_to_f32(w)),
            DType::F32 => out.copy_from_slice(self.row_f32(tok)),
            DType::Q8 => {
                let (q, s) = self.q8();
                crate::q8::unpack_row(q, s, self.cols, tok, out);
            }
        }
    }
    fn bytes_per_value(&self) -> usize {
        match self.dtype {
            DType::Q8 => 1,
            d => d.size(),
        }
    }
}

/// y[t, lo..hi] = W[lo..hi] x[t] (+ bias) for every token of `acts`.
/// Q8 runs groups of 4 rows against groups of 4 tokens; a task takes a
/// range of rows (guided: ranges shrink near the end, so a slow little core
/// never holds a big last piece) and runs every token through it, a block
/// of rows that fits in L2 at a time.
pub fn mat_forward(tp: &ThreadPool, w: &Mat, bias: Option<&[f32]>, acts: &Acts, lo: usize, hi: usize, y: &mut [f32]) {
    let t0 = std::time::Instant::now();
    prof::time(if w.dtype == DType::Q8 { 0 } else { 1 }, || mat_forward_(tp, w, bias, acts, lo, hi, y));
    if prof::on() {
        let ns = t0.elapsed().as_nanos() as u64;
        let mut m = prof::SHAPES.lock().unwrap();
        let e = m.entry((hi - lo, w.cols, acts.tokens())).or_insert((0, 0));
        e.0 += 1;
        e.1 += ns;
    }
}

fn mat_forward_(tp: &ThreadPool, w: &Mat, bias: Option<&[f32]>, acts: &Acts, lo: usize, hi: usize, y: &mut [f32]) {
    let (n_in, n_out) = (w.cols, w.rows);
    let t = acts.tokens();
    debug_assert_eq!(y.len(), t * n_out);
    let yp = SyncPtr(y.as_mut_ptr());
    let block = ((128 << 10) / (n_in * w.bytes_per_value())).clamp(8, 512) / 8 * 8;
    let b_at = |r: usize| bias.map_or(0.0, |b| b[r]);
    if w.dtype == DType::Q8 {
        assert!(lo % crate::q8::GROUP == 0 && hi % crate::q8::GROUP == 0, "Q8 rows split at groups of 4");
        let nb = n_in / Q8_BLOCK;
        let (q, s) = w.q8();
        tp.for_guided(hi - lo, 16, 4, |clo, chi| {
            let (clo, chi) = (clo + lo, chi + lo);
            for blo in (clo..chi).step_by(block) {
                let bhi = (blo + block).min(chi);
                for g in 0..t.div_ceil(4) {
                    let xs4 = &acts.qs4[g * nb * 4..(g + 1) * nb * 4];
                    let n = (t - 4 * g).min(4);
                    for r in (blo..bhi).step_by(4) {
                        let gi = r / 4;
                        let (gw, gs) = (&q[gi * nb * 128..(gi + 1) * nb * 128], &s[gi * nb * 4..(gi + 1) * nb * 4]);
                        let mut out = [[0f32; 4]; 4];
                        if n == 1 {
                            let mut o1 = [[0f32; 4]; 1];
                            crate::q8::group_dot::<1>(gw, gs, [acts.q(4 * g)], xs4, &mut o1);
                            out[0] = o1[0];
                        } else {
                            let x4 = std::array::from_fn(|k| acts.q((4 * g + k).min(t - 1)));
                            crate::q8::group_dot::<4>(gw, gs, x4, xs4, &mut out);
                        }
                        for (k, o) in out.iter().enumerate().take(n) {
                            let dst = unsafe { yp.slice((4 * g + k) * n_out + r, 4) };
                            for i in 0..4 {
                                dst[i] = o[i] + b_at(r + i);
                            }
                        }
                    }
                }
            }
        });
        return;
    }
    tp.for_guided(hi - lo, 16, 4, |clo, chi| {
        let (clo, chi) = (clo + lo, chi + lo);
        let mut tmp = [0f32; 512];
        for blo in (clo..chi).step_by(block) {
            let bhi = (blo + block).min(chi);
            for ti in 0..t {
                let out = &mut tmp[..bhi - blo];
                w.rows_dot(acts.get(ti), blo, bhi, out);
                let dst = unsafe { yp.slice(ti * n_out + blo, bhi - blo) };
                for (j, d) in dst.iter_mut().enumerate() {
                    *d = out[j] + b_at(blo + j);
                }
            }
        }
    });
}

pub struct Linear {
    pub w: Mat,
    pub b: &'static [f32],
}

impl Linear {
    /// y[t] = W x[t] + b for T = x.len() / cols tokens.
    pub fn forward(&self, tp: &ThreadPool, x: &[f32], y: &mut [f32]) {
        let acts = Acts::new(tp, x, self.w.cols, self.w.dtype == DType::Q8);
        mat_forward(tp, &self.w, Some(self.b), &acts, 0, self.w.rows, y);
    }
}

struct Norm {
    scale: &'static [f32],
    bias: &'static [f32],
}

struct MemLayer {
    router: Linear,
    gate: Linear,
    out: Linear,
}

enum Attn {
    Full { qkv: Linear, out: Linear },
    Compressed(Box<CompressedAttn>),
}

struct Layer {
    ln_attn: Norm,
    attn: Attn,
    ln_ffn: Norm,
    ffn: Option<(Linear, Linear)>,
    mem: Option<MemLayer>,
    slab: Option<SlabMem>,
}

pub struct LoadOptions {
    /// threads for decoding (one token at a time: bound by memory bandwidth,
    /// which the big cores alone already use up)
    pub threads: usize,
    /// threads for prompts (4+ tokens at once: bound by compute, every core helps)
    pub prefill_threads: usize,
    pub spin: Duration,
    pub pool: pool::Options,
    /// read all weights at load (no page faults on the first tokens)
    pub populate: bool,
    /// slab models: rows read per picked slab (0 = the whole slab)
    pub slab_rows: usize,
}

impl Default for LoadOptions {
    fn default() -> Self {
        LoadOptions {
            threads: fast_cores(),
            prefill_threads: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
            spin: Duration::from_micros(200),
            pool: pool::Options::default(),
            populate: true,
            slab_rows: 0,
        }
    }
}

pub struct Model {
    pub cfg: Config,
    pub manifest: Manifest,
    _weights: Mmap,
    embed: Mat,
    pos_embed: Option<&'static [f32]>,
    layers: Vec<Layer>,
    ln_final: Norm,
    sub_keys: &'static [f32],
    pub pool: Option<Pool>,
    pub slabs: Option<Slabs>,
    pub tp: ThreadPool,
    pub tp_prefill: ThreadPool,
}

/// Routing of one memory layer for T tokens.
pub struct Routing {
    pub slots: Vec<u32>,   // [T, H, k]
    pub weights: Vec<f32>, // [T, H, k]
}

/// Per-call timings (summed over calls), in seconds.
#[derive(Default, Clone, Debug)]
pub struct Timings {
    pub attn: f64,
    pub ffn: f64,
    pub route: f64,
    pub pool_wait: f64,
    pub mem: f64,
    pub logits: f64,
    /// speculative routing (and starting its reads)
    pub spec: f64,
}

/// One sequence's state: the KV cache and the position.
pub struct Session {
    k: Vec<f32>, // [layers, max_len, d]
    v: Vec<f32>,
    /// compressed attention's cache (k and v are then empty)
    pub cache: Cache,
    pub pos: usize,
    /// routing of every token so far, per memory layer (when recording)
    pub trace: Option<Vec<Vec<u32>>>,
    pub routing: Vec<Routing>,
    pub timings: Timings,
    /// speculative routing (prefetch and/or its hit rates); None = off
    pub spec: Option<Spec>,
    /// start a memory layer's pool reads before its FFN (false: after it, as
    /// in a model whose pool replaces the FFN, where nothing hides the reads)
    pub overlap_ffn: bool,
}

/// Speculative pool reads: memory layer L's router applied to the residual
/// stream at the input of layer L - lead (before L's attention for lead 0),
/// so its rows are read while the layers in between run.
pub struct Spec {
    /// (lead, width) pairs to predict with; width = rows per head (>= top_k)
    pub arms: Vec<(usize, usize)>,
    /// start reading the first arm's predictions (Pool::prefetch)
    pub prefetch: bool,
    pred: Vec<Vec<Vec<u32>>>, // [memory layer][arm] -> predicted slots of this call
    /// per arm: (true rows predicted, true rows, rows predicted)
    pub hits: Vec<(u64, u64, u64)>,
}

impl Spec {
    pub fn new(arms: Vec<(usize, usize)>, prefetch: bool, memory_layers: usize) -> Self {
        let n = arms.len();
        Spec { arms, prefetch, pred: vec![vec![Vec::new(); n]; memory_layers], hits: vec![(0, 0, 0); n] }
    }

    /// Score the predictions for memory layer `mi` against its real slots [T, per].
    fn score(&mut self, mi: usize, real: &[u32], t_n: usize, per: usize) {
        for (a, pred) in self.pred[mi].iter_mut().enumerate() {
            if pred.is_empty() {
                continue;
            }
            let pw = pred.len() / t_n;
            for t in 0..t_n {
                let p = &mut pred[t * pw..(t + 1) * pw];
                p.sort_unstable();
                let r = &real[t * per..(t + 1) * per];
                let hit = r.iter().filter(|x| p.binary_search(x).is_ok()).count();
                let h = &mut self.hits[a];
                h.0 += hit as u64;
                h.1 += per as u64;
                h.2 += pw as u64;
            }
            pred.clear();
        }
    }
}

impl Model {
    pub fn load(dir: &Path, opts: LoadOptions) -> Result<Self> {
        let manifest: Manifest = serde_json::from_slice(&std::fs::read(dir.join("model.json")).with_context(|| format!("{}/model.json", dir.display()))?)?;
        ensure!(manifest.format == crate::format::FORMAT, "model format {} (engine reads {})", manifest.format, crate::format::FORMAT);
        let weights = Mmap::open(&dir.join("weights.bin"))?;
        if opts.populate {
            weights.populate();
        }
        let cfg = manifest.config.clone();
        let base = weights.ptr();
        let len = weights.len();
        let info = |name: &str| -> Result<&TensorInfo> { manifest.tensors.get(name).with_context(|| format!("model.json: no tensor {name}")) };
        let check = |t: &TensorInfo, name: &str| -> Result<()> {
            let n: usize = t.shape.iter().product();
            let cols = *t.shape.last().unwrap_or(&1);
            ensure!(t.offset % 64 == 0 && t.offset + t.dtype.nbytes(n, cols.max(1)) <= len, "{name}: bad offset");
            Ok(())
        };
        let vec = |name: &str| -> Result<&'static [f32]> {
            let t = info(name)?;
            check(t, name)?;
            ensure!(t.dtype == DType::F32, "{name}: expected f32");
            let n = t.shape.iter().product();
            // the mapping lives as long as the model (kept in _weights)
            Ok(unsafe { std::slice::from_raw_parts(base.add(t.offset) as *const f32, n) })
        };
        let mat = |name: &str| -> Result<Mat> {
            let t = info(name)?;
            check(t, name)?;
            ensure!(t.shape.len() == 2, "{name}: not a matrix");
            let ptr = unsafe { base.add(t.offset) };
            let n = t.shape[0] * t.shape[1];
            let scales = if t.dtype == DType::Q8 { unsafe { ptr.add(crate::format::q8_scales_offset(n)) as *const f32 } } else { std::ptr::null() };
            Ok(Mat { rows: t.shape[0], cols: t.shape[1], dtype: t.dtype, ptr, scales })
        };
        let lin = |name: &str| -> Result<Linear> { Ok(Linear { w: mat(&format!("{name}.w"))?, b: vec(&format!("{name}.b"))? }) };
        let norm = |name: &str| -> Result<Norm> { Ok(Norm { scale: vec(&format!("{name}.scale"))?, bias: vec(&format!("{name}.bias"))? }) };
        let mut layers = Vec::new();
        for i in 0..cfg.n_layers {
            let l = format!("l{i}");
            let mem = cfg.is_memory_layer(i);
            let attn = if cfg.compressed() {
                let producer = match i % cfg.kv_share.max(1) {
                    0 => Some(Producer { pool: lin(&format!("{l}.kv_pool"))?, bias: vec(&format!("{l}.pool_bias"))?, norm: vec(&format!("{l}.entry_norm"))? }),
                    _ => None,
                };
                Attn::Compressed(Box::new(CompressedAttn {
                    producer,
                    local: lin(&format!("{l}.local"))?,
                    local_norm: vec(&format!("{l}.local_norm"))?,
                    query: lin(&format!("{l}.query"))?,
                    key_up: vec(&format!("{l}.key_up"))?,
                    value_up: vec(&format!("{l}.value_up"))?,
                    out: lin(&format!("{l}.out"))?,
                }))
            } else {
                Attn::Full { qkv: lin(&format!("{l}.qkv"))?, out: lin(&format!("{l}.out"))? }
            };
            layers.push(Layer {
                ln_attn: norm(&format!("{l}.ln_attn"))?,
                attn,
                ln_ffn: norm(&format!("{l}.ln_ffn"))?,
                slab: if cfg.is_slab_layer(i) {
                    Some(SlabMem {
                        query: lin(&format!("{l}.slab_query"))?,
                        router: lin(&format!("{l}.slab_router"))?,
                        bias: vec(&format!("{l}.slab_bias"))?,
                        gate: lin(&format!("{l}.mem_gate"))?,
                        out: lin(&format!("{l}.mem_out"))?,
                    })
                } else {
                    None
                },
                ffn: if !mem || cfg.memory_ffn { Some((lin(&format!("{l}.ffn_in"))?, lin(&format!("{l}.ffn_out"))?)) } else { None },
                mem: if mem {
                    Some(MemLayer { router: lin(&format!("{l}.router"))?, gate: lin(&format!("{l}.mem_gate"))?, out: lin(&format!("{l}.mem_out"))? })
                } else {
                    None
                },
            });
        }
        let has_pool = layers.iter().any(|l| l.mem.is_some());
        let pool = match (&manifest.pool, has_pool) {
            (Some(p), true) => Some(Pool::open(dir, p, opts.pool.clone())?),
            (None, true) => bail!("model has memory layers but no pool"),
            _ => None,
        };
        if let Some(p) = &pool {
            ensure!(p.dim == cfg.d_value && p.rows == cfg.pool_rows(), "pool shape");
        }
        let slabs = match &manifest.slab {
            Some(s) => Some(Slabs::open(dir, s.clone(), opts.slab_rows)?),
            None => None,
        };
        ensure!(slabs.is_some() == layers.iter().any(|l| l.slab.is_some()), "model.json: slab tables and slab layers differ");
        Ok(Model {
            slabs,
            embed: mat("embed")?,
            pos_embed: if cfg.pos_encoding == "learned" { Some(vec("pos_embed")?) } else { None },
            ln_final: norm("ln_final")?,
            sub_keys: if has_pool { vec("pool.sub_keys")? } else { &[] },
            layers,
            pool,
            tp: ThreadPool::new(opts.threads, opts.spin),
            tp_prefill: ThreadPool::new(opts.prefill_threads, opts.spin),
            cfg,
            manifest,
            _weights: weights,
        })
    }

    pub fn session(&self) -> Session {
        let n = if self.cfg.compressed() { 0 } else { self.cfg.n_layers * self.cfg.max_len * self.cfg.d_model };
        Session { k: vec![0.0; n], v: vec![0.0; n], cache: Cache::new(self.cfg.n_layers), pos: 0, trace: None, routing: Vec::new(), timings: Timings::default(), spec: None, overlap_ffn: true }
    }

    /// Run `tokens` (a prompt chunk, or one new token) after the session's
    /// position. Returns the logits of the last token, or of every token.
    pub fn forward(&self, s: &mut Session, tokens: &[u32], all_logits: bool) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let (d, t_n) = (cfg.d_model, tokens.len());
        ensure!(t_n > 0, "no tokens");
        ensure!(s.pos + t_n <= cfg.max_len, "context full: {} + {t_n} tokens > max_len {}", s.pos, cfg.max_len);
        let tp = self.pool_for(t_n);
        let mut x = vec![0f32; t_n * d];
        for (t, &tok) in tokens.iter().enumerate() {
            ensure!((tok as usize) < cfg.vocab_size, "token {tok} out of range");
            let xt = &mut x[t * d..(t + 1) * d];
            self.embed.embedding(tok as usize, xt);
            if let Some(pe) = self.pos_embed {
                let p = s.pos + t;
                xt.iter_mut().zip(&pe[p * d..(p + 1) * d]).for_each(|(a, b)| *a += b);
            }
        }
        let mut h = vec![0f32; t_n * d];
        let mut y = vec![0f32; t_n * d];
        s.routing.clear();
        for (li, layer) in self.layers.iter().enumerate() {
            if s.spec.is_some() {
                self.speculate(s, li, &x, t_n)?;
            }
            let t0 = Instant::now();
            norm_rows(tp, &layer.ln_attn, &x, &mut h, d);
            self.attention(s, li, layer, &h, &mut y)?;
            x.iter_mut().zip(&y).for_each(|(a, b)| *a += b);
            norm_rows(tp, &layer.ln_ffn, &x, &mut h, d);
            s.timings.attn += t0.elapsed().as_secs_f64();

            // memory layer: route and start the pool reads before the FFN
            let mut pending = None;
            if let Some(m) = &layer.mem {
                let t1 = Instant::now();
                let r = self.route(m, &h, t_n, cfg.top_k);
                let pool = self.pool.as_ref().unwrap();
                let mi = self.memory_index(li);
                if let Some(sp) = s.spec.as_mut() {
                    sp.score(mi, &r.slots, t_n, cfg.pool_heads * cfg.top_k);
                }
                if s.overlap_ffn {
                    pending = Some(pool.request(&r.slots)?);
                }
                if let Some(tr) = s.trace.as_mut() {
                    let k = self.memory_index(li);
                    tr[k].extend_from_slice(&r.slots);
                }
                s.routing.push(r);
                s.timings.route += t1.elapsed().as_secs_f64();
            }
            let t2 = Instant::now();
            y.fill(0.0);
            if let Some((fin, fout)) = &layer.ffn {
                let mut u = vec![0f32; t_n * fin.w.rows];
                fin.forward(tp, &h, &mut u);
                let up = SyncPtr(u.as_mut_ptr());
                prof::time(5, || tp.for_chunks(u.len(), 4096, 1, |lo, hi| {
                    kernels::gelu_inplace(unsafe { up.slice(lo, hi - lo) });
                }));
                fout.forward(tp, &u, &mut y);
            }
            s.timings.ffn += t2.elapsed().as_secs_f64();
            if layer.mem.is_some() && pending.is_none() {
                let r = s.routing.last().unwrap();
                pending = Some(self.pool.as_ref().unwrap().request(&r.slots)?);
            }
            if let (Some(m), Some(p)) = (&layer.mem, pending) {
                let t3 = Instant::now();
                let mw = m.gate.w.rows;
                let mut gate = vec![0f32; t_n * mw];
                m.gate.forward(tp, &h, &mut gate);
                let t4 = Instant::now();
                let rows = self.pool.as_ref().unwrap().wait(p)?;
                let waited = t4.elapsed().as_secs_f64();
                s.timings.pool_wait += waited;
                let r = s.routing.last().unwrap();
                let (hh, k, dv) = (cfg.pool_heads, cfg.top_k, cfg.d_value);
                let mut mem = vec![0f32; t_n * mw];
                let mp = SyncPtr(mem.as_mut_ptr());
                tp.run(t_n, |t| {
                    let out = unsafe { mp.slice(t * mw, mw) };
                    for head in 0..hh {
                        let acc = if cfg.pool_head_concat { &mut out[head * dv..(head + 1) * dv] } else { &mut out[..] };
                        for j in 0..k {
                            let i = (t * hh + head) * k + j;
                            rows.axpy(acc, r.weights[i], i);
                        }
                    }
                    let g = &gate[t * mw..(t + 1) * mw];
                    out.iter_mut().zip(g).for_each(|(o, &g)| *o *= kernels::silu(g));
                });
                drop(rows);
                let mut z = vec![0f32; t_n * d];
                m.out.forward(tp, &mem, &mut z);
                y.iter_mut().zip(&z).for_each(|(a, b)| *a += b);
                s.timings.mem += t3.elapsed().as_secs_f64() - waited;
            }
            if let Some(sm) = &layer.slab {
                let t3 = Instant::now();
                sm.forward(tp, cfg, self.slabs.as_ref().unwrap(), self.memory_index(li), &h, &mut y);
                s.timings.mem += t3.elapsed().as_secs_f64();
            }
            x.iter_mut().zip(&y).for_each(|(a, b)| *a += b);
        }
        let t5 = Instant::now();
        let first = if all_logits { 0 } else { t_n - 1 };
        let n = t_n - first;
        let mut hf = vec![0f32; n * d];
        norm_rows(tp, &self.ln_final, &x[first * d..], &mut hf, d);
        let v = cfg.vocab_size;
        let mut logits = vec![0f32; n * v];
        let lp = SyncPtr(logits.as_mut_ptr());
        let acts = Acts::new(tp, &hf, d, self.embed.dtype == DType::Q8);
        let _ = lp;
        mat_forward(tp, &self.embed, None, &acts, 0, v, &mut logits);
        s.timings.logits += t5.elapsed().as_secs_f64();
        s.pos += t_n;
        Ok(logits)
    }

    /// At the input of layer `li`: predict the rows of the memory layers
    /// `lead` layers ahead, and start reading them (first arm) if prefetching.
    fn speculate(&self, s: &mut Session, li: usize, x: &[f32], t_n: usize) -> Result<()> {
        let t0 = Instant::now();
        let d = self.cfg.d_model;
        let sp = s.spec.as_mut().unwrap();
        for (mi, &l) in self.cfg.memory_layers.iter().enumerate() {
            for (a, &(lead, width)) in sp.arms.iter().enumerate() {
                if l < lead || l - lead != li {
                    continue;
                }
                let layer = &self.layers[l];
                let mut h = vec![0f32; x.len()];
                norm_rows(self.pool_for(t_n), &layer.ln_ffn, x, &mut h, d);
                let r = self.route(layer.mem.as_ref().unwrap(), &h, t_n, width);
                if a == 0 && sp.prefetch {
                    self.pool.as_ref().unwrap().prefetch(&r.slots);
                }
                sp.pred[mi][a] = r.slots;
            }
        }
        s.timings.spec += t0.elapsed().as_secs_f64();
        Ok(())
    }

    /// The pool for a call of t_n tokens: prompts use every core, decoding the fast ones.
    pub fn pool_for(&self, t_n: usize) -> &ThreadPool {
        if t_n >= 4 {
            &self.tp_prefill
        } else {
            &self.tp
        }
    }

    fn memory_index(&self, layer: usize) -> usize {
        self.cfg.memory_layers.iter().filter(|&&l| l < layer).count()
    }

    fn attention(&self, s: &mut Session, li: usize, layer: &Layer, h: &[f32], out: &mut [f32]) -> Result<()> {
        let cfg = &self.cfg;
        let (d, nh) = (cfg.d_model, cfg.n_heads);
        let dh = d / nh;
        let t_n = h.len() / d;
        let tp = self.pool_for(h.len() / self.cfg.d_model);
        let (qkv_w, out_w) = match &layer.attn {
            Attn::Full { qkv, out } => (qkv, out),
            Attn::Compressed(a) => {
                a.forward(tp, cfg, li, s.pos, h, &mut s.cache, out);
                return Ok(());
            }
        };
        let mut qkv = vec![0f32; t_n * 3 * d];
        qkv_w.forward(tp, h, &mut qkv);
        let scale = 1.0 / (dh as f32).sqrt();
        let base = li * cfg.max_len * d;
        for t in 0..t_n {
            let p = s.pos + t;
            let row = &mut qkv[t * 3 * d..(t + 1) * 3 * d];
            if cfg.pos_encoding == "rope" {
                let (q, rest) = row.split_at_mut(d);
                rope(q, nh, p, cfg.rope_base);
                rope(&mut rest[..d], nh, p, cfg.rope_base);
            }
            s.k[base + p * d..base + (p + 1) * d].copy_from_slice(&row[d..2 * d]);
            s.v[base + p * d..base + (p + 1) * d].copy_from_slice(&row[2 * d..3 * d]);
        }
        let mut att = vec![0f32; t_n * d];
        let ap = SyncPtr(att.as_mut_ptr());
        let (kc, vc) = (&s.k[base..base + cfg.max_len * d], &s.v[base..base + cfg.max_len * d]);
        let pos0 = s.pos;
        let _t = prof::Guard::new(3);
        // one task per (head, group of 4 queries): scores by 4x4 tiles, then each
        // value row is read once for the group's queries. Decode (1 query, short
        // work) stays on this thread: a pool round costs more than the work.
        let groups = t_n.div_ceil(4);
        let task = |task: usize| {
            let (head, g) = (task % nh, task / nh);
            let (t0, tq) = (4 * g, (t_n - 4 * g).min(4));
            let n_max = pos0 + t0 + tq;
            let key = |j: usize| &kc[j * d + head * dh..j * d + (head + 1) * dh];
            SCRATCH.with(|sc| {
                let mut sc = sc.borrow_mut();
                sc.clear();
                sc.resize(4 * n_max + 4 * dh, 0.0);
                let (w, qb) = sc.split_at_mut(4 * n_max);
                for i in 0..4 {
                    let t = t0 + i.min(tq - 1);
                    for (o, v) in qb[i * dh..(i + 1) * dh].iter_mut().zip(&qkv[t * 3 * d + head * dh..t * 3 * d + (head + 1) * dh]) {
                        *o = v * scale;
                    }
                }
                let q4: [&[f32]; 4] = std::array::from_fn(|i| &qb[i * dh..(i + 1) * dh]);
                let mut j = 0;
                if tq == 1 {
                    while j + 4 <= n_max {
                        let v = kernels::dot4_f32([key(j), key(j + 1), key(j + 2), key(j + 3)], q4[0]);
                        w[j..j + 4].copy_from_slice(&v);
                        j += 4;
                    }
                } else {
                    while j + 4 <= n_max {
                        let s = kernels::tile4x4_f32(q4, [key(j), key(j + 1), key(j + 2), key(j + 3)]);
                        for i in 0..4 {
                            w[i * n_max + j..i * n_max + j + 4].copy_from_slice(&s[i]);
                        }
                        j += 4;
                    }
                }
                for jj in j..n_max {
                    for i in 0..tq {
                        w[i * n_max + jj] = kernels::dot_f32(q4[i], key(jj));
                    }
                }
                let n_ctx = |i: usize| pos0 + t0 + i + 1; // causal: query i sees keys 0..n_ctx(i)
                for i in 0..tq {
                    kernels::softmax_inplace(&mut w[i * n_max..i * n_max + n_ctx(i)]);
                }
                for jj in 0..n_max {
                    let v = &vc[jj * d + head * dh..jj * d + (head + 1) * dh];
                    for i in 0..tq {
                        if jj < n_ctx(i) {
                            let o = unsafe { ap.slice((t0 + i) * d + head * dh, dh) };
                            kernels::axpy_f32(o, w[i * n_max + jj], v);
                        }
                    }
                }
            });
        };
        if t_n == 1 && nh * (pos0 + 1) * dh < (1 << 16) {
            (0..nh).for_each(task);
        } else {
            tp.run(nh * groups, task);
        }
        drop(_t);
        out_w.forward(tp, &att, out);
        Ok(())
    }

    /// Product-key routing (MemoryPool.__call__ without noise): per head, the
    /// top-k sub-keys of each query half, then the top-k of their k*k sums.
    /// `k` is the model's top_k, or wider for speculative prefetch (the top-k
    /// of a wider search contains the model's top-k picks for the same query).
    fn route(&self, m: &MemLayer, h: &[f32], t_n: usize, k: usize) -> Routing {
        let cfg = &self.cfg;
        let (hh, n) = (cfg.pool_heads, cfg.n_sub_keys);
        let half = cfg.d_key / 2;
        let g_n = 2 * hh;
        let temperature = self.manifest.temperature;
        let mut q = vec![0f32; t_n * hh * cfg.d_key];
        let tp = self.pool_for(t_n);
        m.router.forward(tp, h, &mut q);
        // stage 1: [T, G] top-k sub-keys (scores desc, ties: lower index first, as lax.top_k)
        let mut sub_idx = vec![0u32; t_n * g_n * k];
        let mut sub_val = vec![0f32; t_n * g_n * k];
        let (ip, vp) = (SyncPtr(sub_idx.as_mut_ptr()), SyncPtr(sub_val.as_mut_ptr()));
        // one task per (codebook, group of 4 tokens): 4 queries x 4 sub-keys per tile
        let groups = t_n.div_ceil(4);
        tp.run(g_n * groups, |task| {
            let (g, tg) = (task % g_n, task / g_n);
            let (t0, tq) = (4 * tg, (t_n - 4 * tg).min(4));
            let mut qn = vec![0f32; 4 * half];
            let mut mult = [temperature; 4];
            for i in 0..4 {
                let t = t0 + i.min(tq - 1);
                let qg = &q[(t * g_n + g) * half..(t * g_n + g + 1) * half];
                let sq = qg.iter().map(|v| v * v).sum::<f32>() + 1e-6;
                let inv = 1.0 / sq.sqrt();
                qn[i * half..(i + 1) * half].iter_mut().zip(qg).for_each(|(o, v)| *o = v * inv);
                if cfg.router_query_scale {
                    mult[i] *= sq.sqrt() / (half as f32).sqrt();
                }
            }
            let q4: [&[f32]; 4] = std::array::from_fn(|i| &qn[i * half..(i + 1) * half]);
            let keys = &self.sub_keys[g * n * half..(g + 1) * n * half];
            let key = |j: usize| &keys[j * half..(j + 1) * half];
            let mut tops: Vec<TopK> = (0..tq).map(|_| TopK::new(k)).collect();
            let mut j = 0;
            while j + 4 <= n {
                let kk = [key(j), key(j + 1), key(j + 2), key(j + 3)];
                if tq == 1 {
                    let v = kernels::dot4_f32(kk, q4[0]);
                    for (jj, &x) in v.iter().enumerate() {
                        tops[0].push(x * mult[0], (j + jj) as u32);
                    }
                } else {
                    let sc = kernels::tile4x4_f32(q4, kk);
                    for (i, top) in tops.iter_mut().enumerate() {
                        for (jj, &x) in sc[i].iter().enumerate() {
                            top.push(x * mult[i], (j + jj) as u32);
                        }
                    }
                }
                j += 4;
            }
            for jj in j..n {
                for (i, top) in tops.iter_mut().enumerate() {
                    top.push(kernels::dot_f32(q4[i], key(jj)) * mult[i], jj as u32);
                }
            }
            for (i, top) in tops.iter().enumerate() {
                let off = ((t0 + i) * g_n + g) * k;
                let (iv, vv) = unsafe { (ip.slice(off, k), vp.slice(off, k)) };
                for (r, &(v, idx)) in top.items.iter().enumerate() {
                    vv[r] = v;
                    iv[r] = idx;
                }
            }
        });
        // stage 2: per (token, head) the top-k of the k*k candidate sums
        let mut slots = vec![0u32; t_n * hh * k];
        let mut weights = vec![0f32; t_n * hh * k];
        for th in 0..t_n * hh {
            let (a, b) = (th * 2 * k, th * 2 * k + k); // the head's two halves are codebooks 2h, 2h+1
            let mut top = TopK::new(k);
            for i in 0..k {
                for j in 0..k {
                    top.push(sub_val[a + i] + sub_val[b + j], (i * k + j) as u32);
                }
            }
            let mut w: Vec<f32> = top.items.iter().map(|x| x.0).collect();
            kernels::softmax_inplace(&mut w);
            for (r, &(_, f)) in top.items.iter().enumerate() {
                let (i, j) = (f as usize / k, f as usize % k);
                slots[th * k + r] = sub_idx[a + i] * n as u32 + sub_idx[b + j];
                weights[th * k + r] = w[r];
            }
        }
        Routing { slots, weights }
    }
}

fn norm_rows(tp: &ThreadPool, n: &Norm, x: &[f32], out: &mut [f32], d: usize) {
    prof::time(4, || {
        let t = x.len() / d;
        if t < 8 {
            return norm_rows_(n, x, out, d);
        }
        let op = SyncPtr(out.as_mut_ptr());
        tp.for_chunks(t, 4, 1, |lo, hi| norm_rows_(n, &x[lo * d..hi * d], unsafe { op.slice(lo * d, (hi - lo) * d) }, d));
    })
}

fn norm_rows_(n: &Norm, x: &[f32], out: &mut [f32], d: usize) {
    for (xr, or) in x.chunks(d).zip(out.chunks_mut(d)) {
        kernels::layer_norm(xr, n.scale, n.bias, or);
    }
}

/// Cores running at the highest clock (big.LITTLE phones: the big cores);
/// all cores when the clocks are equal or unknown.
pub fn fast_cores() -> usize {
    let n = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let freqs: Vec<u64> = (0..n)
        .filter_map(|c| std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq")).ok())
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    match freqs.iter().max() {
        Some(&m) if freqs.len() == n => freqs.iter().filter(|&&f| f == m).count(),
        _ => n,
    }
}

thread_local! {
    /// per-thread scratch for attention scores (the allocator is slow on phones)
    static SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Rotate pairs (i, i + dh/2) of each head by position * base^(-i / (dh/2)).
fn rope(x: &mut [f32], heads: usize, pos: usize, base: f32) {
    let dh = x.len() / heads;
    let half = dh / 2;
    for hd in x.chunks_mut(dh) {
        for i in 0..half {
            let inv = base.powf(-(i as f32) / half as f32);
            let (sin, cos) = (pos as f32 * inv).sin_cos();
            let (x1, x2) = (hd[i], hd[i + half]);
            hd[i] = x1 * cos - x2 * sin;
            hd[i + half] = x2 * cos + x1 * sin;
        }
    }
}

/// The k largest (score, index) pairs, sorted by score descending; among
/// equal scores the earlier pushed (lower index) one ranks first.
pub(crate) struct TopK {
    k: usize,
    pub(crate) items: Vec<(f32, u32)>,
}

impl TopK {
    pub(crate) fn new(k: usize) -> Self {
        TopK { k, items: Vec::with_capacity(k + 1) }
    }
    #[inline]
    pub(crate) fn push(&mut self, v: f32, i: u32) {
        if self.items.len() == self.k && v <= self.items[self.k - 1].0 {
            return;
        }
        let pos = self.items.partition_point(|x| x.0 >= v);
        self.items.insert(pos, (v, i));
        self.items.truncate(self.k);
    }
}
