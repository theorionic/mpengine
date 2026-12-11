//! mpe: convert, run and benchmark memory-pool LMs on this device.
//!
//!   mpe convert <params.msgpack> --out <dir> [--config <cfg.json>] [--dtype bf16|f32] [--pool-dtype bf16|f32]
//!   mpe generate <dir> --prompt "text" --tokenizer tokenizer.json [-n 64] [--temperature 0.8 --top-p 0.95]
//!   mpe check <dir> --ref <reference dir>             (engine/tools/reference.py output)
//!   mpe bench-pool <dir> [--trace slots.u32] [--modes mmap,pread,direct] [--cold]
//!   mpe synth-pool <dir> --rows 4194304 --dim 256     (a random pool, for disk benchmarks)
//!
//! Load options (generate, check, bench-pool): --threads N (decode; default: the fastest cores),
//! --prefill-threads N (prompts; default: all cores), --pool-mode
//! ram|mmap|pread|direct|uring|uring-direct, --io-threads N, --cache-rows N,
//! --no-prefetch, --no-populate, --cold (drop the pool from the page cache first).

use anyhow::{bail, ensure, Context, Result};
use mpengine::format::{self, DType, PoolInfo};
use mpengine::pool::{self, Mode, Pool};
use mpengine::sample::Sampler;
use mpengine::{kernels, LoadOptions, Model};
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

struct Args {
    pos: Vec<String>,
    kv: HashMap<String, String>,
}

impl Args {
    fn parse() -> Result<Self> {
        let mut pos = Vec::new();
        let mut kv = HashMap::new();
        let mut it = std::env::args().skip(1).peekable();
        while let Some(a) = it.next() {
            if let Some(k) = a.strip_prefix("--").or_else(|| a.strip_prefix('-').filter(|k| k.len() == 1)) {
                let flag = matches!(k, "cold" | "no-prefetch" | "no-populate" | "all" | "quiet" | "spec-prefetch" | "no-overlap");
                let v = if flag { "1".to_string() } else { it.next().with_context(|| format!("--{k} needs a value"))? };
                kv.insert(k.to_string(), v);
            } else {
                pos.push(a);
            }
        }
        Ok(Args { pos, kv })
    }
    fn get(&self, k: &str) -> Option<&str> {
        self.kv.get(k).map(|s| s.as_str())
    }
    fn num<T: std::str::FromStr>(&self, k: &str, default: T) -> Result<T>
    where
        T::Err: std::fmt::Display,
    {
        match self.get(k) {
            Some(v) => v.parse().map_err(|e| anyhow::anyhow!("--{k} {v}: {e}")),
            None => Ok(default),
        }
    }
    fn flag(&self, k: &str) -> bool {
        self.kv.contains_key(k)
    }
    fn dir(&self) -> Result<PathBuf> {
        Ok(PathBuf::from(self.pos.get(1).context("missing model directory")?))
    }
}

fn pool_options(a: &Args) -> Result<pool::Options> {
    let d = pool::Options::default();
    Ok(pool::Options {
        mode: Mode::parse(a.get("pool-mode").unwrap_or(d.mode.name()))?,
        io_threads: a.num("io-threads", d.io_threads)?,
        cache_rows: a.num("cache-rows", d.cache_rows)?,
        prefetch: !a.flag("no-prefetch"),
    })
}

fn load(a: &Args) -> Result<Model> {
    let d = LoadOptions::default();
    let t0 = Instant::now();
    let m = Model::load(
        &a.dir()?,
        LoadOptions {
            threads: a.num("threads", d.threads)?,
            prefill_threads: a.num("prefill-threads", d.prefill_threads)?,
            spin: Duration::from_micros(a.num("spin-us", 200)?),
            pool: pool_options(a)?,
            populate: !a.flag("no-populate"),
            slab_rows: a.num("slab-rows", 0)?,
        },
    )?;
    let c = &m.cfg;
    eprintln!(
        "model: d{} x {} layers, vocab {}, memory layers {:?}, {} decode / {} prompt threads, kernels {}; loaded in {:.2} s",
        c.d_model,
        c.n_layers,
        c.vocab_size,
        c.memory_layers,
        m.tp.threads(),
        m.tp_prefill.threads(),
        kernels::isa(),
        t0.elapsed().as_secs_f64()
    );
    if let Some(p) = &m.pool {
        eprintln!("pool: {}", p.describe());
        if a.flag("cold") {
            p.drop_caches();
        }
    }
    if let Some(s) = &m.slabs {
        eprintln!(
            "slabs: {} layers x {} slabs x {} rows, {} per slab read, {:.0} KB per token and memory layer",
            s.info.layers,
            s.info.slabs,
            s.info.rows,
            if s.rows_read == 0 { "all rows".to_string() } else { format!("{} rows", s.rows_read) },
            s.bytes_per_read(c.slab_top_k) as f64 / 1024.0
        );
    }
    Ok(m)
}

fn convert(a: &Args) -> Result<()> {
    let src = PathBuf::from(a.pos.get(1).context("missing params file")?);
    let out = PathBuf::from(a.get("out").context("--out <dir>")?);
    let t0 = Instant::now();
    let m = format::convert(
        &src,
        a.get("config").map(Path::new),
        &out,
        DType::parse(a.get("dtype").unwrap_or("bf16"))?,
        DType::parse(a.get("pool-dtype").unwrap_or("bf16"))?,
    )?;
    let w = std::fs::metadata(out.join("weights.bin"))?.len();
    let p = std::fs::metadata(out.join("pool.bin")).map(|m| m.len()).unwrap_or(0);
    println!(
        "{}: {} tensors, weights {:.1} MB, pool {:.1} MB, temperature {:.3}, {:.1} s",
        out.display(),
        m.tensors.len(),
        w as f64 / 1e6,
        p as f64 / 1e6,
        m.temperature,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(feature = "tokenizer")]
type Tok = tokenizers::Tokenizer;
#[cfg(not(feature = "tokenizer"))]
type Tok = ();

fn tokenizer(a: &Args) -> Result<Option<Tok>> {
    let Some(path) = a.get("tokenizer") else { return Ok(None) };
    #[cfg(feature = "tokenizer")]
    return Ok(Some(tokenizers::Tokenizer::from_file(path).map_err(|e| anyhow::anyhow!("{path}: {e}"))?));
    #[cfg(not(feature = "tokenizer"))]
    bail!("built without the \"tokenizer\" feature: pass --tokens ({path})");
}

fn decode(tok: &Option<Tok>, ids: &[u32]) -> String {
    #[cfg(feature = "tokenizer")]
    if let Some(t) = tok {
        return t.decode(ids, false).unwrap_or_default();
    }
    let _ = tok;
    ids.iter().map(|i| format!("{i} ")).collect()
}

fn generate(a: &Args) -> Result<()> {
    let tok = tokenizer(a)?;
    let prompt: Vec<u32> = match (a.get("tokens"), a.get("prompt")) {
        (Some(t), _) => t.split(',').map(|s| s.trim().parse()).collect::<Result<_, _>>()?,
        (None, Some(p)) => {
            #[cfg(feature = "tokenizer")]
            {
                let t = tok.as_ref().context("--prompt needs --tokenizer")?;
                t.encode(p, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec()
            }
            #[cfg(not(feature = "tokenizer"))]
            bail!("built without the tokenizer: use --tokens ({p})")
        }
        _ => bail!("--prompt <text> or --tokens <ids>"),
    };
    ensure!(!prompt.is_empty(), "empty prompt");
    let m = load(a)?;
    let n_new: usize = a.num("n", 64)?;
    let n_new = n_new.min(m.cfg.max_len.saturating_sub(prompt.len()));
    let mut sampler = Sampler::new(
        a.num("temperature", 0.0)?,
        a.num("top-p", 1.0)?,
        a.num("top-k", 0)?,
        a.num("rep", 1.0)?,
        a.num("seed", 0)?,
    );
    let mut s = m.session();
    let n_mem = m.cfg.memory_layers.len();
    if a.get("trace").is_some() {
        s.trace = Some(vec![Vec::new(); n_mem]);
    }
    s.overlap_ffn = !a.flag("no-overlap");
    // --spec lead:width[,lead:width..]: predict memory layer L's rows at the input of layer L - lead
    if let Some(sp) = a.get("spec") {
        let arms = sp
            .split(',')
            .map(|x| {
                let (l, w) = x.split_once(':').unwrap_or((x, ""));
                Ok((l.parse()?, if w.is_empty() { m.cfg.top_k } else { w.parse()? }))
            })
            .collect::<Result<Vec<(usize, usize)>>>()?;
        ensure!(arms.iter().all(|&(_, w)| w >= m.cfg.top_k && w <= m.cfg.n_sub_keys), "spec width must be in top_k..n_sub_keys");
        s.spec = Some(mpengine::model::Spec::new(arms, a.flag("spec-prefetch"), n_mem));
    }
    let quiet = a.flag("quiet");
    let t0 = Instant::now();
    let mut logits = m.forward(&mut s, &prompt, false)?;
    let prefill = t0.elapsed().as_secs_f64();
    let prefill_t = s.timings.clone();
    let prefill_prof = mpengine::model::prof::take();
    let prefill_shapes = mpengine::model::prof::shapes();
    if !quiet {
        print!("{}", decode(&tok, &prompt));
    }
    let mut text = prompt.clone();
    let mut step_ms = Vec::new();
    s.timings = Default::default();
    if let Some(p) = &m.pool {
        p.stats.reset();
    }
    for i in 0..n_new {
        let next = sampler.pick(&logits, &text);
        text.push(next);
        if !quiet {
            // print the text decoded so far minus what was printed (BPE pieces join across tokens)
            let before = decode(&tok, &text[..text.len() - 1]);
            let after = decode(&tok, &text);
            print!("{}", after.get(before.len()..).unwrap_or(""));
            std::io::stdout().flush()?;
        }
        if i + 1 == n_new {
            break;
        }
        let t = Instant::now();
        logits = m.forward(&mut s, &[next], false)?;
        step_ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    println!();
    let mut sorted = step_ms.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mean = step_ms.iter().sum::<f64>() / step_ms.len().max(1) as f64;
    let pct = |p: f64| sorted.get(((sorted.len() as f64 - 1.0) * p).round() as usize).copied().unwrap_or(0.0);
    eprintln!(
        "prefill: {} tokens in {:.1} ms ({:.0} tok/s; pool wait {:.1} ms)",
        prompt.len(),
        prefill * 1e3,
        prompt.len() as f64 / prefill,
        prefill_t.pool_wait * 1e3
    );
    {
        let tm = &prefill_t;
        eprintln!(
            "  prefill: attention {:.1} ms, ffn {:.1}, routing {:.1}, pool read/mix {:.1}, waiting on the pool {:.1}, logits {:.1}",
            tm.attn * 1e3, tm.ffn * 1e3, tm.route * 1e3, tm.mem * 1e3, tm.pool_wait * 1e3, tm.logits * 1e3
        );
        if std::env::var_os("MPE_PROFILE").is_some() {
            let p: Vec<String> = prefill_prof.iter().map(|(n, ms)| format!("{n} {ms:.1}")).collect();
            eprintln!("  prefill by kind (ms): {}", p.join(", "));
            for l in &prefill_shapes {
                eprintln!("    {l}");
            }
            let p: Vec<String> = mpengine::model::prof::take().iter().map(|(n, ms)| format!("{n} {:.2}", ms / step_ms.len().max(1) as f64)).collect();
            eprintln!("  decode by kind (ms/token): {}", p.join(", "));
        }
    }
    if !step_ms.is_empty() {
        let n = step_ms.len() as f64;
        let tm = &s.timings;
        eprintln!(
            "decode: {} tokens, {:.2} ms/token ({:.1} tok/s), p50 {:.2} p99 {:.2} ms",
            step_ms.len(),
            mean,
            1e3 / mean,
            pct(0.5),
            pct(0.99)
        );
        eprintln!(
            "  per token: attention {:.2} ms, ffn {:.2}, routing {:.2}, pool read/mix {:.2}, waiting on the pool {:.2}, logits {:.2}",
            tm.attn / n * 1e3,
            tm.ffn / n * 1e3,
            tm.route / n * 1e3,
            tm.mem / n * 1e3,
            tm.pool_wait / n * 1e3,
            tm.logits / n * 1e3
        );
        if s.spec.is_some() {
            eprintln!("  speculative routing {:.2} ms/token", tm.spec / n * 1e3);
        }
    }
    if let Some(sp) = &s.spec {
        for (&(lead, width), &(hit, real, pred)) in sp.arms.iter().zip(&sp.hits) {
            eprintln!(
                "spec lead {lead} width {width}: {:.1}% of the rows read were predicted ({:.0} rows predicted per token per layer)",
                100.0 * hit as f64 / real.max(1) as f64,
                pred as f64 / (real.max(1) as f64 / (m.cfg.pool_heads * m.cfg.top_k) as f64)
            );
        }
    }
    if let Some(p) = &m.pool {
        eprintln!("pool (decode): {}", p.stats.summary());
    }
    if let (Some(path), Some(tr)) = (a.get("trace"), &s.trace) {
        // per memory layer, H * k slots per token, layers interleaved per token
        let per = m.cfg.pool_heads * m.cfg.top_k;
        let mut out = Vec::new();
        for t in 0..tr[0].len() / per {
            for l in tr {
                out.extend(l[t * per..(t + 1) * per].iter().flat_map(|v| v.to_le_bytes()));
            }
        }
        std::fs::write(path, out)?;
        eprintln!("trace: {} requests of {per} slots -> {path}", tr[0].len() / per * n_mem);
    }
    Ok(())
}

fn read_raw<T: Copy>(path: &Path) -> Result<Vec<T>> {
    let b = std::fs::read(path).with_context(|| format!("{}", path.display()))?;
    let n = b.len() / std::mem::size_of::<T>();
    let mut v = Vec::<T>::with_capacity(n);
    unsafe {
        std::ptr::copy_nonoverlapping(b.as_ptr(), v.as_mut_ptr() as *mut u8, n * std::mem::size_of::<T>());
        v.set_len(n);
    }
    Ok(v)
}

/// Compare with engine/tools/reference.py: logits and routing, for the whole
/// prompt at once and token by token through the KV cache.
fn check(a: &Args) -> Result<()> {
    let rdir = PathBuf::from(a.get("ref").context("--ref <dir>")?);
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(rdir.join("ref.json"))?)?;
    let tokens: Vec<u32> = meta["tokens"].as_array().context("ref.json: tokens")?.iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let want: Vec<f32> = read_raw(&rdir.join("ref_logits.f32"))?;
    let m = load(a)?;
    let v = m.cfg.vocab_size;
    ensure!(want.len() == tokens.len() * v, "reference logits shape");
    let report = |name: &str, got: &[f32]| -> (f64, f64) {
        let (mut max_err, mut max_ref, mut agree, mut ce) = (0f64, 0f64, 0usize, 0f64);
        for t in 0..tokens.len() {
            let (g, w) = (&got[t * v..(t + 1) * v], &want[t * v..(t + 1) * v]);
            for i in 0..v {
                max_err = max_err.max((g[i] - w[i]).abs() as f64);
                max_ref = max_ref.max(w[i].abs() as f64);
            }
            let am = |x: &[f32]| (0..v).fold(0, |b, i| if x[i] > x[b] { i } else { b });
            agree += (am(g) == am(w)) as usize;
            if t + 1 < tokens.len() {
                let m = g.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                let lse = m + g.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln();
                ce += lse - g[tokens[t + 1] as usize] as f64;
            }
        }
        println!(
            "{name}: max |logit error| {max_err:.2e} (logits up to {max_ref:.1}), same top-1 token {agree}/{}, next-token loss {:.4} (reference {:.4})",
            tokens.len(),
            ce / (tokens.len() - 1).max(1) as f64,
            meta["ce"].as_f64().unwrap_or(f64::NAN)
        );
        (max_err, agree as f64 / tokens.len() as f64)
    };
    // whole prompt in one call (prefill path)
    let mut s = m.session();
    let all = m.forward(&mut s, &tokens, true)?;
    let r1 = report("prefill", &all);
    let mut slot_ok = (0usize, 0usize);
    for (li, r) in m.cfg.memory_layers.iter().zip(&s.routing) {
        let ws: Vec<i32> = read_raw(&rdir.join(format!("ref_slots_{li}.i32")))?;
        let ww: Vec<f32> = read_raw(&rdir.join(format!("ref_weights_{li}.f32")))?;
        ensure!(ws.len() == r.slots.len(), "reference slots shape");
        let same = ws.iter().zip(&r.slots).filter(|(a, b)| **a as u32 == **b).count();
        let werr = ww.iter().zip(&r.weights).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!("  layer {li}: same pool slots {same}/{} ({:.2}%), max weight error {werr:.1e}", ws.len(), 100.0 * same as f64 / ws.len() as f64);
        slot_ok.0 += same;
        slot_ok.1 += ws.len();
    }
    // one token at a time
    let mut s = m.session();
    let mut step = Vec::with_capacity(want.len());
    for &t in &tokens {
        step.extend(m.forward(&mut s, &[t], false)?);
    }
    let r2 = report("decode", &step);
    let pd = all.iter().zip(&step).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    println!("prefill vs decode (different kernels, same math): max |logit difference| {pd:.2e}");
    if let Some(tol) = a.get("tol") {
        let tol: f64 = tol.parse()?;
        let slot_frac = slot_ok.0 as f64 / slot_ok.1.max(1) as f64;
        ensure!(r1.0 <= tol && r2.0 <= tol, "logit error above --tol {tol}");
        ensure!(slot_ok.1 == 0 || slot_frac >= a.num("min-slots", 0.999)?, "routing differs: {slot_frac:.4}");
        println!("ok (tol {tol})");
    }
    Ok(())
}

fn pool_info(dir: &Path) -> Result<PoolInfo> {
    if let Ok(b) = std::fs::read(dir.join("model.json")) {
        let m: format::Manifest = serde_json::from_slice(&b)?;
        return m.pool.context("model has no pool");
    }
    Ok(serde_json::from_slice(&std::fs::read(dir.join("pool.json")).context("no model.json or pool.json")?)?)
}

fn synth_pool(a: &Args) -> Result<()> {
    let dir = a.dir()?;
    let rows: usize = a.num("rows", 1 << 22)?;
    let dim: usize = a.num("dim", 256)?;
    let stride = format::row_stride(dim * 2);
    std::fs::create_dir_all(&dir)?;
    let mut w = std::io::BufWriter::with_capacity(1 << 22, std::fs::File::create(dir.join("pool.bin"))?);
    let mut x = 0x1234_5678_9abc_def0u64;
    let mut row = vec![0u8; stride];
    for _ in 0..rows {
        for j in 0..dim {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let v = ((x >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.1;
            row[2 * j..2 * j + 2].copy_from_slice(&kernels::f32_to_bf16(v).to_le_bytes());
        }
        w.write_all(&row)?;
    }
    w.flush()?;
    let info = PoolInfo { file: "pool.bin".into(), rows, dim, dtype: DType::Bf16, row_stride: stride };
    std::fs::write(dir.join("pool.json"), serde_json::to_string_pretty(&info)?)?;
    println!("{}: {rows} rows x {dim} bf16 ({:.2} GB)", dir.display(), (rows * stride) as f64 / 1e9);
    Ok(())
}

/// Latency of pool reads: one request at a time (request + wait back to back,
/// nothing to overlap with), from a recorded trace or uniform random slots.
fn bench_pool(a: &Args) -> Result<()> {
    let dir = a.dir()?;
    let info = pool_info(&dir)?;
    let per: usize = a.num("batch", 32)?;
    let n_req: usize = a.num("requests", 2000)?;
    let slots: Vec<u32> = match a.get("trace") {
        Some(t) => read_raw::<u32>(Path::new(t))?,
        None => {
            let mut x = a.num("seed", 1u64)? | 1;
            (0..n_req * per)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    (x % info.rows as u64) as u32
                })
                .collect()
        }
    };
    let reqs: Vec<&[u32]> = slots.chunks_exact(per).take(n_req).collect();
    let modes = a.get("modes").unwrap_or("mmap,pread,direct").to_string();
    let io_list = a.get("io-threads").unwrap_or("16").to_string();
    println!(
        "{} requests of {per} rows ({}), pool {} rows x {} ({:.2} GB), {}",
        reqs.len(),
        if a.get("trace").is_some() { "trace" } else { "uniform random" },
        info.rows,
        info.dim,
        (info.rows * info.row_stride) as f64 / 1e9,
        if a.flag("cold") { "cold start (page cache dropped)" } else { "warm" }
    );
    println!("{:<14} {:>4} {:>9} {:>9} {:>9} {:>9} {:>10} {:>8}", "mode", "io", "mean us", "p50 us", "p99 us", "rows/s", "MB read", "hit %");
    for mode in modes.split(',') {
        let mode = Mode::parse(mode)?;
        let ios: Vec<usize> = if matches!(mode, Mode::Pread | Mode::Direct) {
            io_list.split(',').map(|s| s.parse()).collect::<Result<_, _>>()?
        } else {
            vec![0]
        };
        for io in ios {
            let opts = pool::Options { mode, io_threads: io.max(1), cache_rows: a.num("cache-rows", 0)?, prefetch: !a.flag("no-prefetch") };
            let p = match Pool::open(&dir, &info, opts) {
                Ok(p) => p,
                Err(e) => {
                    println!("{:<14} skipped: {e:#}", mode.name());
                    continue;
                }
            };
            if a.flag("cold") {
                p.drop_caches();
            }
            let mut lat = Vec::with_capacity(reqs.len());
            let mut sink = vec![0f32; info.dim];
            let t_all = Instant::now();
            for r in &reqs {
                let t = Instant::now();
                let rows = p.fetch(r)?;
                // touch every row like the model's mix does (mmap faults happen here)
                for i in 0..rows.len() {
                    rows.axpy(&mut sink, 1e-3, i);
                }
                lat.push(t.elapsed().as_secs_f64() * 1e6);
            }
            let total = t_all.elapsed().as_secs_f64();
            std::hint::black_box(&sink);
            let mean = lat.iter().sum::<f64>() / lat.len() as f64;
            lat.sort_by(|a, b| a.total_cmp(b));
            let pct = |q: f64| lat[((lat.len() - 1) as f64 * q) as usize];
            let st = &p.stats;
            let g = |c: &std::sync::atomic::AtomicU64| c.load(std::sync::atomic::Ordering::Relaxed);
            let hit = if g(&st.unique) > 0 { format!("{:.1}", 100.0 * g(&st.cache_hits) as f64 / g(&st.unique) as f64) } else { "-".into() };
            let io_s = if io > 0 { io.to_string() } else { "-".into() };
            let mb = if g(&st.bytes_read) > 0 { format!("{:.1}", g(&st.bytes_read) as f64 / 1e6) } else { "-".into() };
            println!(
                "{:<14} {:>4} {:>9.1} {:>9.1} {:>9.1} {:>9.0} {:>10} {:>8}",
                mode.name(),
                io_s,
                mean,
                pct(0.5),
                pct(0.99),
                (reqs.len() * per) as f64 / total,
                mb,
                hit
            );
        }
    }
    Ok(())
}

/// The packed Q8 kernel on one thread, pinned to each CPU in turn: G
/// multiply-adds/s for a 4-token tile (prefill) and for one token (decode).
fn bench_kernels(a: &Args) -> Result<()> {
    let (rows, cols, toks): (usize, usize, usize) = (a.num("rows", 3072)?, a.num("cols", 768)?, a.num("tokens", 128)?);
    let iters: usize = a.num("iters", 5)?;
    let mut x = 1u64;
    let mut rnd = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 56) as i8
    };
    let nb = cols / 32;
    let w: Vec<i8> = (0..rows * cols).map(|_| rnd()).collect();
    let (w, ws) = mpengine::q8::pack(&w, &vec![0.01f32; rows * nb], rows, cols);
    let xq: Vec<i8> = (0..toks * cols).map(|_| rnd()).collect();
    let xs4 = vec![0.02f32; nb * 4];
    if let Some(n) = a.get("pool") {
        // the same work through the engine's thread pool (guided chunks of row groups)
        let tp = mpengine::threads::ThreadPool::new(n.parse()?, Duration::from_micros(200));
        let block = ((128usize << 10) / cols).clamp(8, 512) / 8 * 8;
        let mut best = f64::MAX;
        for _ in 0..iters {
            let t = Instant::now();
            tp.for_guided(rows, 16, 4, |lo, hi| {
                for blo in (lo..hi).step_by(block) {
                    for g in 0..toks / 4 {
                        let x4: [&[i8]; 4] = std::array::from_fn(|k| &xq[(4 * g + k) * cols..(4 * g + k + 1) * cols]);
                        for r in (blo..(blo + block).min(hi)).step_by(4) {
                            let mut o = [[0f32; 4]; 4];
                            mpengine::q8::group_dot::<4>(&w[r / 4 * nb * 128..(r / 4 + 1) * nb * 128], &ws[r / 4 * nb * 4..(r / 4 + 1) * nb * 4], x4, &xs4, &mut o);
                            std::hint::black_box(&o);
                        }
                    }
                }
            });
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!("pool of {n}: {:.1} G multiply-adds/s for {toks} tokens ({rows} x {cols})", (rows * cols * toks) as f64 / best / 1e9);
        return Ok(());
    }
    let ncpu = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let only: Option<usize> = a.get("cpu").map(|c| c.parse()).transpose()?;
    for cpu in (0..ncpu).filter(|c| only.is_none_or(|o| o == *c)) {
        let (tile, one) = std::thread::scope(|sc| {
            sc.spawn(|| {
                #[cfg(any(target_os = "linux", target_os = "android"))]
                unsafe {
                    let mut set: libc::cpu_set_t = std::mem::zeroed();
                    libc::CPU_SET(cpu, &mut set);
                    libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
                }
                let block = ((128usize << 10) / cols).clamp(8, 512) / 8 * 8;
                let run = |tokens: usize| {
                    let mut best = f64::MAX;
                    for _ in 0..iters {
                        let t = Instant::now();
                        for blo in (0..rows).step_by(block) {
                            for g in 0..tokens.div_ceil(4) {
                                for r in (blo..(blo + block).min(rows)).step_by(4) {
                                    let gw = &w[r / 4 * nb * 128..(r / 4 + 1) * nb * 128];
                                    let gs = &ws[r / 4 * nb * 4..(r / 4 + 1) * nb * 4];
                                    if tokens == 1 {
                                        let mut o = [[0f32; 4]; 1];
                                        mpengine::q8::group_dot::<1>(gw, gs, [&xq[..cols]], &xs4, &mut o);
                                        std::hint::black_box(&o);
                                    } else {
                                        let x4: [&[i8]; 4] = std::array::from_fn(|k| &xq[(4 * g + k) * cols..(4 * g + k + 1) * cols]);
                                        let mut o = [[0f32; 4]; 4];
                                        mpengine::q8::group_dot::<4>(gw, gs, x4, &xs4, &mut o);
                                        std::hint::black_box(&o);
                                    }
                                }
                            }
                        }
                        best = best.min(t.elapsed().as_secs_f64());
                    }
                    (rows * cols * tokens) as f64 / best / 1e9
                };
                (run(toks), run(1))
            })
            .join()
            .unwrap()
        });
        println!("cpu {cpu}: {tile:.1} G multiply-adds/s for {toks} tokens, {one:.1} for 1 token ({rows} x {cols}, {:.1} GB/s)", one * (1.0 + 4.0 / 32.0));
    }
    Ok(())
}

fn main() -> Result<()> {
    let a = Args::parse()?;
    match a.pos.first().map(|s| s.as_str()) {
        Some("convert") => convert(&a),
        Some("generate") => generate(&a),
        Some("check") => check(&a),
        Some("bench-pool") => bench_pool(&a),
        Some("synth-pool") => synth_pool(&a),
        Some("bench-kernels") => bench_kernels(&a),
        _ => {
            eprintln!("{}", include_str!("mpe.rs").lines().take_while(|l| l.starts_with("//!")).map(|l| l.trim_start_matches("//!").trim_start_matches(' ')).collect::<Vec<_>>().join("\n"));
            std::process::exit(2);
        }
    }
}
