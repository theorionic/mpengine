//! The engine's model directory, written once by `mpe convert`:
//!
//! ```text
//! <dir>/model.json   config, tensor index, pool layout
//! <dir>/weights.bin  backbone tensors, 64-byte aligned, laid out for the
//!                    kernels (matrices as [out, in] rows; q/k/v fused)
//! <dir>/pool.bin     pool value rows, one every `row_stride` bytes, so a
//!                    row never crosses a 4 KiB page: reading one row is
//!                    one page (or one 512-byte block with O_DIRECT)
//! ```
//!
//! Both .bin files are memory-mapped or read directly, never parsed.

use crate::kernels::f32_to_bf16;
use crate::msgpack;
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::{BufWriter, Write};
use std::path::Path;

/// The subset of the Python ModelConfig the forward pass needs.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    pub vocab_size: usize,
    pub max_len: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub ffn_mult: usize,
    #[serde(default = "yes")]
    pub use_memory: bool,
    #[serde(default)]
    pub memory_layers: Vec<usize>,
    #[serde(default)]
    pub memory_ffn: bool,
    #[serde(default)]
    pub n_sub_keys: usize,
    #[serde(default)]
    pub pool_heads: usize,
    #[serde(default)]
    pub d_key: usize,
    #[serde(default)]
    pub d_value: usize,
    #[serde(default)]
    pub top_k: usize,
    #[serde(default)]
    pub pool_head_concat: bool,
    #[serde(default = "min_t")]
    pub min_temperature: f32,
    #[serde(default = "max_t")]
    pub max_temperature: f32,
    #[serde(default)]
    pub router_query_scale: bool,
    #[serde(default = "learned")]
    pub pos_encoding: String,
    #[serde(default = "rope_base")]
    pub rope_base: f32,
    // YaRN scaling of the rotary frequencies for a longer context ("" = off)
    #[serde(default)]
    pub rope_scaling: String,
    #[serde(default)]
    pub rope_factor: f32,
    #[serde(default)]
    pub rope_orig_len: usize,
    #[serde(default = "beta_fast")]
    pub rope_beta_fast: f32,
    #[serde(default = "beta_slow")]
    pub rope_beta_slow: f32,
    #[serde(default = "auto")]
    pub rope_mscale: f32,
    // compressed attention (slab.rs); "" or "mha" = plain attention
    #[serde(default)]
    pub attn_kind: String,
    #[serde(default)]
    pub kv_latent: usize,
    #[serde(default)]
    pub kv_rope_dim: usize,
    #[serde(default)]
    pub kv_share: usize,
    #[serde(default)]
    pub kv_compress: usize,
    #[serde(default)]
    pub kv_swa: usize,
    #[serde(default)]
    pub kv_fp4: bool,
    #[serde(default)]
    pub kv_fp8_window: bool,
    #[serde(default)]
    pub kv_head_proj: bool,
    #[serde(default)]
    pub kv_qk_norm: bool,
    #[serde(default)]
    pub idx_topk: usize,
    // slab memory (slab.rs); slab_slabs = 0: none
    #[serde(default)]
    pub slab_slabs: usize,
    #[serde(default)]
    pub slab_rows: usize,
    #[serde(default)]
    pub slab_top_k: usize,
    #[serde(default)]
    pub slab_per_layer: bool,
}

fn yes() -> bool {
    true
}
fn min_t() -> f32 {
    10.0
}
fn max_t() -> f32 {
    100.0
}
fn learned() -> String {
    "learned".into()
}
fn rope_base() -> f32 {
    10000.0
}
fn beta_fast() -> f32 {
    32.0
}
fn beta_slow() -> f32 {
    1.0
}
fn auto() -> f32 {
    -1.0
}

impl Config {
    pub fn is_memory_layer(&self, i: usize) -> bool {
        self.use_memory && self.memory_layers.contains(&i)
    }
    pub fn pool_rows(&self) -> usize {
        self.n_sub_keys * self.n_sub_keys
    }
    pub fn is_slab_layer(&self, i: usize) -> bool {
        self.slab_slabs > 0 && self.memory_layers.contains(&i)
    }
    pub fn compressed(&self) -> bool {
        self.attn_kind == "compressed"
    }
    fn yarn(&self) -> bool {
        self.rope_scaling == "yarn" && self.rope_factor != 1.0
    }
    /// Inverse rotary frequencies of 2 * half channels (attention.rope_freqs).
    pub fn inv_freqs(&self, half: usize) -> Vec<f32> {
        (0..half)
            .map(|i| {
                let inv = self.rope_base.powf(-(i as f32) / half as f32);
                if !self.yarn() {
                    return inv;
                }
                let turns = self.rope_orig_len as f32 * inv / (2.0 * std::f32::consts::PI);
                let keep = ((turns - self.rope_beta_slow) / (self.rope_beta_fast - self.rope_beta_slow)).clamp(0.0, 1.0);
                inv / self.rope_factor * (1.0 - keep) + inv * keep
            })
            .collect()
    }
    /// YaRN's factor on the attention logits (attention.logit_scale).
    pub fn logit_scale(&self) -> f32 {
        if !self.yarn() {
            1.0
        } else if self.rope_mscale >= 0.0 {
            self.rope_mscale
        } else {
            (0.1 * self.rope_factor.ln() + 1.0).powi(2)
        }
    }
    /// Width of one pool read (heads summed, or concatenated).
    pub fn mem_width(&self) -> usize {
        if self.pool_head_concat {
            self.pool_heads * self.d_value
        } else {
            self.d_value
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DType {
    F32,
    Bf16,
    /// int8 in blocks of `Q8_BLOCK` values along a row, one f32 scale per
    /// block, rows packed in groups of 4 (see q8.rs); the scales follow
    /// the int8 data of the tensor
    Q8,
}

pub const Q8_BLOCK: usize = 32;

impl DType {
    /// Bytes per value (pool rows and f32 / bf16 tensors; not Q8).
    pub fn size(self) -> usize {
        match self {
            DType::F32 => 4,
            DType::Bf16 => 2,
            DType::Q8 => 1,
        }
    }
    /// Bytes of a tensor of `n` values (rows of `cols`).
    pub fn nbytes(self, n: usize, cols: usize) -> usize {
        match self {
            DType::Q8 => q8_scales_offset(n) + n / cols * (cols / Q8_BLOCK) * 4,
            _ => n * self.size(),
        }
    }
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "f32" | "float32" => DType::F32,
            "bf16" | "bfloat16" => DType::Bf16,
            "q8" | "int8" => DType::Q8,
            _ => bail!("unknown dtype {s} (f32, bf16, q8)"),
        })
    }
}

/// Where a Q8 tensor's scales start, relative to its int8 data.
pub fn q8_scales_offset(n: usize) -> usize {
    n.next_multiple_of(64)
}

/// Symmetric int8 per block of Q8_BLOCK: q = round(x / s), s = max|x| / 127.
pub fn quantize_q8(x: &[f32], q: &mut [i8], scales: &mut [f32]) {
    for ((xb, qb), s) in x.chunks(Q8_BLOCK).zip(q.chunks_mut(Q8_BLOCK)).zip(scales.iter_mut()) {
        let m = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
        *s = m / 127.0;
        let inv = if m > 0.0 { 127.0 / m } else { 0.0 };
        for (o, &v) in qb.iter_mut().zip(xb) {
            *o = (v * inv).round() as i8;
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TensorInfo {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub offset: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PoolInfo {
    pub file: String,
    pub rows: usize,
    pub dim: usize,
    pub dtype: DType,
    pub row_stride: usize,
}

/// slabs.bin: rows of [key d_key | value d_value] in bf16, slab after slab,
/// memory layer after memory layer. keys.q8: every row's key as int8, then
/// one f32 scale per row.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SlabInfo {
    pub layers: usize,
    /// slabs per memory layer
    pub slabs: usize,
    pub rows: usize,
    pub d_key: usize,
    pub d_value: usize,
}

impl SlabInfo {
    pub fn row_bytes(&self) -> usize {
        (self.d_key + self.d_value) * 2
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Manifest {
    pub format: u32,
    pub config: Config,
    pub tensors: BTreeMap<String, TensorInfo>,
    pub pool: Option<PoolInfo>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slab: Option<SlabInfo>,
    /// Pool temperature (exp of the clipped log temperature).
    pub temperature: f32,
    pub source: String,
}

pub const FORMAT: u32 = 2; // 2: Q8 tensors packed in 4-row groups
const ALIGN: usize = 64;

/// Bytes between rows: the next power of two up to a page, so rows pack
/// pages exactly; larger rows start on page boundaries.
pub fn row_stride(row_bytes: usize) -> usize {
    if row_bytes <= 4096 {
        row_bytes.next_power_of_two()
    } else {
        row_bytes.div_ceil(4096) * 4096
    }
}

struct Writer<W: Write> {
    out: W,
    pos: usize,
    tensors: BTreeMap<String, TensorInfo>,
}

impl<W: Write> Writer<W> {
    fn put(&mut self, name: &str, shape: &[usize], dtype: DType, data: &[f32]) -> Result<()> {
        // q8 blocks run along rows: other row lengths stay bf16
        let dtype = if dtype == DType::Q8 && (shape.len() != 2 || shape[1] % Q8_BLOCK != 0 || shape[0] % crate::q8::GROUP != 0) { DType::Bf16 } else { dtype };
        ensure!(shape.iter().product::<usize>() == data.len(), "{name}: shape {shape:?} vs {} values", data.len());
        let pad = self.pos.next_multiple_of(ALIGN) - self.pos;
        self.out.write_all(&[0u8; ALIGN][..pad])?;
        self.pos += pad;
        self.tensors.insert(name.into(), TensorInfo { dtype, shape: shape.to_vec(), offset: self.pos });
        let bytes: Vec<u8> = match dtype {
            DType::F32 => data.iter().flat_map(|v| v.to_le_bytes()).collect(),
            DType::Bf16 => data.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect(),
            DType::Q8 => {
                let cols = *shape.last().unwrap();
                ensure!(shape.len() == 2 && cols % Q8_BLOCK == 0, "{name}: q8 needs rows of a multiple of {Q8_BLOCK}");
                let mut q = vec![0i8; data.len()];
                let mut sc = vec![0f32; data.len() / Q8_BLOCK];
                quantize_q8(data, &mut q, &mut sc);
                let (q, sc) = crate::q8::pack(&q, &sc, shape[0], cols);
                let mut b: Vec<u8> = q.iter().map(|&v| v as u8).collect();
                b.resize(q8_scales_offset(data.len()), 0);
                b.extend(sc.iter().flat_map(|v| v.to_le_bytes()));
                b
            }
        };
        self.out.write_all(&bytes)?;
        self.pos += bytes.len();
        Ok(())
    }
}

/// [rows, cols] row-major -> [cols, rows]
fn transpose(a: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut t = vec![0f32; a.len()];
    for r in 0..rows {
        for c in 0..cols {
            t[c * rows + r] = a[r * cols + c];
        }
    }
    t
}

fn l2_normalize_rows(a: &mut [f32], dim: usize) {
    for row in a.chunks_mut(dim) {
        let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
        row.iter_mut().for_each(|v| *v *= inv);
    }
}

/// Convert a Flax params file (exported, final or a training checkpoint)
/// and its `<file>.config.json` into an engine model directory.
pub fn convert(src: &Path, config: Option<&Path>, out: &Path, wdtype: DType, pool_dtype: DType) -> Result<Manifest> {
    // `src` is one msgpack file, or a directory holding a model split into several
    let files: Vec<std::path::PathBuf> = if src.is_dir() {
        let mut f: Vec<_> = std::fs::read_dir(src)?.map(|e| e.map(|e| e.path())).collect::<std::io::Result<_>>()?;
        f.retain(|p| p.extension().is_some_and(|x| x == "msgpack"));
        f.sort();
        ensure!(!f.is_empty(), "no .msgpack files in {}", src.display());
        f
    } else {
        vec![src.to_path_buf()]
    };
    let cfg_path = config.map(|p| p.to_path_buf()).unwrap_or_else(|| {
        if src.is_dir() {
            return src.join("model.config.json");
        }
        let s = src.to_string_lossy();
        let base = s.strip_suffix(".state").unwrap_or(&s);
        Path::new(&format!("{base}.config.json")).to_path_buf()
    });
    let cfg_json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&cfg_path).with_context(|| format!("read {}", cfg_path.display()))?)?;
    let cfg: Config = serde_json::from_value(cfg_json.get("model").cloned().unwrap_or(cfg_json.clone()))?;
    ensure!(cfg.d_model % cfg.n_heads == 0, "d_model not divisible by n_heads");
    ensure!(matches!(cfg.pos_encoding.as_str(), "learned" | "rope"), "pos_encoding {}", cfg.pos_encoding);
    ensure!(matches!(cfg.rope_scaling.as_str(), "" | "yarn"), "rope_scaling {}", cfg.rope_scaling);
    ensure!(matches!(cfg.attn_kind.as_str(), "" | "mha" | "compressed"), "attn_kind {}", cfg.attn_kind);
    ensure!(
        !cfg.compressed() || (cfg.kv_head_proj && !cfg.kv_qk_norm && cfg.idx_topk == 0 && cfg.pos_encoding == "rope"),
        "compressed attention: only kv_head_proj, rope, no indexer, no qk norm"
    );
    ensure!(cfg.slab_slabs == 0 || cfg.slab_per_layer, "slab tables shared between layers are not supported");

    let maps = files.iter().map(|f| crate::mmap::Mmap::open(f)).collect::<Result<Vec<_>>>()?;
    let roots = maps.iter().map(|m| msgpack::parse(m.bytes())).collect::<Result<Vec<_>>>()?;
    let mut params = BTreeMap::new();
    for (root, f) in roots.iter().zip(&files) {
        for (name, a) in msgpack::flatten(root)? {
            ensure!(params.insert(name.clone(), a).is_none(), "{name} is in more than one file (again in {})", f.display());
        }
    }
    let get = |name: &str| -> Result<Vec<f32>> {
        params.get(name).with_context(|| format!("{}: no {name}", src.display()))?.to_f32()
    };
    let shape = |name: &str| -> Vec<usize> { params.get(name).map(|a| a.shape.clone()).unwrap_or_default() };

    std::fs::create_dir_all(out)?;
    let mut w = Writer { out: BufWriter::with_capacity(1 << 22, std::fs::File::create(out.join("weights.bin"))?), pos: 0, tensors: BTreeMap::new() };
    let d = cfg.d_model;
    let ffn = d * cfg.ffn_mult;

    let embed = get("embed/embedding")?;
    ensure!(shape("embed/embedding") == [cfg.vocab_size, d], "embedding shape {:?}", shape("embed/embedding"));
    w.put("embed", &[cfg.vocab_size, d], wdtype, &embed)?;
    if cfg.pos_encoding == "learned" {
        w.put("pos_embed", &[cfg.max_len, d], DType::F32, &get("pos_embed")?)?;
    }
    // a dense kernel [in, out] -> rows [out, in]
    let dense = |w: &mut Writer<_>, name: &str, prefix: &str, n_in: usize, n_out: usize, dt: DType| -> Result<()> {
        let k = get(&format!("{prefix}/kernel"))?;
        ensure!(k.len() == n_in * n_out, "{prefix}/kernel: {} values, expected {n_in} x {n_out}", k.len());
        w.put(&format!("{name}.w"), &[n_out, n_in], dt, &transpose(&k, n_in, n_out))?;
        w.put(&format!("{name}.b"), &[n_out], DType::F32, &get(&format!("{prefix}/bias"))?)
    };
    for i in 0..cfg.n_layers {
        let l = format!("l{i}");
        w.put(&format!("{l}.ln_attn.scale"), &[d], DType::F32, &get(&format!("ln_attn_{i}/scale"))?)?;
        w.put(&format!("{l}.ln_attn.bias"), &[d], DType::F32, &get(&format!("ln_attn_{i}/bias"))?)?;
        if cfg.compressed() {
            let (c, r, nh, m) = (cfg.kv_latent, cfg.kv_rope_dim, cfg.n_heads, cfg.kv_compress);
            let (dh, a) = (d / nh, format!("attn_{i}"));
            // a [in, out] kernel without bias
            let plain = |w: &mut Writer<_>, name: &str, key: &str, n_in: usize, n_out: usize, dt: DType| -> Result<()> {
                let k = get(&format!("{a}/{key}"))?;
                ensure!(k.len() == n_in * n_out, "{a}/{key}: {} values, expected {n_in} x {n_out}", k.len());
                w.put(&format!("{l}.{name}.w"), &[n_out, n_in], dt, &transpose(&k, n_in, n_out))?;
                w.put(&format!("{l}.{name}.b"), &[n_out], DType::F32, &vec![0.0; n_out])
            };
            if i % cfg.kv_share.max(1) == 0 {
                plain(&mut w, "kv_pool", "kv_pool", d, 2 * c, wdtype)?;
                w.put(&format!("{l}.pool_bias"), &[m, c], DType::F32, &get(&format!("{a}/pool_bias"))?)?;
                w.put(&format!("{l}.entry_norm"), &[c], DType::F32, &get(&format!("{a}/entry_norm/scale"))?)?;
            }
            plain(&mut w, "local", "local_kv", d, c, wdtype)?;
            w.put(&format!("{l}.local_norm"), &[c], DType::F32, &get(&format!("{a}/local_norm/scale"))?)?;
            plain(&mut w, "query", "query", d, d, wdtype)?; // [d, H, dh]
            // key_up [C - R, H, n] -> [H, C - R, n]; value_up [C, H, dh] -> [H, dh, C]
            let (n, ku, vu) = (dh - r, get(&format!("{a}/key_up"))?, get(&format!("{a}/value_up"))?);
            ensure!(ku.len() == (c - r) * nh * n && vu.len() == c * nh * dh, "{a}: key_up / value_up shape");
            let mut k2 = vec![0f32; ku.len()];
            let mut v2 = vec![0f32; vu.len()];
            for h in 0..nh {
                for x in 0..c - r {
                    for e in 0..n {
                        k2[(h * (c - r) + x) * n + e] = ku[(x * nh + h) * n + e];
                    }
                }
                for e in 0..dh {
                    for x in 0..c {
                        v2[(h * dh + e) * c + x] = vu[(x * nh + h) * dh + e];
                    }
                }
            }
            w.put(&format!("{l}.key_up"), &[nh * (c - r), n], DType::F32, &k2)?;
            w.put(&format!("{l}.value_up"), &[nh * dh, c], DType::F32, &v2)?;
            plain(&mut w, "out", "out", d, d, wdtype)?; // [H, dh, d]
        } else {
        // query/key/value kernels [d, H, dh] fused into one [3d, d] matrix
        let mut qkv = Vec::with_capacity(3 * d * d);
        let mut qkv_b = Vec::with_capacity(3 * d);
        for p in ["query", "key", "value"] {
            qkv.extend(transpose(&get(&format!("attn_{i}/{p}/kernel"))?, d, d));
            qkv_b.extend(get(&format!("attn_{i}/{p}/bias"))?);
        }
        w.put(&format!("{l}.qkv.w"), &[3 * d, d], wdtype, &qkv)?;
        w.put(&format!("{l}.qkv.b"), &[3 * d], DType::F32, &qkv_b)?;
        dense(&mut w, &format!("{l}.out"), &format!("attn_{i}/out"), d, d, wdtype)?; // [H, dh, d] = [d, d]
        }
        w.put(&format!("{l}.ln_ffn.scale"), &[d], DType::F32, &get(&format!("ln_ffn_{i}/scale"))?)?;
        w.put(&format!("{l}.ln_ffn.bias"), &[d], DType::F32, &get(&format!("ln_ffn_{i}/bias"))?)?;
        let mem = cfg.is_memory_layer(i);
        // a slab layer keeps its FFN (memory_ffn only concerns the row pool)
        if !mem || cfg.memory_ffn {
            dense(&mut w, &format!("{l}.ffn_in"), &format!("ffn_in_{i}"), d, ffn, wdtype)?;
            dense(&mut w, &format!("{l}.ffn_out"), &format!("ffn_out_{i}"), ffn, d, wdtype)?;
        }
        if cfg.is_slab_layer(i) {
            let s = cfg.slab_slabs / cfg.memory_layers.len();
            // routing stays float32
            dense(&mut w, &format!("{l}.slab_query"), &format!("slab_query_{i}"), d, cfg.d_key, DType::F32)?;
            let k = get(&format!("slab_router_{i}/kernel"))?;
            ensure!(k.len() == d * s, "slab_router_{i}: {} values, expected {d} x {s}", k.len());
            w.put(&format!("{l}.slab_router.w"), &[s, d], DType::F32, &transpose(&k, d, s))?;
            w.put(&format!("{l}.slab_router.b"), &[s], DType::F32, &vec![0.0; s])?;
            let bias = match params.contains_key(&format!("slab_table_{i}/bias")) {
                true => get(&format!("slab_table_{i}/bias"))?,
                false => vec![0.0; s],
            };
            w.put(&format!("{l}.slab_bias"), &[s], DType::F32, &bias)?;
            dense(&mut w, &format!("{l}.mem_gate"), &format!("mem_gate_{i}"), d, cfg.d_value, wdtype)?;
            dense(&mut w, &format!("{l}.mem_out"), &format!("mem_out_{i}"), cfg.d_value, d, wdtype)?;
        }
        if mem {
            // routing stays float32: top-k picks must not change with rounding
            dense(&mut w, &format!("{l}.router"), &format!("router_{i}"), d, cfg.pool_heads * cfg.d_key, DType::F32)?;
            let mw = cfg.mem_width();
            dense(&mut w, &format!("{l}.mem_gate"), &format!("mem_gate_{i}"), d, mw, wdtype)?;
            dense(&mut w, &format!("{l}.mem_out"), &format!("mem_out_{i}"), mw, d, wdtype)?;
        }
    }
    w.put("ln_final.scale", &[d], DType::F32, &get("ln_final/scale")?)?;
    w.put("ln_final.bias", &[d], DType::F32, &get("ln_final/bias")?)?;

    let mut temperature = 1.0;
    let mut pool = None;
    if cfg.use_memory && !cfg.memory_layers.is_empty() {
        let half = cfg.d_key / 2;
        // [H, 2, n, half] -> unit-norm rows of G = 2H codebooks
        let mut keys = get("pool/sub_keys")?;
        ensure!(keys.len() == cfg.pool_heads * 2 * cfg.n_sub_keys * half, "pool/sub_keys shape {:?}", shape("pool/sub_keys"));
        l2_normalize_rows(&mut keys, half);
        w.put("pool.sub_keys", &[2 * cfg.pool_heads, cfg.n_sub_keys, half], DType::F32, &keys)?;
        let log_t = get("pool/log_temperature")?[0];
        temperature = log_t.clamp(cfg.min_temperature.ln(), cfg.max_temperature.ln()).exp();

        let values = params.get("pool/values").context("no pool/values (a host-pool run keeps them in values.npy; not supported yet)")?;
        let (rows, dim) = (cfg.pool_rows(), cfg.d_value);
        ensure!(values.shape == [rows, dim], "pool/values shape {:?}, expected [{rows}, {dim}]", values.shape);
        ensure!(pool_dtype != DType::Q8, "the pool is stored as bf16 or f32");
        let stride = row_stride(dim * pool_dtype.size());
        let mut pw = BufWriter::with_capacity(1 << 22, std::fs::File::create(out.join("pool.bin"))?);
        let row_in = dim * values.itemsize()?;
        let mut row = vec![0u8; stride];
        for r in 0..rows {
            let src = &msgpack::decode_f32(&values.dtype, &values.bytes(r * row_in, row_in))?;
            match pool_dtype {
                DType::F32 => src.iter().enumerate().for_each(|(j, v)| row[j * 4..j * 4 + 4].copy_from_slice(&v.to_le_bytes())),
                DType::Bf16 => src.iter().enumerate().for_each(|(j, &v)| row[j * 2..j * 2 + 2].copy_from_slice(&f32_to_bf16(v).to_le_bytes())),
                DType::Q8 => unreachable!(),
            }
            pw.write_all(&row)?;
        }
        pw.flush()?;
        pool = Some(PoolInfo { file: "pool.bin".into(), rows, dim, dtype: pool_dtype, row_stride: stride });
    }
    let slab = if cfg.slab_slabs > 0 { Some(write_slabs(&cfg, &params, out)?) } else { None };
    w.out.flush()?;
    let m = Manifest { format: FORMAT, config: cfg, tensors: w.tensors, pool, slab, temperature, source: src.display().to_string() };
    std::fs::write(out.join("model.json"), serde_json::to_string_pretty(&m)?)?;
    Ok(m)
}

/// slabs.bin and keys.q8 from the slab_table_<layer> params, one slab at a
/// time (the tables are far larger than the backbone).
fn write_slabs(cfg: &Config, params: &BTreeMap<String, msgpack::Array>, out: &Path) -> Result<SlabInfo> {
    let info = SlabInfo {
        layers: cfg.memory_layers.len(),
        slabs: cfg.slab_slabs / cfg.memory_layers.len(),
        rows: cfg.slab_rows,
        d_key: cfg.d_key,
        d_value: cfg.d_value,
    };
    let (s, r, dk, dv) = (info.slabs, info.rows, info.d_key, info.d_value);
    let mut rows = BufWriter::with_capacity(1 << 22, std::fs::File::create(out.join("slabs.bin"))?);
    let mut q8 = BufWriter::with_capacity(1 << 22, std::fs::File::create(out.join("keys.q8"))?);
    let mut scales = Vec::with_capacity(info.layers * s * r);
    let mut layers = cfg.memory_layers.clone();
    layers.sort_unstable();
    for i in layers {
        let array = |name: &str, shape: [usize; 3]| -> Result<&msgpack::Array> {
            let a = params.get(&format!("slab_table_{i}/{name}")).with_context(|| format!("no slab_table_{i}/{name}"))?;
            ensure!(a.shape == shape, "slab_table_{i}/{name}: shape {:?}, expected {shape:?}", a.shape);
            Ok(a)
        };
        let keys = array("keys", [s, dk, r])?;
        let values = array("values", [s, r, dv])?;
        let (kn, vn) = (dk * r * keys.itemsize()?, r * dv * values.itemsize()?);
        for slab in 0..s {
            let k = msgpack::decode_f32(&keys.dtype, &keys.bytes(slab * kn, kn))?;
            let v = msgpack::decode_f32(&values.dtype, &values.bytes(slab * vn, vn))?;
            for row in 0..r {
                let key: Vec<f32> = (0..dk).map(|j| k[j * r + row]).collect();
                for &x in key.iter().chain(&v[row * dv..(row + 1) * dv]) {
                    rows.write_all(&f32_to_bf16(x).to_le_bytes())?;
                }
                let m = key.iter().fold(0f32, |m, x| m.max(x.abs()));
                let inv = if m > 0.0 { 127.0 / m } else { 0.0 };
                for &x in &key {
                    q8.write_all(&[(x * inv).round() as i8 as u8])?;
                }
                scales.push(m / 127.0);
            }
        }
    }
    for x in scales {
        q8.write_all(&x.to_le_bytes())?;
    }
    rows.flush()?;
    q8.flush()?;
    Ok(info)
}
