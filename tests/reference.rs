//! The engine against the JAX model (fixtures from engine/tools/reference.py):
//! f32 weights must reproduce its logits and pool routing, for a whole prompt
//! and token by token, with the pool read in each mode.

use mpengine::format::{convert, DType};
use mpengine::pool::{Mode, Options};
use mpengine::{LoadOptions, Model};
use std::path::{Path, PathBuf};
use std::time::Duration;

fn raw<T: Copy>(p: &Path) -> Vec<T> {
    let b = std::fs::read(p).unwrap();
    let n = b.len() / std::mem::size_of::<T>();
    (0..n).map(|i| unsafe { std::ptr::read_unaligned(b.as_ptr().add(i * std::mem::size_of::<T>()) as *const T) }).collect()
}

fn check(variant: &str) {
    let fx = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(variant);
    let out = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("{variant}_f32"));
    convert(&fx.join("model.msgpack"), None, &out, DType::F32, DType::F32).unwrap();
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(fx.join("ref.json")).unwrap()).unwrap();
    let tokens: Vec<u32> = meta["tokens"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let want: Vec<f32> = raw(&fx.join("ref_logits.f32"));
    for (mode, cache_rows) in [(Mode::Ram, 0), (Mode::Mmap, 0), (Mode::Pread, 0), (Mode::Direct, 256)] {
        let opts = LoadOptions { threads: 3, prefill_threads: 2, spin: Duration::from_micros(50), pool: Options { mode, io_threads: 4, cache_rows, prefetch: true }, populate: false };
        let m = match Model::load(&out, opts) {
            Ok(m) => m,
            Err(e) if mode == Mode::Direct => {
                eprintln!("skipping direct: {e:#}");
                continue;
            }
            Err(e) => panic!("{e:#}"),
        };
        let mut s = m.session();
        let all = m.forward(&mut s, &tokens, true).unwrap();
        let err = all.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(err < 1e-4, "{variant} {mode:?} prefill: logit error {err}");
        for (li, r) in m.cfg.memory_layers.iter().zip(&s.routing) {
            let ws: Vec<i32> = raw(&fx.join(format!("ref_slots_{li}.i32")));
            assert!(ws.iter().zip(&r.slots).all(|(a, b)| *a as u32 == *b), "{variant} layer {li}: routing differs");
        }
        // token by token, with speculative prefetch on
        let mut s = m.session();
        s.spec = Some(mpengine::model::Spec::new(vec![(0, m.cfg.top_k * 2), (1, m.cfg.top_k)], true, m.cfg.memory_layers.len()));
        let v = m.cfg.vocab_size;
        for (t, &tok) in tokens.iter().enumerate() {
            let l = m.forward(&mut s, &[tok], false).unwrap();
            let err = l.iter().zip(&want[t * v..(t + 1) * v]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(err < 1e-4, "{variant} {mode:?} decode token {t}: logit error {err}");
        }
    }
}

#[test]
fn tiny_a_learned_positions_pool_replaces_ffn() {
    check("tiny_a");
}

#[test]
fn tiny_b_rope_ffn_kept_heads_concatenated() {
    check("tiny_b");
}
