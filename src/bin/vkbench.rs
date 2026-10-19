//! GPU vs CPU for the decode matvecs (int8 FFN weights of the 368M model):
//! submit latency, bandwidth of each device alone and of both at once.
//!
//!   vkbench [--layers 12] [--threads 2] [--seconds 3]

use anyhow::{ensure, Result};
use mpengine::format::quantize_q8;
use mpengine::threads::{SyncPtr, ThreadPool};
use mpengine::vk::{Buffer, Gpu, Op};
use std::time::{Duration, Instant};

struct Q8 {
    rows: usize,
    cols: usize,
    q: Vec<i8>,
    s: Vec<f32>,
}

fn rand_mat(rows: usize, cols: usize, seed: u64) -> Q8 {
    let mut x = seed | 1;
    let f: Vec<f32> = (0..rows * cols)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.2
        })
        .collect();
    let mut q = vec![0i8; f.len()];
    let mut s = vec![0f32; f.len() / 32];
    quantize_q8(&f, &mut q, &mut s);
    Q8 { rows, cols, q, s }
}

fn arg(name: &str, default: usize) -> usize {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == name).and_then(|i| a.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn pct(v: &mut [f64], q: f64) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f64 * q) as usize]
}

/// CPU matvecs over all matrices once (packed Q8, groups of rows split over the pool).
fn cpu_pass(tp: &ThreadPool, mats: &[(Q8, Vec<i8>, Vec<f32>)], xs: &[(Vec<i8>, Vec<f32>)], ys: &mut [Vec<f32>]) {
    for (i, (m, pq, ps)) in mats.iter().enumerate() {
        let (xq, xsc) = &xs[(m.cols != mats[0].0.cols) as usize];
        let xs4: Vec<f32> = xsc.iter().flat_map(|&v| [v, 0.0, 0.0, 0.0]).collect();
        let yp = SyncPtr(ys[i].as_mut_ptr());
        let nb = m.cols / 32;
        tp.for_guided(m.rows, 16, 4, |lo, hi| {
            for r in (lo..hi).step_by(4) {
                let g = r / 4;
                let mut o = [[0f32; 4]; 1];
                mpengine::q8::group_dot::<1>(&pq[g * nb * 128..(g + 1) * nb * 128], &ps[g * nb * 4..(g + 1) * nb * 4], [&xq[..]], &xs4, &mut o);
                unsafe { yp.slice(r, 4) }.copy_from_slice(&o[0]);
            }
        });
    }
}

fn main() -> Result<()> {
    let layers = arg("--layers", 12);
    let threads = arg("--threads", 2);
    let secs = arg("--seconds", 3) as u64;
    let gpu = Gpu::new()?;
    println!("GPU: {} (shared memory cached for CPU reads: {})", gpu.name, gpu.coherent_cached);

    // 1. round trip of an empty submit
    let empty = gpu.record(&[])?;
    let mut lat: Vec<f64> = (0..300)
        .map(|_| {
            let t = Instant::now();
            gpu.run(&empty).unwrap();
            t.elapsed().as_secs_f64() * 1e6
        })
        .collect();
    println!("empty submit + wait: p50 {:.0} us, p90 {:.0} us", pct(&mut lat, 0.5), pct(&mut lat, 0.9));

    // 2. FFN matrices of `layers` layers: [3072, 768] and [768, 3072]
    let (d, f) = (768usize, 3072usize);
    let gmats: Vec<Q8> = (0..layers).flat_map(|l| [rand_mat(f, d, 2 * l as u64 + 1), rand_mat(d, f, 2 * l as u64 + 2)]).collect();
    let bytes: usize = gmats.iter().map(|m| m.q.len() + m.s.len() * 4).sum();
    let mut bufs: Vec<(Buffer, Buffer)> = Vec::new();
    for m in &gmats {
        let mut w = gpu.buffer(m.q.len())?;
        w.bytes_mut().copy_from_slice(unsafe { std::slice::from_raw_parts(m.q.as_ptr() as *const u8, m.q.len()) });
        let mut s = gpu.buffer(m.s.len() * 4)?;
        s.f32_mut().copy_from_slice(&m.s);
        bufs.push((w, s));
    }
    let mut x_d = gpu.buffer(d * 4)?;
    let mut x_f = gpu.buffer(f * 4)?;
    let xd: Vec<f32> = (0..d).map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.1).collect();
    let xf: Vec<f32> = (0..f).map(|i| ((i * 5 % 11) as f32 - 5.0) * 0.1).collect();
    x_d.f32_mut().copy_from_slice(&xd);
    x_f.f32_mut().copy_from_slice(&xf);
    let ys: Vec<Buffer> = gmats.iter().map(|m| gpu.buffer(m.rows * 4)).collect::<Result<_>>()?;
    let ops: Vec<Op> = gmats
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let x = if m.cols == d { &x_d } else { &x_f };
            let set = gpu.matvec_set(&bufs[i].0, &bufs[i].1, x, &ys[i]).unwrap();
            Op::MatVecQ8 { set, rows: m.rows as u32, cols: m.cols as u32, row0: 0, n: m.rows as u32, accumulate: false }
        })
        .collect();
    let all = gpu.record(&ops)?;
    gpu.run(&all)?;
    // correctness against the CPU (f32 dot of the dequantized weights)
    for (i, m) in gmats.iter().enumerate().take(2) {
        let x = if m.cols == d { &xd } else { &xf };
        let mut err = 0f32;
        for r in 0..m.rows {
            let want: f32 = (0..m.cols).map(|j| m.q[r * m.cols + j] as f32 * m.s[r * (m.cols / 32) + j / 32] * x[j]).sum();
            err = err.max((ys[i].f32()[r] - want).abs() / (1.0 + want.abs()));
        }
        println!("matvec [{} x {}]: max relative error vs CPU {err:.1e}", m.rows, m.cols);
        ensure!(err < 1e-3, "GPU matvec is wrong");
    }
    let one = gpu.record(&ops[..2].iter().map(|o| match o {
        Op::MatVecQ8 { set, rows, cols, row0, n, accumulate } => Op::MatVecQ8 { set: *set, rows: *rows, cols: *cols, row0: *row0, n: *n, accumulate: *accumulate },
        Op::Barrier => Op::Barrier,
    }).collect::<Vec<_>>())?;
    let mut t1: Vec<f64> = (0..100).map(|_| { let t = Instant::now(); gpu.run(&one).unwrap(); t.elapsed().as_secs_f64() * 1e3 }).collect();
    let layer_bytes = bytes / layers;
    println!("GPU, one layer's FFN per submit ({:.1} MB): p50 {:.2} ms ({:.1} GB/s)", layer_bytes as f64 / 1e6, pct(&mut t1, 0.5), layer_bytes as f64 / pct(&mut t1, 0.5) / 1e6);
    let mut ta: Vec<f64> = (0..30).map(|_| { let t = Instant::now(); gpu.run(&all).unwrap(); t.elapsed().as_secs_f64() * 1e3 }).collect();
    let g_alone = bytes as f64 / pct(&mut ta, 0.5) / 1e6;
    println!("GPU, {layers} layers in one submit ({:.1} MB): p50 {:.2} ms ({g_alone:.1} GB/s)", bytes as f64 / 1e6, pct(&mut ta, 0.5));

    // 3. CPU alone, on its own copy of the weights (as when each device owns its rows)
    let tp = ThreadPool::new(threads, Duration::from_micros(200));
    let cmats: Vec<(Q8, Vec<i8>, Vec<f32>)> = (0..layers)
        .flat_map(|l| [rand_mat(f, d, 100 + 2 * l as u64), rand_mat(d, f, 101 + 2 * l as u64)])
        .map(|m| {
            let (pq, ps) = mpengine::q8::pack(&m.q, &m.s, m.rows, m.cols);
            (m, pq, ps)
        })
        .collect();
    let q = |v: &[f32]| {
        let mut q = vec![0i8; v.len()];
        let mut s = vec![0f32; v.len() / 32];
        quantize_q8(v, &mut q, &mut s);
        (q, s)
    };
    let xs = vec![q(&xd), q(&xf)];
    let mut cys: Vec<Vec<f32>> = cmats.iter().map(|m| vec![0f32; m.0.rows]).collect();
    cpu_pass(&tp, &cmats, &xs, &mut cys);
    let mut tc: Vec<f64> = (0..30).map(|_| { let t = Instant::now(); cpu_pass(&tp, &cmats, &xs, &mut cys); t.elapsed().as_secs_f64() * 1e3 }).collect();
    let c_alone = bytes as f64 / pct(&mut tc, 0.5) / 1e6;
    println!("CPU ({threads} threads), {layers} layers: p50 {:.2} ms ({c_alone:.1} GB/s)", pct(&mut tc, 0.5));

    // 4. both at once for `secs` seconds
    let stop = std::sync::atomic::AtomicBool::new(false);
    let (g_n, c_n) = std::thread::scope(|sc| {
        let g = sc.spawn(|| {
            let mut n = 0;
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                gpu.run(&all).unwrap();
                n += 1;
            }
            n
        });
        let t = Instant::now();
        let mut n = 0;
        while t.elapsed() < Duration::from_secs(secs) {
            cpu_pass(&tp, &cmats, &xs, &mut cys);
            n += 1;
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        (g.join().unwrap(), n)
    });
    let (g_bw, c_bw) = (g_n as f64 * bytes as f64 / secs as f64 / 1e9, c_n as f64 * bytes as f64 / secs as f64 / 1e9);
    println!(
        "together: GPU {g_bw:.1} GB/s + CPU {c_bw:.1} GB/s = {:.1} GB/s (alone: GPU {g_alone:.1}, CPU {c_alone:.1})",
        g_bw + c_bw
    );
    Ok(())
}
