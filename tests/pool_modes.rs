//! Every pool mode returns the same bytes, with and without the row cache,
//! prefetches in flight and evictions. The pool file lives under the build
//! directory: O_DIRECT needs a real disk file system (tmpfs refuses it).

use mpengine::format::{row_stride, DType, PoolInfo};
use mpengine::pool::{Mode, Options, Pool};
use std::path::PathBuf;

fn make_pool(rows: usize, dim: usize) -> (PathBuf, PoolInfo, Vec<u8>) {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("pool_{rows}x{dim}"));
    std::fs::create_dir_all(&dir).unwrap();
    let stride = row_stride(dim * 2);
    let mut data = vec![0u8; rows * stride];
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    for b in data.iter_mut() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *b = x as u8;
    }
    std::fs::write(dir.join("pool.bin"), &data).unwrap();
    (dir, PoolInfo { file: "pool.bin".into(), rows, dim, dtype: DType::Bf16, row_stride: stride }, data)
}

#[test]
fn all_modes_read_the_same_rows() {
    let (rows, dim) = (5000, 200); // 400-byte rows in 512-byte strides
    let (dir, info, data) = make_pool(rows, dim);
    let row = |s: u32| &data[s as usize * info.row_stride..s as usize * info.row_stride + dim * 2];
    let mut cases = vec![
        (Mode::Ram, 0),
        (Mode::Mmap, 0),
        (Mode::Mmap, 64),
        (Mode::Pread, 0),
        (Mode::Pread, 300),
        (Mode::Direct, 0),
        (Mode::Direct, 50), // small: prefetched rows get evicted before they are asked for
        (Mode::Direct, 4000),
    ];
    if cfg!(all(feature = "uring", target_os = "linux")) {
        cases.extend([(Mode::Uring, 0), (Mode::UringDirect, 200)]);
    }
    for (mode, cache_rows) in cases {
        let p = match Pool::open(&dir, &info, Options { mode, io_threads: 4, cache_rows, prefetch: true }) {
            Ok(p) => p,
            Err(e) if matches!(mode, Mode::Direct | Mode::UringDirect) => {
                eprintln!("skipping {mode:?}: {e:#}");
                continue;
            }
            Err(e) => panic!("{mode:?}: {e:#}"),
        };
        let mut x = 12345u64;
        let mut rnd = |n: u64| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((x >> 33) % n) as u32
        };
        for it in 0..300 {
            // a hot set makes repeats and cache hits likely
            let req: Vec<u32> = (0..32).map(|_| if rnd(2) == 0 { rnd(200) } else { rnd(rows as u64) }).collect();
            if it % 3 == 0 {
                // some of these will be asked for while their reads run
                let guess: Vec<u32> = req.iter().take(20).copied().chain((0..20).map(|_| rnd(rows as u64))).collect();
                p.prefetch(&guess);
            }
            let r = p.fetch(&req).unwrap();
            for (i, &s) in req.iter().enumerate() {
                let got = r.bf16(i);
                let got = unsafe { std::slice::from_raw_parts(got.as_ptr() as *const u8, dim * 2) };
                assert_eq!(got, row(s), "{mode:?} cache {cache_rows}: slot {s}");
            }
        }
        eprintln!("{mode:?} cache {cache_rows}: {}", p.stats.summary());
    }
}
