//! Reading pool value rows from RAM or disk.
//!
//! Each token's router picks `pool_heads * top_k` rows per memory layer (32
//! rows of 512 bytes for the 368M model) out of a table that may be far
//! larger than RAM. The read is split in two so the disk works while the
//! CPU does: `request()` starts reading the rows and returns at once, the
//! model computes the layer's FFN, and `wait()` hands over the rows.
//!
//! Modes:
//! * `ram`    whole table in memory (fastest; needs the RAM)
//! * `mmap`   mapped file, readahead off; with `prefetch` each request tells
//!            the kernel all its pages up front (MADV_WILLNEED), so the page
//!            faults overlap instead of running one after another
//! * `pread`  buffered reads on I/O threads, all rows of a request at once
//! * `direct` O_DIRECT reads on I/O threads: only the row's block is read
//!            (512 B instead of a 4 KiB page) and nothing goes to the page
//!            cache; pair it with the row cache
//! * `uring`, `uring-direct` (feature "uring", Linux): the same reads
//!            submitted with one io_uring syscall, no I/O threads
//!
//! The row cache keeps recently read rows (exactly the bytes used, where
//! the page cache keeps whole 4 KiB pages for one 512-byte row), with CLOCK
//! eviction. It sits in front of every mode but `ram`.

use crate::format::{DType, PoolInfo};
use crate::mmap::{AlignedBuf, Mmap};
use anyhow::{bail, Context, Result};
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::hash::{BuildHasherDefault, Hasher};
use std::os::fd::{AsRawFd, RawFd};
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Ram,
    Mmap,
    Pread,
    Direct,
    Uring,
    UringDirect,
}

impl Mode {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "ram" => Mode::Ram,
            "mmap" => Mode::Mmap,
            "pread" => Mode::Pread,
            "direct" => Mode::Direct,
            "uring" => Mode::Uring,
            "uring-direct" => Mode::UringDirect,
            _ => bail!("unknown pool mode {s} (ram, mmap, pread, direct, uring, uring-direct)"),
        })
    }
    pub fn name(self) -> &'static str {
        match self {
            Mode::Ram => "ram",
            Mode::Mmap => "mmap",
            Mode::Pread => "pread",
            Mode::Direct => "direct",
            Mode::Uring => "uring",
            Mode::UringDirect => "uring-direct",
        }
    }
    fn direct(self) -> bool {
        matches!(self, Mode::Direct | Mode::UringDirect)
    }
}

#[derive(Clone, Debug)]
pub struct Options {
    pub mode: Mode,
    pub io_threads: usize,
    /// Rows kept in the row cache (0 = none).
    pub cache_rows: usize,
    /// mmap mode: hint all of a request's pages before reading them.
    pub prefetch: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options { mode: Mode::Mmap, io_threads: 16, cache_rows: 0, prefetch: true }
    }
}

/// Counters since the pool was opened (or `reset`).
#[derive(Default)]
pub struct Stats {
    pub requests: AtomicU64,
    pub slots: AtomicU64,
    pub unique: AtomicU64,
    pub cache_hits: AtomicU64,
    pub rows_read: AtomicU64,
    pub reads: AtomicU64,
    pub bytes_read: AtomicU64,
    /// requested rows that a prefetch had started reading
    pub prefetched: AtomicU64,
    pub prefetch_reads: AtomicU64,
    /// time spent blocked in wait() (disk time not hidden behind compute)
    pub wait_ns: AtomicU64,
}

impl Stats {
    pub fn reset(&self) {
        for c in [&self.requests, &self.slots, &self.unique, &self.cache_hits, &self.rows_read, &self.reads, &self.bytes_read, &self.wait_ns, &self.prefetched, &self.prefetch_reads] {
            c.store(0, Relaxed);
        }
    }
    pub fn summary(&self) -> String {
        let g = |c: &AtomicU64| c.load(Relaxed);
        if g(&self.unique) == 0 {
            // ram / mmap: rows are read in place, nothing is counted per row
            return format!("{} requests, {} rows read in place", g(&self.requests), g(&self.slots));
        }
        let uniq = g(&self.unique) as f64;
        let mut s = format!(
            "{} requests, {} rows ({} unique), cache hits {:.1}%, {} rows in {} reads ({:.1} MB), blocked {:.2} ms",
            g(&self.requests),
            g(&self.slots),
            g(&self.unique),
            100.0 * g(&self.cache_hits) as f64 / uniq,
            g(&self.rows_read),
            g(&self.reads),
            g(&self.bytes_read) as f64 / 1e6,
            g(&self.wait_ns) as f64 / 1e6
        );
        if g(&self.prefetch_reads) > 0 {
            s += &format!(
                "; prefetch read {} rows, {:.1}% of the requested rows were in flight when asked for",
                g(&self.prefetch_reads),
                100.0 * g(&self.prefetched) as f64 / uniq
            );
        }
        s
    }
}

// ---------------------------------------------------------------- hashing

#[derive(Default)]
struct FxHasher(u64);
impl Hasher for FxHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ b as u64).wrapping_mul(0x51_7cc1_b727_220a_95);
        }
    }
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0x51_7cc1_b727_220a_95);
    }
}
type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

// -------------------------------------------------------------- row cache

struct RowCache {
    stride: usize,
    data: AlignedBuf,
    slot_of: Vec<u32>,
    used: Vec<bool>,
    map: FxMap<u32, u32>,
    hand: usize,
    len: usize,
}

impl RowCache {
    fn new(cap: usize, stride: usize) -> Self {
        RowCache {
            stride,
            data: AlignedBuf::new(cap * stride, 64),
            slot_of: vec![u32::MAX; cap],
            used: vec![false; cap],
            map: FxMap::with_capacity_and_hasher(cap, Default::default()),
            hand: 0,
            len: 0,
        }
    }
    fn cap(&self) -> usize {
        self.slot_of.len()
    }
    fn get(&mut self, slot: u32) -> Option<*const u8> {
        let e = *self.map.get(&slot)? as usize;
        self.used[e] = true;
        Some(unsafe { self.data.as_ptr().add(e * self.stride) })
    }
    fn insert(&mut self, slot: u32, row: *const u8, n: usize) {
        if self.map.contains_key(&slot) {
            return;
        }
        let e = if self.len < self.cap() {
            self.len += 1;
            self.len - 1
        } else {
            // CLOCK: skip (and clear) recently used entries
            loop {
                let e = self.hand;
                self.hand = (self.hand + 1) % self.cap();
                if !std::mem::take(&mut self.used[e]) {
                    self.map.remove(&self.slot_of[e]);
                    break e;
                }
            }
        };
        self.slot_of[e] = slot;
        self.map.insert(slot, e as u32);
        unsafe { std::ptr::copy_nonoverlapping(row, self.data.as_mut_ptr().add(e * self.stride), n) };
    }
    fn clear(&mut self) {
        self.map.clear();
        self.slot_of.fill(u32::MAX);
        self.used.fill(false);
        self.len = 0;
        self.hand = 0;
    }
}

// ------------------------------------------------------------- I/O threads

/// Counts down outstanding reads; the requester waits on it.
struct Latch {
    left: AtomicUsize,
    err: Mutex<Option<std::io::Error>>,
    lock: Mutex<()>,
    cv: Condvar,
}

impl Latch {
    fn new(n: usize) -> Arc<Self> {
        Arc::new(Latch { left: AtomicUsize::new(n), err: Mutex::new(None), lock: Mutex::new(()), cv: Condvar::new() })
    }
    fn done(&self, r: std::io::Result<()>) {
        if let Err(e) = r {
            self.err.lock().unwrap().get_or_insert(e);
        }
        if self.left.fetch_sub(1, AcqRel) == 1 {
            let _g = self.lock.lock().unwrap();
            self.cv.notify_all();
        }
    }
    fn wait(&self) -> std::io::Result<()> {
        // reads take ~50-200 us on flash: spin a little, then sleep
        let t0 = Instant::now();
        while self.left.load(Acquire) != 0 && t0.elapsed() < Duration::from_micros(30) {
            std::hint::spin_loop();
        }
        let mut g = self.lock.lock().unwrap();
        while self.left.load(Acquire) != 0 {
            g = self.cv.wait(g).unwrap();
        }
        drop(g);
        match self.err.lock().unwrap().take() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

struct Read {
    off: u64,
    len: usize,
    dst: *mut u8,
}
unsafe impl Send for Read {}

struct IoTask {
    fd: RawFd,
    reads: Vec<Read>,
    latch: Arc<Latch>,
    /// prefetch: where the rows go when the reads finish
    sink: Option<Sink>,
}

/// Rows of a prefetch read, put in the row cache by the I/O thread itself.
struct Sink {
    buf: Arc<AlignedBuf>,
    rows: Vec<(u32, usize)>, // (slot, offset into buf)
    row_bytes: usize,
    cache: Arc<Mutex<RowCache>>,
    inflight: Arc<Mutex<FxMap<u32, Arc<Latch>>>>,
}

impl Sink {
    fn finish(&self, ok: bool) {
        // cache before in-flight (the order request() locks them in): a row is always in one of the two
        let mut c = self.cache.lock().unwrap();
        if ok {
            for &(s, o) in &self.rows {
                c.insert(s, unsafe { self.buf.as_ptr().add(o) }, self.row_bytes);
            }
        }
        let mut f = self.inflight.lock().unwrap();
        for (s, _) in &self.rows {
            f.remove(s);
        }
    }
}

struct IoQueue {
    q: Mutex<(VecDeque<IoTask>, bool)>,
    cv: Condvar,
}

struct IoPool {
    queue: Arc<IoQueue>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

fn pread_all(fd: RawFd, mut dst: *mut u8, mut len: usize, mut off: u64) -> std::io::Result<()> {
    while len > 0 {
        let n = unsafe { libc::pread(fd, dst as *mut libc::c_void, len, off as libc::off_t) };
        if n < 0 {
            let e = std::io::Error::last_os_error();
            if e.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(e);
        }
        if n == 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "pool file too short"));
        }
        let n = n as usize;
        dst = unsafe { dst.add(n) };
        len -= n;
        off += n as u64;
    }
    Ok(())
}

impl IoPool {
    fn new(n: usize) -> Self {
        let queue = Arc::new(IoQueue { q: Mutex::new((VecDeque::new(), false)), cv: Condvar::new() });
        let threads = (0..n.max(1))
            .map(|i| {
                let q = queue.clone();
                std::thread::Builder::new()
                    .name(format!("mpe-io-{i}"))
                    .spawn(move || loop {
                        let task = {
                            let mut g = q.q.lock().unwrap();
                            loop {
                                if let Some(t) = g.0.pop_front() {
                                    break t;
                                }
                                if g.1 {
                                    return;
                                }
                                g = q.cv.wait(g).unwrap();
                            }
                        };
                        let r = task.reads.iter().try_for_each(|r| pread_all(task.fd, r.dst, r.len, r.off));
                        if let Some(sink) = &task.sink {
                            sink.finish(r.is_ok());
                        }
                        task.latch.done(r);
                    })
                    .unwrap()
            })
            .collect();
        IoPool { queue, threads }
    }

    fn submit(&self, fd: RawFd, reads: Vec<Read>, latch: &Arc<Latch>, parts: usize) {
        let parts = parts.min(reads.len()).max(1);
        let per = reads.len().div_ceil(parts);
        let mut it = reads.into_iter();
        let mut tasks = Vec::with_capacity(parts);
        loop {
            let chunk: Vec<Read> = it.by_ref().take(per).collect();
            if chunk.is_empty() {
                break;
            }
            tasks.push(IoTask { fd, reads: chunk, latch: latch.clone(), sink: None });
        }
        debug_assert_eq!(tasks.len(), latch.left.load(Relaxed));
        self.push(tasks, true);
    }

    /// Queue tasks; `urgent` ones (a request the model waits for) go ahead
    /// of queued prefetch reads.
    fn push(&self, tasks: Vec<IoTask>, urgent: bool) {
        let mut g = self.queue.q.lock().unwrap();
        if urgent {
            for t in tasks.into_iter().rev() {
                g.0.push_front(t);
            }
        } else {
            g.0.extend(tasks);
        }
        drop(g);
        self.queue.cv.notify_all();
    }

    /// Tasks a request of `n` reads is split into (= what the latch counts).
    fn parts(&self, n: usize) -> usize {
        let parts = self.threads.len().min(n).max(1);
        n.div_ceil(n.div_ceil(parts))
    }
}

impl Drop for IoPool {
    fn drop(&mut self) {
        self.queue.q.lock().unwrap().1 = true;
        self.queue.cv.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

// ------------------------------------------------------------------ uring

#[cfg(all(feature = "uring", target_os = "linux"))]
mod uring {
    use super::Read;
    use io_uring::{opcode, types, IoUring};
    use std::collections::HashMap;

    pub struct Ring {
        ring: IoUring,
        next_id: u32,
        /// completions reaped for other requests: id -> (count, first error)
        done: HashMap<u32, (usize, Option<i32>)>,
    }

    impl Ring {
        pub fn new(entries: u32) -> std::io::Result<Self> {
            Ok(Ring { ring: IoUring::new(entries)?, next_id: 0, done: HashMap::new() })
        }

        /// Queue and submit the reads (without waiting); returns the request id.
        pub fn submit(&mut self, fd: i32, reads: &[Read]) -> std::io::Result<u32> {
            let id = self.next_id;
            self.next_id = self.next_id.wrapping_add(1);
            for (i, r) in reads.iter().enumerate() {
                let e = opcode::Read::new(types::Fd(fd), r.dst, r.len as u32)
                    .offset(r.off)
                    .build()
                    .user_data(((id as u64) << 32) | i as u64);
                while unsafe { self.ring.submission().push(&e) }.is_err() {
                    // queue full: hand what we have to the kernel and park finished ones
                    self.ring.submit()?;
                    self.reap(0)?;
                }
            }
            self.ring.submit()?;
            Ok(id)
        }

        fn reap(&mut self, _min: usize) -> std::io::Result<()> {
            for c in self.ring.completion() {
                let id = (c.user_data() >> 32) as u32;
                let e = self.done.entry(id).or_insert((0, None));
                e.0 += 1;
                if c.result() < 0 && e.1.is_none() {
                    e.1 = Some(-c.result());
                }
            }
            Ok(())
        }

        /// Block until all `n` reads of request `id` completed.
        pub fn wait(&mut self, id: u32, n: usize, reads: &[Read]) -> std::io::Result<()> {
            loop {
                self.reap(0)?;
                if self.done.get(&id).map_or(0, |d| d.0) >= n {
                    break;
                }
                self.ring.submit_and_wait(1)?;
            }
            let (_, err) = self.done.remove(&id).unwrap();
            if let Some(e) = err {
                return Err(std::io::Error::from_raw_os_error(e));
            }
            // short reads only happen at the end of the file
            let _ = reads;
            Ok(())
        }
    }
}

// ------------------------------------------------------------------- pool

enum Backend {
    Ram(AlignedBuf),
    Mmap(Mmap),
    Threads { file: File, io: IoPool },
    #[cfg(all(feature = "uring", target_os = "linux"))]
    Uring { file: File, ring: Mutex<uring::Ring> },
}

pub struct Pool {
    pub rows: usize,
    pub dim: usize,
    pub dtype: DType,
    pub row_bytes: usize,
    pub stride: usize,
    pub opts: Options,
    /// O_DIRECT offset/length/buffer alignment (1 when not direct)
    align: usize,
    path: std::path::PathBuf,
    backend: Backend,
    cache: Option<Arc<Mutex<RowCache>>>,
    /// rows being read by prefetch(), with the read's latch
    inflight: Arc<Mutex<FxMap<u32, Arc<Latch>>>>,
    pub stats: Stats,
}

/// Rows of one request, in the order they were asked for.
pub struct Rows<'p> {
    ptrs: Vec<*const u8>,
    _buf: Option<AlignedBuf>,
    pool: &'p Pool,
}

// the pointers address the pool's table or this request's own buffer, both read-only here
unsafe impl Send for Rows<'_> {}
unsafe impl Sync for Rows<'_> {}

impl Rows<'_> {
    pub fn len(&self) -> usize {
        self.ptrs.len()
    }
    pub fn is_empty(&self) -> bool {
        self.ptrs.is_empty()
    }
    pub fn bf16(&self, i: usize) -> &[u16] {
        debug_assert_eq!(self.pool.dtype, DType::Bf16);
        unsafe { std::slice::from_raw_parts(self.ptrs[i] as *const u16, self.pool.dim) }
    }
    pub fn f32(&self, i: usize) -> &[f32] {
        debug_assert_eq!(self.pool.dtype, DType::F32);
        unsafe { std::slice::from_raw_parts(self.ptrs[i] as *const f32, self.pool.dim) }
    }
    /// acc += w * row i
    pub fn axpy(&self, acc: &mut [f32], w: f32, i: usize) {
        match self.pool.dtype {
            DType::Bf16 => crate::kernels::axpy_bf16(acc, w, self.bf16(i)),
            DType::F32 => crate::kernels::axpy_f32(acc, w, self.f32(i)),
            DType::Q8 => unreachable!("pools are bf16 or f32"),
        }
    }
}

/// A request whose reads may still be running.
pub struct Fetch {
    /// one per requested slot (valid once the reads finished)
    ptrs: Vec<*const u8>,
    /// rows a prefetch was reading, copied out of the cache in wait()
    wait_rows: Vec<(u32, usize)>,
    latches: Vec<Arc<Latch>>,
    miss_slots: Vec<(u32, usize)>, // (slot, offset into buf) to add to the cache
    buf: Option<AlignedBuf>,
    io: Io,
}

enum Io {
    None,
    Latch(Arc<Latch>),
    #[cfg(all(feature = "uring", target_os = "linux"))]
    Uring(u32, usize, Vec<Read>),
}

unsafe impl Send for Fetch {}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn open_direct(path: &Path) -> std::io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(path)
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn open_direct(path: &Path) -> std::io::Result<File> {
    let f = File::open(path)?;
    unsafe { libc::fcntl(f.as_raw_fd(), libc::F_NOCACHE, 1) };
    Ok(f)
}

/// The smallest O_DIRECT read alignment that works on this file.
fn probe_direct_align(f: &File) -> Result<usize> {
    let mut buf = AlignedBuf::new(4096, 4096);
    for align in [512usize, 4096] {
        let n = unsafe { libc::pread(f.as_raw_fd(), buf.as_mut_ptr().add(0) as *mut libc::c_void, align, align as libc::off_t) };
        if n >= 0 {
            return Ok(align);
        }
    }
    bail!("O_DIRECT reads fail on this file system: {}", std::io::Error::last_os_error())
}

impl Pool {
    pub fn open(dir: &Path, info: &PoolInfo, opts: Options) -> Result<Self> {
        let path = dir.join(&info.file);
        let row_bytes = info.dim * info.dtype.size();
        let want = info.rows as u64 * info.row_stride as u64;
        let len = std::fs::metadata(&path).with_context(|| format!("{}", path.display()))?.len();
        if len < want {
            bail!("{}: {len} bytes, expected {want}", path.display());
        }
        let mut align = 1;
        let backend = match opts.mode {
            Mode::Ram => {
                // one sequential read of the whole table
                let mut buf = AlignedBuf::new(want as usize, 4096);
                let f = File::open(&path)?;
                unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_SEQUENTIAL) };
                pread_all(f.as_raw_fd(), buf.as_mut_ptr(), want as usize, 0)?;
                Backend::Ram(buf)
            }
            Mode::Mmap => {
                let m = Mmap::open(&path)?;
                m.advise(libc::MADV_RANDOM); // no readahead: 1 page per row, not 32+
                Backend::Mmap(m)
            }
            Mode::Pread | Mode::Direct | Mode::Uring | Mode::UringDirect => {
                let file = if opts.mode.direct() {
                    let f = open_direct(&path).context("open with O_DIRECT")?;
                    align = probe_direct_align(&f)?;
                    f
                } else {
                    let f = File::open(&path)?;
                    unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM) };
                    f
                };
                match opts.mode {
                    Mode::Pread | Mode::Direct => Backend::Threads { file, io: IoPool::new(opts.io_threads) },
                    #[cfg(all(feature = "uring", target_os = "linux"))]
                    _ => Backend::Uring { file, ring: Mutex::new(uring::Ring::new(256)?) },
                    #[cfg(not(all(feature = "uring", target_os = "linux")))]
                    _ => bail!("pool mode {} needs the \"uring\" feature on Linux", opts.mode.name()),
                }
            }
        };
        let cache = (opts.cache_rows > 0 && opts.mode != Mode::Ram)
            .then(|| Arc::new(Mutex::new(RowCache::new(opts.cache_rows, info.row_stride))));
        Ok(Pool {
            rows: info.rows,
            dim: info.dim,
            dtype: info.dtype,
            row_bytes,
            stride: info.row_stride,
            opts,
            align,
            path,
            backend,
            cache,
            inflight: Default::default(),
            stats: Stats::default(),
        })
    }

    pub fn describe(&self) -> String {
        let mut s = format!(
            "{} rows x {} {:?} ({:.1} MB) at {}, mode {}",
            self.rows,
            self.dim,
            self.dtype,
            (self.rows * self.stride) as f64 / 1e6,
            self.path.display(),
            self.opts.mode.name()
        );
        if matches!(self.backend, Backend::Threads { .. }) {
            s += &format!(", {} I/O threads", self.opts.io_threads);
        }
        if self.align > 1 {
            s += &format!(", O_DIRECT {}-byte blocks", self.align);
        }
        if let Some(c) = &self.cache {
            let c = c.lock().unwrap();
            s += &format!(", row cache {} rows ({:.1} MB)", c.cap(), (c.cap() * self.stride) as f64 / 1e6);
        }
        s
    }

    /// Start reading `slots` (any order, repeats allowed).
    pub fn request(&self, slots: &[u32]) -> Result<Fetch> {
        self.stats.requests.fetch_add(1, Relaxed);
        self.stats.slots.fetch_add(slots.len() as u64, Relaxed);
        for &s in slots {
            if s as usize >= self.rows {
                bail!("pool slot {s} out of range ({} rows)", self.rows);
            }
        }
        let at = |base: *const u8, s: u32| unsafe { base.add(s as usize * self.stride) };
        match &self.backend {
            Backend::Ram(buf) => {
                return Ok(Fetch::ready(slots.iter().map(|&s| at(buf.as_ptr(), s)).collect()));
            }
            Backend::Mmap(m) if self.cache.is_none() => {
                if self.opts.prefetch {
                    // tell the kernel every page first: the reads then run side by side
                    for &s in slots {
                        m.advise_range(s as usize * self.stride, self.row_bytes, libc::MADV_WILLNEED);
                    }
                }
                return Ok(Fetch::ready(slots.iter().map(|&s| at(m.ptr(), s)).collect()));
            }
            _ => {}
        }

        // unique slots in file order
        let mut uniq: Vec<u32> = slots.to_vec();
        uniq.sort_unstable();
        uniq.dedup();
        self.stats.unique.fetch_add(uniq.len() as u64, Relaxed);
        let mut ptr_of: FxMap<u32, *const u8> = FxMap::with_capacity_and_hasher(uniq.len(), Default::default());
        let mut misses = Vec::new();
        // rows a prefetch is still reading: wait for those reads instead of reading again
        let mut waiting: Vec<u32> = Vec::new();
        let mut latches: Vec<Arc<Latch>> = Vec::new();
        // held until the hits are copied out, so no eviction can overwrite them first
        let mut cache = self.cache.as_ref().map(|c| c.lock().unwrap());
        if let Some(c) = cache.as_mut() {
            let inflight = self.inflight.lock().unwrap();
            for &s in &uniq {
                match c.get(s) {
                    Some(p) => {
                        ptr_of.insert(s, p);
                    }
                    None => match inflight.get(&s) {
                        Some(l) => {
                            waiting.push(s);
                            if !latches.iter().any(|x| Arc::ptr_eq(x, l)) {
                                latches.push(l.clone());
                            }
                        }
                        None => misses.push(s),
                    },
                }
            }
        } else {
            misses = uniq;
        }
        self.stats.prefetched.fetch_add(waiting.len() as u64, Relaxed);
        self.stats.cache_hits.fetch_add((ptr_of.len()) as u64, Relaxed);
        let hits: Vec<(u32, *const u8)> = ptr_of.iter().map(|(&s, &p)| (s, p)).collect();

        // group misses into reads: rows in one aligned block (or adjacent) share a read
        let a = self.align.max(1) as u64;
        let mut spans: Vec<(u64, u64, Vec<u32>)> = Vec::new(); // [start, end) bytes, slots
        for &s in &misses {
            let lo = s as u64 * self.stride as u64;
            let (start, end) = (lo / a * a, (lo + self.row_bytes as u64).div_ceil(a) * a);
            match spans.last_mut() {
                Some(sp) if start <= sp.1 && end - sp.0 <= 1 << 20 => {
                    sp.1 = sp.1.max(end);
                    sp.2.push(s);
                }
                _ => spans.push((start, end, vec![s])),
            }
        }
        let io_bytes: u64 = spans.iter().map(|s| s.1 - s.0).sum();
        let hit_bytes = (hits.len() + waiting.len()) * self.stride;
        let hit_off = (io_bytes as usize).next_multiple_of(64);
        let mut buf = AlignedBuf::new(hit_off + hit_bytes, 4096);
        let base = buf.as_mut_ptr();
        for (i, &(s, p)) in hits.iter().enumerate() {
            let dst = unsafe { base.add(hit_off + i * self.stride) };
            unsafe { std::ptr::copy_nonoverlapping(p, dst, self.row_bytes) };
            ptr_of.insert(s, dst);
        }
        let mut wait_rows = Vec::with_capacity(waiting.len());
        for (i, &s) in waiting.iter().enumerate() {
            let o = hit_off + (hits.len() + i) * self.stride;
            ptr_of.insert(s, unsafe { base.add(o) });
            wait_rows.push((s, o));
        }
        drop(cache);
        let mut reads = Vec::with_capacity(spans.len());
        let mut miss_slots = Vec::with_capacity(misses.len());
        let mut off = 0usize;
        for (start, end, ss) in &spans {
            reads.push(Read { off: *start, len: (end - start) as usize, dst: unsafe { base.add(off) } });
            for &s in ss {
                let o = off + (s as u64 * self.stride as u64 - start) as usize;
                ptr_of.insert(s, unsafe { base.add(o) });
                miss_slots.push((s, o));
            }
            off += (end - start) as usize;
        }
        self.stats.rows_read.fetch_add(misses.len() as u64, Relaxed);
        self.stats.reads.fetch_add(reads.len() as u64, Relaxed);
        self.stats.bytes_read.fetch_add(io_bytes, Relaxed);
        let ptrs = slots.iter().map(|s| ptr_of[s]).collect();

        let io = if reads.is_empty() {
            Io::None
        } else {
            match &self.backend {
                Backend::Threads { file, io } => {
                    let latch = Latch::new(io.parts(reads.len()));
                    io.submit(file.as_raw_fd(), reads, &latch, io.threads.len());
                    Io::Latch(latch)
                }
                #[cfg(all(feature = "uring", target_os = "linux"))]
                Backend::Uring { file, ring } => {
                    let n = reads.len();
                    let id = ring.lock().unwrap().submit(file.as_raw_fd(), &reads)?;
                    Io::Uring(id, n, reads)
                }
                Backend::Mmap(m) => {
                    // mmap + row cache: copy the missed rows out of the mapping now
                    for r in &reads {
                        unsafe { std::ptr::copy_nonoverlapping(m.ptr().add(r.off as usize), r.dst, r.len) };
                    }
                    Io::None
                }
                Backend::Ram(_) => unreachable!(),
            }
        };
        Ok(Fetch { ptrs, miss_slots, buf: Some(buf), io, wait_rows, latches })
    }

    /// Block until the request's rows are in memory.
    pub fn wait(&self, f: Fetch) -> Result<Rows<'_>> {
        let t0 = Instant::now();
        match &f.io {
            Io::None => {}
            Io::Latch(l) => l.wait().context("pool read")?,
            #[cfg(all(feature = "uring", target_os = "linux"))]
            Io::Uring(id, n, reads) => {
                let Backend::Uring { ring, .. } = &self.backend else { unreachable!() };
                ring.lock().unwrap().wait(*id, *n, reads).context("pool read")?;
            }
        }
        for l in &f.latches {
            let _ = l.wait(); // a failed prefetch is read again below
        }
        self.stats.wait_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        let mut f = f;
        if let (Some(c), Some(buf)) = (&self.cache, f.buf.as_mut()) {
            let mut c = c.lock().unwrap();
            let base = buf.as_mut_ptr();
            for &(s, o) in &f.wait_rows {
                match c.get(s) {
                    Some(p) => unsafe { std::ptr::copy_nonoverlapping(p, base.add(o), self.row_bytes) },
                    None => self.read_row_sync(s, unsafe { base.add(o) })?, // evicted already, or the read failed
                }
            }
            for &(s, o) in &f.miss_slots {
                c.insert(s, unsafe { base.add(o) }, self.row_bytes);
            }
        }
        Ok(Rows { ptrs: f.ptrs, _buf: f.buf, pool: self })
    }

    /// Read one row now (fallback for a prefetched row that left the cache).
    fn read_row_sync(&self, slot: u32, dst: *mut u8) -> Result<()> {
        let fd = match &self.backend {
            Backend::Threads { file, .. } => file.as_raw_fd(),
            #[cfg(all(feature = "uring", target_os = "linux"))]
            Backend::Uring { file, .. } => file.as_raw_fd(),
            _ => bail!("no file to read from"),
        };
        let a = self.align.max(1) as u64;
        let lo = slot as u64 * self.stride as u64;
        let (start, end) = (lo / a * a, (lo + self.row_bytes as u64).div_ceil(a) * a);
        let mut tmp = AlignedBuf::new((end - start) as usize, 4096);
        pread_all(fd, tmp.as_mut_ptr(), tmp.len(), start)?;
        unsafe { std::ptr::copy_nonoverlapping(tmp.as_ptr().add((lo - start) as usize), dst, self.row_bytes) };
        Ok(())
    }

    /// Start reading rows that will probably be requested soon, and return at
    /// once. mmap: page hints; buffered reads: readahead hints (the page
    /// cache merges a later read with one in flight); O_DIRECT: reads on the
    /// I/O threads into the row cache, which request() waits for row by row.
    /// (io_uring with O_DIRECT: not done yet, the hint is ignored.)
    pub fn prefetch(&self, slots: &[u32]) {
        let mut uniq: Vec<u32> = slots.iter().copied().filter(|&s| (s as usize) < self.rows).collect();
        uniq.sort_unstable();
        uniq.dedup();
        match &self.backend {
            Backend::Ram(_) => {}
            Backend::Mmap(m) => {
                for &s in &uniq {
                    m.advise_range(s as usize * self.stride, self.row_bytes, libc::MADV_WILLNEED);
                }
            }
            Backend::Threads { file, io } if self.align > 1 => {
                let Some(cache) = &self.cache else { return };
                let todo: Vec<u32> = {
                    let mut c = cache.lock().unwrap();
                    let f = self.inflight.lock().unwrap();
                    uniq.into_iter().filter(|s| c.get(*s).is_none() && !f.contains_key(s)).collect()
                };
                if todo.is_empty() {
                    return;
                }
                self.stats.prefetch_reads.fetch_add(todo.len() as u64, Relaxed);
                // one aligned block per row (rows rarely share a block)
                let a = self.align as u64;
                let blocks: Vec<(u64, u64)> = todo
                    .iter()
                    .map(|&s| {
                        let lo = s as u64 * self.stride as u64;
                        (lo / a * a, (lo + self.row_bytes as u64).div_ceil(a) * a)
                    })
                    .collect();
                let total: usize = blocks.iter().map(|b| (b.1 - b.0) as usize).sum();
                let mut buf = AlignedBuf::new(total, 4096);
                let base = buf.as_mut_ptr();
                let per = 1; // one row per task: a request then waits only for the rows it needs
                let buf = Arc::new(buf);
                let mut tasks = Vec::new();
                let mut inflight = self.inflight.lock().unwrap();
                let mut off = 0usize;
                for chunk in todo.chunks(per).zip(blocks.chunks(per)) {
                    let latch = Latch::new(1);
                    let mut reads = Vec::new();
                    let mut rows = Vec::new();
                    for (&s, &(start, end)) in chunk.0.iter().zip(chunk.1) {
                        reads.push(Read { off: start, len: (end - start) as usize, dst: unsafe { base.add(off) } });
                        rows.push((s, off + (s as u64 * self.stride as u64 - start) as usize));
                        off += (end - start) as usize;
                        inflight.insert(s, latch.clone());
                    }
                    let sink = Sink { buf: buf.clone(), rows, row_bytes: self.row_bytes, cache: cache.clone(), inflight: self.inflight.clone() };
                    tasks.push(IoTask { fd: file.as_raw_fd(), reads, latch, sink: Some(sink) });
                }
                drop(inflight);
                io.push(tasks, false);
            }
            _ => {
                // buffered reads: kernel readahead of each row's page
                let f = match &self.backend {
                    Backend::Threads { file, .. } => file,
                    #[cfg(all(feature = "uring", target_os = "linux"))]
                    Backend::Uring { file, .. } => file,
                    _ => return,
                };
                if self.align > 1 {
                    return;
                }
                for &s in &uniq {
                    let off = s as i64 * self.stride as i64;
                    unsafe { libc::posix_fadvise(f.as_raw_fd(), off, self.row_bytes as i64, libc::POSIX_FADV_WILLNEED) };
                }
            }
        }
    }

    pub fn fetch(&self, slots: &[u32]) -> Result<Rows<'_>> {
        let f = self.request(slots)?;
        self.wait(f)
    }

    /// Forget every cached row: the row cache, and this file's pages in the
    /// OS page cache (clean pages only; no root needed). For cold-start tests.
    pub fn drop_caches(&self) {
        if let Some(c) = &self.cache {
            c.lock().unwrap().clear();
        }
        let f = match &self.backend {
            Backend::Mmap(m) => {
                m.advise(libc::MADV_DONTNEED);
                File::open(&self.path).ok()
            }
            Backend::Ram(_) => None,
            _ => File::open(&self.path).ok(),
        };
        if let Some(f) = f {
            unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        }
    }

    /// Load these rows into the row cache (e.g. the most-read rows of a trace).
    pub fn warm(&self, slots: &[u32]) -> Result<()> {
        for chunk in slots.chunks(4096) {
            self.fetch(chunk)?;
        }
        Ok(())
    }

    /// Read every row into memory now (ram mode already did).
    pub fn populate(&self) {
        if let Backend::Mmap(m) = &self.backend {
            m.populate();
        }
    }
}

impl Fetch {
    fn ready(ptrs: Vec<*const u8>) -> Self {
        Fetch { ptrs, miss_slots: Vec::new(), buf: None, io: Io::None, wait_rows: Vec::new(), latches: Vec::new() }
    }
}
