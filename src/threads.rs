//! A small persistent thread pool for the compute kernels.
//!
//! Decoding one token runs ~100 parallel loops of a few microseconds each,
//! so the pool keeps its threads spinning for a short while after each loop
//! (`spin`) and only then parks them: waking a parked thread costs tens of
//! microseconds, which would be paid on every matvec. On battery-powered
//! devices a shorter spin trades a little latency for less wasted power.

use std::cell::Cell;
use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const MAX_TASKS: usize = 0xffff;

struct Job<'a> {
    f: &'a (dyn Fn(usize) + Sync),
    n: usize,
}

struct Shared {
    /// (round << 32) | (task count << 16) | next task index, in one word so a
    /// claim (a CAS on it) always checks the index against its own round
    state: AtomicU64,
    job: AtomicPtr<Job<'static>>,
    pending: AtomicUsize,
    sleepers: AtomicUsize,
    lock: Mutex<bool>, // true = shut down
    wake: Condvar,
    // one caller at a time (rounds are numbered, not queued)
    caller: Mutex<()>,
    spin: Duration,
}

pub struct ThreadPool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

thread_local! {
    static IN_POOL: Cell<bool> = const { Cell::new(false) };
}

impl ThreadPool {
    /// `threads` counts the calling thread, which also runs tasks.
    pub fn new(threads: usize, spin: Duration) -> Self {
        let shared = Arc::new(Shared {
            state: AtomicU64::new(0),
            job: AtomicPtr::new(std::ptr::null_mut()),
            pending: AtomicUsize::new(0),
            sleepers: AtomicUsize::new(0),
            lock: Mutex::new(false),
            wake: Condvar::new(),
            caller: Mutex::new(()),
            spin,
        });
        let workers = (1..threads.max(1))
            .map(|i| {
                let s = shared.clone();
                std::thread::Builder::new().name(format!("mpe-{i}")).spawn(move || worker(&s)).unwrap()
            })
            .collect();
        ThreadPool { shared, workers }
    }

    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    /// Run f(0..n) across the pool and return when all calls finished.
    pub fn run<F: Fn(usize) + Sync>(&self, n: usize, f: F) {
        // the state word holds 16-bit task indices
        for base in (0..n).step_by(MAX_TASKS) {
            self.run_dyn(MAX_TASKS.min(n - base), &|i| f(base + i));
        }
    }

    fn run_dyn(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        // nested calls (a task that itself calls run) and single tasks run inline
        if n == 1 || self.workers.is_empty() || IN_POOL.with(|c| c.get()) {
            (0..n).for_each(f);
            return;
        }
        let s = &*self.shared;
        let _one_caller = s.caller.lock().unwrap();
        let job = Job { f, n };
        s.pending.store(n, Relaxed);
        s.job.store(&job as *const Job as *mut Job<'static>, Relaxed);
        let round = ((s.state.load(Relaxed) >> 32) + 1) & 0xffff_ffff;
        s.state.store((round << 32) | ((n as u64) << 16), SeqCst); // publishes job and pending
        if s.sleepers.load(SeqCst) > 0 {
            let _g = s.lock.lock().unwrap();
            s.wake.notify_all();
        }
        IN_POOL.with(|c| c.set(true));
        work(s, round);
        IN_POOL.with(|c| c.set(false));
        while s.pending.load(Acquire) != 0 {
            std::hint::spin_loop();
        }
    }

    /// Run f(i, lo..hi) over `len` items split into chunks of at least
    /// `min_chunk` (rounded to `align`), about 4 per thread for balance.
    pub fn for_chunks<F: Fn(usize, usize) + Sync>(&self, len: usize, min_chunk: usize, align: usize, f: F) {
        let parts = (self.threads() * 4).min(len.div_ceil(min_chunk.max(1))).max(1);
        let chunk = len.div_ceil(parts).div_ceil(align) * align;
        let n = len.div_ceil(chunk.max(1));
        self.run(n, |i| f(i * chunk, ((i + 1) * chunk).min(len)));
    }
}

impl ThreadPool {
    /// Run f(lo, hi) over 0..len in pieces that shrink as the work runs out
    /// (each claim takes 1/(2 x threads) of what is left, at least
    /// `min_chunk`, rounded to `align`). With fast and slow cores mixed
    /// (big.LITTLE), equal pieces leave the fast cores waiting for the last
    /// slow one; shrinking pieces keep the tail short.
    pub fn for_guided<F: Fn(usize, usize) + Sync>(&self, len: usize, min_chunk: usize, align: usize, f: F) {
        let n = self.threads();
        if n == 1 || len <= min_chunk {
            if len > 0 {
                f(0, len);
            }
            return;
        }
        let next = AtomicUsize::new(0);
        let align = align.max(1);
        self.run(n, |_| loop {
            let mut cur = next.load(Relaxed);
            let (lo, hi) = loop {
                if cur >= len {
                    return;
                }
                let want = ((len - cur) / (2 * n)).max(min_chunk).next_multiple_of(align);
                let hi = (cur + want).min(len);
                match next.compare_exchange_weak(cur, hi, Relaxed, Relaxed) {
                    Ok(_) => break (cur, hi),
                    Err(c) => cur = c,
                }
            };
            f(lo, hi);
        });
    }
}

/// Claim and run tasks of `round` until none are left.
fn work(s: &Shared, round: u64) {
    loop {
        let v = s.state.load(Acquire);
        if v >> 32 != round {
            return;
        }
        let (n, i) = (((v >> 16) & 0xffff) as usize, (v & 0xffff) as usize);
        if i >= n {
            return;
        }
        if s.state.compare_exchange_weak(v, v + 1, AcqRel, Relaxed).is_ok() {
            // a claimed task keeps its round (and the caller's job) alive until it is done
            let job = unsafe { &*s.job.load(Relaxed) };
            debug_assert!(i < job.n);
            (job.f)(i);
            s.pending.fetch_sub(1, Release);
        }
    }
}

fn worker(s: &Shared) {
    IN_POOL.with(|c| c.set(true));
    let mut seen = 0u64;
    loop {
        let t0 = Instant::now();
        let mut spins = 0u32;
        let round = loop {
            let r = s.state.load(Acquire) >> 32;
            if r != seen {
                break r;
            }
            spins += 1;
            if spins % 64 == 0 && t0.elapsed() >= s.spin {
                let mut g = s.lock.lock().unwrap();
                s.sleepers.fetch_add(1, SeqCst);
                while !*g && s.state.load(SeqCst) >> 32 == seen {
                    g = s.wake.wait(g).unwrap();
                }
                s.sleepers.fetch_sub(1, SeqCst);
                if *g {
                    return;
                }
            } else {
                std::hint::spin_loop();
            }
        };
        seen = round;
        work(s, round);
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        *self.shared.lock.lock().unwrap() = true;
        self.shared.wake.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

/// A raw pointer that tasks may share when they write disjoint parts.
#[derive(Clone, Copy)]
pub struct SyncPtr<T>(pub *mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}

impl<T> SyncPtr<T> {
    /// # Safety
    /// No other task may access `off..off + len` at the same time.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn slice(&self, off: usize, len: usize) -> &mut [T] {
        std::slice::from_raw_parts_mut(self.0.add(off), len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_every_task_once() {
        // many tiny rounds back to back: the window between rounds is where claims can go wrong
        let pool = ThreadPool::new(8, Duration::from_micros(50));
        for round in 0..200_000 {
            let n = 2 + round % 7 + (round % 1000 == 0) as usize * 70_000;
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            pool.run(n, |i| {
                hits[i].fetch_add(1, Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Relaxed) == 1));
            if round % 50_000 == 0 {
                std::thread::sleep(Duration::from_millis(2)); // let the workers park
            }
        }
        let sum = AtomicUsize::new(0);
        pool.for_chunks(1000, 10, 4, |lo, hi| {
            sum.fetch_add(hi - lo, Relaxed);
        });
        assert_eq!(sum.load(Relaxed), 1000);
        let seen: Vec<AtomicUsize> = (0..1003).map(|_| AtomicUsize::new(0)).collect();
        pool.for_guided(1003, 8, 4, |lo, hi| {
            assert!(lo % 4 == 0 && hi > lo);
            (lo..hi).for_each(|i| {
                seen[i].fetch_add(1, Relaxed);
            });
        });
        assert!(seen.iter().all(|h| h.load(Relaxed) == 1));
    }
}
