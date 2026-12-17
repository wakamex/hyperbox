//! Vector-leaf distributional gradient-boosted trees (leaf-wise and oblivious) with optional
//! branch-feature linear leaves.
//!
//! Designed for fast CPU training and inference on both scalar regression (L2, Pseudo-Huber) and
//! distributional regression heads (uniform or asymmetric K-bin softmax cross-entropy, HL-Gauss
//! Gaussian-smoothed bin targets, and ordinal cumulative survival heads), with optional per-bin
//! split gain weighting and per-(leaf, bin) branch-feature linear models.
//!
//! Key layout and algorithmic choices:
//! - Features are pre-binned into column-major `u8` quantile bins (`0..=254`, `255` = missing/NaN).
//! - Each boosting round grows ONE vector-leaf tree (leaf-wise or oblivious) outputting a B-vector
//!   of updates per leaf, sharing splits across all B target bins as a multi-task regularizer.
//! - Leaf-wise training uses histogram subtraction (build only the smaller child's histogram,
//!   subtract from the parent) and learns the optimal missing-value direction at every split.
//! - Diagonal Newton leaf updates (`-G_b / (H_b + lambda)`) avoid any B x B matrix inversion.
//! - Optional linear leaves reuse each leaf's unique root-to-leaf branch features (clamped to
//!   [-3, 3]) via an independent (d+1) x (d+1) Cholesky solve per (leaf, bin), falling back to a
//!   constant update whenever a bin's effective Hessian in that leaf is below `min_linear_hessian`.

use rayon::prelude::*;
use std::cell::{Cell, UnsafeCell};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering as AtomicOrd};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use crate::cholesky_solve;

thread_local! {
    static INNER_SEQ: Cell<bool> = const { Cell::new(false) };
}

#[inline(always)]
fn inner_seq() -> bool {
    INNER_SEQ.with(Cell::get)
}

/// Run `f` with non-reducing inner Rayon training loops disabled on this worker thread (used
/// inside fold-parallel `AutoModel::fit_with` to avoid nested Rayon thrashing while keeping
/// training bitwise-identical).
pub(crate) fn with_inner_seq<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    struct Guard(bool);
    impl Drop for Guard {
        fn drop(&mut self) {
            INNER_SEQ.with(|c| c.set(self.0));
        }
    }
    let prev = INNER_SEQ.with(|c| c.replace(enabled));
    let _guard = Guard(prev);
    f()
}

/// Userspace spin-then-park worker pool matching OpenMP's `GOMP_SPINCOUNT` behavior (~200-400 us
/// spin between parallel regions before parking on a futex/condvar). Opt-in via `Config::use_spin_pool`.
struct SpinJob {
    func: fn(*const (), usize),
    ctx: *const (),
    n_tasks: usize,
}
// Safety: `SpinPool::run_tasks` publishes `SpinJob` only while no previous job is active and
// joins all workers at an Acquire/Release barrier before returning, so `ctx` outlives all accesses.
unsafe impl Send for SpinJob {}
unsafe impl Sync for SpinJob {}

struct SpinPoolShared {
    n_workers: usize,
    /// Even = closed/idle, Odd = active job.
    epoch: AtomicU64,
    next_task: AtomicUsize,
    tasks_completed: AtomicUsize,
    active_workers: AtomicUsize,
    sleeping: AtomicUsize,
    shutdown: AtomicBool,
    panicked: AtomicBool,
    busy: AtomicBool,
    job: UnsafeCell<SpinJob>,
    sleep_lock: Mutex<()>,
    sleep_cvar: Condvar,
}
unsafe impl Sync for SpinPoolShared {}

struct SpinPool {
    shared: Arc<SpinPoolShared>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

struct SyncPtr<T>(*mut T);
unsafe impl<T: Send> Send for SyncPtr<T> {}
unsafe impl<T: Send> Sync for SyncPtr<T> {}
impl<T> SyncPtr<T> {
    #[inline(always)]
    fn ptr(&self) -> *mut T {
        self.0
    }
}

impl SpinPool {
    const SPIN_ITERS: u32 = 100_000;

    fn new(n_threads: usize) -> Self {
        let n_workers = n_threads.max(1);
        let shared = Arc::new(SpinPoolShared {
            n_workers,
            epoch: AtomicU64::new(0),
            next_task: AtomicUsize::new(0),
            tasks_completed: AtomicUsize::new(0),
            active_workers: AtomicUsize::new(0),
            sleeping: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            panicked: AtomicBool::new(false),
            busy: AtomicBool::new(false),
            job: UnsafeCell::new(SpinJob {
                func: |_, _| {},
                ctx: std::ptr::null(),
                n_tasks: 0,
            }),
            sleep_lock: Mutex::new(()),
            sleep_cvar: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(n_workers.saturating_sub(1));
        for _ in 1..n_workers {
            let sh = Arc::clone(&shared);
            workers.push(std::thread::spawn(move || {
                let mut seen_epoch = 0u64;
                loop {
                    let mut cur_epoch = sh.epoch.load(AtomicOrd::Acquire);
                    if (cur_epoch & 1) == 0 || cur_epoch <= seen_epoch {
                        let mut spins = 0u32;
                        while ((cur_epoch & 1) == 0 || cur_epoch <= seen_epoch)
                            && !sh.shutdown.load(AtomicOrd::Relaxed)
                            && spins < Self::SPIN_ITERS
                        {
                            std::hint::spin_loop();
                            spins += 1;
                            cur_epoch = sh.epoch.load(AtomicOrd::Acquire);
                        }
                        if ((cur_epoch & 1) == 0 || cur_epoch <= seen_epoch)
                            && !sh.shutdown.load(AtomicOrd::Acquire)
                        {
                            let mut g = sh.sleep_lock.lock().unwrap();
                            sh.sleeping.fetch_add(1, AtomicOrd::SeqCst);
                            loop {
                                cur_epoch = sh.epoch.load(AtomicOrd::SeqCst);
                                if ((cur_epoch & 1) == 1 && cur_epoch > seen_epoch)
                                    || sh.shutdown.load(AtomicOrd::SeqCst)
                                {
                                    break;
                                }
                                g = sh.sleep_cvar.wait(g).unwrap();
                            }
                            sh.sleeping.fetch_sub(1, AtomicOrd::SeqCst);
                        }
                    }
                    if sh.shutdown.load(AtomicOrd::Acquire) {
                        break;
                    }
                    // Dekker entry protocol: register active BEFORE re-checking odd epoch.
                    sh.active_workers.fetch_add(1, AtomicOrd::SeqCst);
                    if sh.epoch.load(AtomicOrd::SeqCst) != cur_epoch {
                        sh.active_workers.fetch_sub(1, AtomicOrd::Release);
                        continue;
                    }
                    seen_epoch = cur_epoch;
                    let (func, ctx, n_tasks) = unsafe {
                        let j = &*sh.job.get();
                        (j.func, j.ctx, j.n_tasks)
                    };
                    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| loop {
                        let idx = sh.next_task.fetch_add(1, AtomicOrd::Relaxed);
                        if idx >= n_tasks {
                            break;
                        }
                        func(ctx, idx);
                        sh.tasks_completed.fetch_add(1, AtomicOrd::Release);
                    }));
                    if res.is_err() {
                        sh.panicked.store(true, AtomicOrd::Release);
                        sh.tasks_completed.store(n_tasks, AtomicOrd::Release);
                    }
                    sh.active_workers.fetch_sub(1, AtomicOrd::Release);
                }
            }));
        }
        Self { shared, workers }
    }

    #[inline]
    fn n_threads(&self) -> usize {
        self.shared.n_workers
    }

    fn run_tasks<F: Fn(usize) + Sync>(&self, n_tasks: usize, f: &F) {
        if n_tasks == 0 {
            return;
        }
        if n_tasks == 1 || self.shared.n_workers <= 1 {
            for i in 0..n_tasks {
                f(i);
            }
            return;
        }
        let was_busy = self.shared.busy.swap(true, AtomicOrd::AcqRel);
        debug_assert!(!was_busy, "SpinPool does not allow nested re-entrant dispatch");
        if was_busy {
            for i in 0..n_tasks {
                f(i);
            }
            return;
        }

        fn trampoline<F: Fn(usize) + Sync>(ctx: *const (), idx: usize) {
            let f = unsafe { &*(ctx as *const F) };
            f(idx);
        }

        self.shared.next_task.store(0, AtomicOrd::Relaxed);
        self.shared.tasks_completed.store(0, AtomicOrd::Relaxed);
        self.shared.panicked.store(false, AtomicOrd::Relaxed);
        unsafe {
            *self.shared.job.get() = SpinJob {
                func: trampoline::<F>,
                ctx: (f as *const F) as *const (),
                n_tasks,
            };
        }
        // Open odd epoch (even -> odd).
        self.shared.epoch.fetch_add(1, AtomicOrd::SeqCst);
        if self.shared.sleeping.load(AtomicOrd::SeqCst) > 0 {
            let _g = self.shared.sleep_lock.lock().unwrap();
            self.shared.sleep_cvar.notify_all();
        }

        let main_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| loop {
            let idx = self.shared.next_task.fetch_add(1, AtomicOrd::Relaxed);
            if idx >= n_tasks {
                break;
            }
            f(idx);
            self.shared.tasks_completed.fetch_add(1, AtomicOrd::Release);
        }));

        if main_res.is_ok() {
            while self.shared.tasks_completed.load(AtomicOrd::Acquire) < n_tasks {
                std::hint::spin_loop();
            }
        }
        // Close epoch (odd -> even) so preempted workers never block completion or enter `job`.
        self.shared.epoch.fetch_add(1, AtomicOrd::SeqCst);
        while self.shared.active_workers.load(AtomicOrd::SeqCst) > 0 {
            std::hint::spin_loop();
        }
        self.shared.busy.store(false, AtomicOrd::Release);

        if let Err(payload) = main_res {
            std::panic::resume_unwind(payload);
        }
        if self.shared.panicked.load(AtomicOrd::Acquire) {
            panic!("worker panicked inside SpinPool");
        }
    }

    fn par_map<R: Send, F: Fn(usize) -> R + Sync>(&self, n: usize, f: F) -> Vec<R> {
        let mut out: Vec<Option<R>> = (0..n).map(|_| None).collect();
        let out_ptr = SyncPtr(out.as_mut_ptr());
        self.run_tasks(n, &|i| {
            let val = f(i);
            // Safety: each index `i` in `0..n` is executed by exactly one task.
            unsafe {
                *out_ptr.ptr().add(i) = Some(val);
            }
        });
        out.into_iter().map(|v| v.unwrap()).collect()
    }

    fn par_chunks_mut<T: Send, F: Fn(usize, &mut [T]) + Sync>(&self, s: &mut [T], chunk: usize, f: F) {
        let len = s.len();
        if len == 0 {
            return;
        }
        let n_chunks = len.div_ceil(chunk);
        let ptr = SyncPtr(s.as_mut_ptr());
        self.run_tasks(n_chunks, &|ci| {
            let start = ci * chunk;
            let cnt = (len - start).min(chunk);
            // Safety: disjoint chunks of `s`.
            let slice = unsafe { std::slice::from_raw_parts_mut(ptr.ptr().add(start), cnt) };
            f(ci, slice);
        });
    }

    fn par_map_chunks_mut<T: Send, R: Send, F: Fn(usize, &mut [T]) -> R + Sync>(
        &self,
        s: &mut [T],
        chunk: usize,
        f: F,
    ) -> Vec<R> {
        let len = s.len();
        if len == 0 {
            return Vec::new();
        }
        let n_chunks = len.div_ceil(chunk);
        let ptr = SyncPtr(s.as_mut_ptr());
        self.par_map(n_chunks, |ci| {
            let start = ci * chunk;
            let cnt = (len - start).min(chunk);
            let slice = unsafe { std::slice::from_raw_parts_mut(ptr.ptr().add(start), cnt) };
            f(ci, slice)
        })
    }

    fn par_map_zip_chunks_mut<A: Send, B: Send, R: Send, F: Fn(usize, &mut [A], &mut [B]) -> R + Sync>(
        &self,
        a: &mut [A],
        b: &mut [B],
        ca: usize,
        cb: usize,
        f: F,
    ) -> Vec<R> {
        let la = a.len();
        let lb = b.len();
        let n_chunks = la.div_ceil(ca).min(lb.div_ceil(cb));
        let pa = SyncPtr(a.as_mut_ptr());
        let pb = SyncPtr(b.as_mut_ptr());
        self.par_map(n_chunks, |ci| {
            let sa = ci * ca;
            let sb = ci * cb;
            let sa_slice = unsafe { std::slice::from_raw_parts_mut(pa.ptr().add(sa), (la - sa).min(ca)) };
            let sb_slice = unsafe { std::slice::from_raw_parts_mut(pb.ptr().add(sb), (lb - sb).min(cb)) };
            f(ci, sa_slice, sb_slice)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn par_map_zip4_chunks_mut<
        A: Send,
        B: Send,
        C: Send,
        D: Send,
        R: Send,
        F: Fn(usize, &mut [A], &mut [B], &mut [C], &mut [D]) -> R + Sync,
    >(
        &self,
        a: &mut [A],
        b: &mut [B],
        c: &mut [C],
        d: &mut [D],
        ca: usize,
        cb: usize,
        cc: usize,
        cd: usize,
        f: F,
    ) -> Vec<R> {
        let (la, lb, lc, ld) = (a.len(), b.len(), c.len(), d.len());
        let n_chunks = la.div_ceil(ca).min(lb.div_ceil(cb)).min(lc.div_ceil(cc)).min(ld.div_ceil(cd));
        let (pa, pb, pc, pd) = (SyncPtr(a.as_mut_ptr()), SyncPtr(b.as_mut_ptr()), SyncPtr(c.as_mut_ptr()), SyncPtr(d.as_mut_ptr()));
        self.par_map(n_chunks, |ci| {
            let (sa, sb, sc, sd) = (ci * ca, ci * cb, ci * cc, ci * cd);
            let a_sl = unsafe { std::slice::from_raw_parts_mut(pa.ptr().add(sa), (la - sa).min(ca)) };
            let b_sl = unsafe { std::slice::from_raw_parts_mut(pb.ptr().add(sb), (lb - sb).min(cb)) };
            let c_sl = unsafe { std::slice::from_raw_parts_mut(pc.ptr().add(sc), (lc - sc).min(cc)) };
            let d_sl = unsafe { std::slice::from_raw_parts_mut(pd.ptr().add(sd), (ld - sd).min(cd)) };
            f(ci, a_sl, b_sl, c_sl, d_sl)
        })
    }
}

impl Drop for SpinPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, AtomicOrd::SeqCst);
        self.shared.epoch.fetch_add(1, AtomicOrd::SeqCst);
        {
            let _g = self.shared.sleep_lock.lock().unwrap();
            self.shared.sleep_cvar.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

pub const MISSING_BIN: u8 = 255;
pub const MAX_VAL_BINS: usize = 255;
pub const CLAMP_X: f32 = 3.0;

/// Deterministic fast PRNG (xorshift64*) for row and column subsampling.
#[derive(Clone, Copy)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e37_79b9_7f4a_7c15) | 1)
    }
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    #[inline]
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn sample_subset(&mut self, n: usize, frac: f64) -> Vec<usize> {
        if frac >= 1.0 - 1e-12 {
            return (0..n).collect();
        }
        let target = ((n as f64) * frac).round().clamp(1.0, n as f64) as usize;
        // Fisher-Yates partial shuffle on indices for exact count without replacement
        let mut idx: Vec<usize> = (0..n).collect();
        for i in 0..target {
            let j = i + (self.next_u64() as usize % (n - i));
            idx.swap(i, j);
        }
        idx.truncate(target);
        idx.sort_unstable();
        idx
    }

    /// Zero-allocation exact-count without-replacement sampling (branchless Knuth Algorithm S with
    /// Lemire division-free range check), producing strictly ascending `u32` indices directly into `out`.
    /// For large `n`, uses parallel stratified blocks with exact per-block counts summing to `target`.
    pub fn sample_subset_u32_into(&mut self, n: usize, frac: f64, out: &mut Vec<u32>) {
        self.sample_subset_u32_into_pool(n, frac, out, None);
    }

    fn sample_subset_u32_into_pool(
        &mut self,
        n: usize,
        frac: f64,
        out: &mut Vec<u32>,
        pool: Option<&SpinPool>,
    ) {
        out.clear();
        if n == 0 {
            return;
        }
        debug_assert!(n <= u32::MAX as usize);
        if frac >= 1.0 - 1e-12 {
            out.extend(0..n as u32);
            return;
        }
        let target = ((n as f64) * frac).round().clamp(1.0, n as f64) as usize;
        out.resize(target, 0);

        #[inline]
        fn sample_block(rng: &mut Rng, start: u32, end: u32, need_init: usize, dst: &mut [u32]) {
            let mut len = 0usize;
            let mut need = need_init as u64;
            let mut rem = (end - start) as u64;
            for i in start..end {
                if need == 0 {
                    break;
                }
                if need == rem {
                    for j in i..end {
                        dst[len] = j;
                        len += 1;
                    }
                    break;
                }
                let take = ((u128::from(rng.next_u64()) * u128::from(rem)) >> 64) < u128::from(need);
                dst[len] = i;
                let t = usize::from(take);
                len += t;
                need -= t as u64;
                rem -= 1;
            }
            debug_assert_eq!(len, need_init);
        }

        let n_threads = pool.map_or_else(rayon::current_num_threads, SpinPool::n_threads);
        if n >= 32_768 && n_threads >= 2 {
            let n_blocks = n_threads.clamp(2, 16);
            let base_seed = self.next_u64();
            if let Some(p) = pool {
                let mut bounds = [(0u32, 0u32, 0usize, 0usize); 16];
                let mut prev_need = 0usize;
                for b in 0..n_blocks {
                    let s = (b * n) / n_blocks;
                    let e = ((b + 1) * n) / n_blocks;
                    let cum_need = (((e as u128) * (target as u128)) / (n as u128)) as usize;
                    let need_b = cum_need - prev_need;
                    bounds[b] = (s as u32, e as u32, prev_need, need_b);
                    prev_need = cum_need;
                }
                let out_ptr = SyncPtr(out.as_mut_ptr());
                p.run_tasks(n_blocks, &|b| {
                    let (s, e, off, need_b) = bounds[b];
                    let dst = unsafe { std::slice::from_raw_parts_mut(out_ptr.ptr().add(off), need_b) };
                    let mut local_rng = Rng::new(base_seed ^ ((b as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
                    sample_block(&mut local_rng, s, e, need_b, dst);
                });
            } else {
                let mut tasks: Vec<(u32, u32, usize, &mut [u32])> = Vec::with_capacity(n_blocks);
                let mut rem_slice = out.as_mut_slice();
                let mut prev_need = 0usize;
                for b in 0..n_blocks {
                    let s = (b * n) / n_blocks;
                    let e = ((b + 1) * n) / n_blocks;
                    let cum_need = (((e as u128) * (target as u128)) / (n as u128)) as usize;
                    let need_b = cum_need - prev_need;
                    prev_need = cum_need;
                    let (head, tail) = rem_slice.split_at_mut(need_b);
                    rem_slice = tail;
                    tasks.push((s as u32, e as u32, need_b, head));
                }
                tasks.into_par_iter().enumerate().for_each(|(b, (s, e, need_b, dst))| {
                    let mut local_rng = Rng::new(base_seed ^ ((b as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
                    sample_block(&mut local_rng, s, e, need_b, dst);
                });
            }
        } else {
            sample_block(self, 0, n as u32, target, out.as_mut_slice());
        }
    }
}

#[inline]
fn padded_dim(out_dim: usize) -> usize {
    if out_dim == 1 { 1 } else { (out_dim + 3) & !3 }
}

/// Branchless range-reduced degree-6 polynomial approximation to `exp(x)` on `x in [-80.0, 20.0]`.
/// Max relative error < 2e-7 across the full range; compiles to straight-line AVX2/FMA SIMD.
#[inline(always)]
fn fast_exp_f32(x: f32) -> f32 {
    const INV_LN2: f32 = 1.4426950408889634;
    const LN2_HI: f32 = 0.693145751953125;
    const LN2_LO: f32 = 1.428606765330187e-6;
    let kf = (x * INV_LN2).round_ties_even();
    let k = kf as i32;
    let r = (x - kf * LN2_HI) - kf * LN2_LO;
    let p = (((((1.0 / 720.0) * r + (1.0 / 120.0)) * r + (1.0 / 24.0)) * r + (1.0 / 6.0)) * r + 0.5) * r + 1.0;
    let poly = p * r + 1.0;
    let scale = f32::from_bits(((k + 127) as u32) << 23);
    poly * scale
}

/// Fold-local feature binner and standardizer (NaN-safe, supports numeric and categorical features).
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Binner {
    #[cfg_attr(
        feature = "serde",
        serde(
            default = "crate::default_format_version",
            with = "crate::serde_util::format_version"
        )
    )]
    pub format_version: u32,
    pub n_features: usize,
    pub mean: Vec<f64>,
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_util::vec_f64_nonfinite"))]
    pub sd: Vec<f64>,
    /// Strictly increasing upper bin edges for each numeric feature (at most 254 cutpoints -> 255 bins).
    pub edges: Vec<Vec<f32>>,
    /// True for features treated as unordered categoricals (optimal Fisher subset splits).
    pub is_categorical: Vec<bool>,
    /// For categorical feature `j`, sorted `(raw_code, bin_id)` pairs (`bin_id < 254`; unseen -> `MISSING_BIN`).
    pub cat_maps: Vec<Vec<(f64, u8)>>,
    /// Number of non-missing bins per categorical feature (0 for numeric features, which use `edges.len() + 1`).
    pub cat_n_bins: Vec<usize>,
    /// Mean standardized feature value `x_norm` per bin `[k][256]` (0.0 for missing/empty/categorical).
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_util::bin_mid_norm"))]
    pub bin_mid_norm: Vec<[f32; 256]>,
}

#[cfg(feature = "serde")]
impl Binner {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }

    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }
}

/// Column-major binned dataset ready for fast histogram scans.
pub struct BinnedData {
    pub n: usize,
    pub k: usize,
    /// `bins[j * n + i]` in `0..=254`, or `MISSING_BIN` (255) for NaN/Inf/unseen category.
    pub bins: Vec<u8>,
    /// Number of non-missing bins per feature (`<= 255`).
    pub n_bins: Vec<usize>,
    /// True for categorical features (unordered subset splits; excluded from linear leaf slopes).
    pub is_categorical: Vec<bool>,
    /// Standardized, clamped feature values `x_norm[j * n + i]` in `[-3, 3]` (0 for missing/categorical).
    pub x_norm: Vec<f32>,
    /// Unclamped centered raw feature values `(v - mean_j) as f32` (NaN for missing), used when
    /// `Config::linear_raw_scale = true` to match LightGBM `linear_tree` exact ridge behavior.
    pub x_raw: Vec<f32>,
    /// Training feature standard deviations `[k]`.
    pub sd: Vec<f64>,
    /// Per-feature mean `x_norm` representative for each `u8` bin (0.0 for missing/categorical).
    pub bin_mid_norm: Vec<[f32; 256]>,
    /// True when predict-only binning encoded missing entries as `f32::NAN` in `x_norm` so compiled
    /// linear leaves can skip `d.bins` reads.
    pub x_norm_nan_missing: bool,
}

impl Binner {
    /// Fit quantile bin edges and mean/sd on column-major numeric `cols[j][i]` (ignoring NaN/Inf).
    pub fn fit(cols: &[Vec<f64>]) -> Self {
        let is_cat = vec![false; cols.len()];
        Self::fit_with_categorical(cols, &is_cat)
    }

    /// Validated `Binner::fit` returning `Err` instead of panicking on malformed inputs.
    pub fn try_fit(cols: &[Vec<f64>]) -> Result<Self, crate::VgbtError> {
        let is_cat = vec![false; cols.len()];
        Self::try_fit_with_categorical(cols, &is_cat)
    }

    /// Validated `Binner::fit_with_categorical` returning `Err` instead of panicking on malformed inputs.
    pub fn try_fit_with_categorical(cols: &[Vec<f64>], is_categorical: &[bool]) -> Result<Self, crate::VgbtError> {
        let k = cols.len();
        if k == 0 {
            return Err(crate::VgbtError::EmptyInput("cols must have at least 1 feature"));
        }
        if k > u16::MAX as usize {
            return Err(crate::VgbtError::FeatureLimitExceeded { got: k, max: u16::MAX as usize });
        }
        if is_categorical.len() != k {
            return Err(crate::VgbtError::DimensionMismatch {
                context: "is_categorical",
                expected: k,
                got: is_categorical.len(),
            });
        }
        let n = cols[0].len();
        for col in cols.iter().skip(1) {
            if col.len() != n {
                return Err(crate::VgbtError::DimensionMismatch {
                    context: "feature column length",
                    expected: n,
                    got: col.len(),
                });
            }
        }
        Ok(Self::fit_with_categorical(cols, is_categorical))
    }

    /// Fit bin edges (for numeric columns) and category-to-bin maps (for categorical columns where
    /// `is_categorical[j]` is true). Categorical values are finite numeric category codes (`NaN` = missing).
    /// When a categorical feature has more than 254 distinct values, the 253 most frequent keep unique
    /// bins and all rarer values are grouped into bin 253.
    pub fn fit_with_categorical(cols: &[Vec<f64>], is_categorical: &[bool]) -> Self {
        let k = cols.len();
        assert!(k <= u16::MAX as usize, "feature count {k} exceeds u16::MAX ({})", u16::MAX);
        assert_eq!(is_categorical.len(), k, "is_categorical length must match cols.len()");
        let mut mean = vec![0.0; k];
        let mut sd = vec![f64::INFINITY; k];
        let mut edges = Vec::with_capacity(k);
        let mut cat_maps = Vec::with_capacity(k);
        let mut cat_n_bins = vec![0usize; k];
        let mut bin_mid_norm = vec![[0.0f32; 256]; k];
        for j in 0..k {
            if is_categorical[j] {
                edges.push(Vec::new());
                let mut finite: Vec<f64> = cols[j]
                    .iter()
                    .copied()
                    .filter(|v| v.is_finite())
                    .map(|v| if v == 0.0 { 0.0 } else { v })
                    .collect();
                if finite.is_empty() {
                    cat_maps.push(Vec::new());
                    cat_n_bins[j] = 1;
                    continue;
                }
                finite.sort_by(f64::total_cmp);
                let mut counts: Vec<(f64, usize)> = Vec::new();
                let mut i = 0;
                while i < finite.len() {
                    let v = finite[i];
                    let mut c = 1usize;
                    while i + c < finite.len() && finite[i + c].to_bits() == v.to_bits() {
                        c += 1;
                    }
                    counts.push((v, c));
                    i += c;
                }
                // Order by descending frequency (deterministic value tie-break) so top 253 stay distinct.
                counts.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.total_cmp(&b.0)));
                let max_cats = MAX_VAL_BINS - 1; // 254 (0..=253), leaving 255 = MISSING_BIN
                let mut map: Vec<(f64, u8)> = Vec::with_capacity(counts.len());
                let n_bins_j = counts.len().min(max_cats);
                for (rank, &(val, _)) in counts.iter().enumerate() {
                    let bin = if counts.len() > max_cats && rank >= max_cats - 1 {
                        (max_cats - 1) as u8
                    } else {
                        rank as u8
                    };
                    map.push((val, bin));
                }
                map.sort_by(|a, b| a.0.total_cmp(&b.0));
                cat_maps.push(map);
                cat_n_bins[j] = n_bins_j.max(1);
                continue;
            }
            cat_maps.push(Vec::new());
            let mut finite: Vec<f64> = cols[j].iter().copied().filter(|v| v.is_finite()).collect();
            if finite.is_empty() {
                edges.push(Vec::new());
                continue;
            }
            let m = finite.iter().sum::<f64>() / finite.len() as f64;
            let var = finite.iter().map(|v| (v - m).powi(2)).sum::<f64>() / finite.len() as f64;
            let s = var.sqrt();
            mean[j] = m;
            if s <= 1e-12 {
                sd[j] = f64::INFINITY;
                edges.push(Vec::new());
                continue;
            }
            sd[j] = s;
            finite.sort_by(f64::total_cmp);
            let mut e: Vec<f32> = (1..MAX_VAL_BINS)
                .map(|q| finite[q * (finite.len() - 1) / MAX_VAL_BINS] as f32)
                .collect();
            e.dedup();
            // Compute per-bin mean x_norm on training finite values for u8 bin-midpoint eval and linear splits.
            let mut bsum = [0.0f64; 256];
            let mut bcnt = [0usize; 256];
            for &v in &finite {
                let vf = v as f32;
                let bi = e.partition_point(|edge| *edge < vf).min(MAX_VAL_BINS - 1);
                let z = ((v - m) / s).clamp(-f64::from(CLAMP_X), f64::from(CLAMP_X));
                bsum[bi] += z;
                bcnt[bi] += 1;
            }
            for bi in 0..MAX_VAL_BINS {
                if bcnt[bi] > 0 {
                    bin_mid_norm[j][bi] = (bsum[bi] / bcnt[bi] as f64) as f32;
                }
            }
            edges.push(e);
        }
        Self {
            format_version: crate::ARTIFACT_FORMAT_VERSION,
            n_features: k,
            mean,
            sd,
            edges,
            is_categorical: is_categorical.to_vec(),
            cat_maps,
            cat_n_bins,
            bin_mid_norm,
        }
    }

    pub fn apply(&self, cols: &[Vec<f64>]) -> BinnedData {
        let k = self.n_features;
        let n = cols.first().map_or(0, Vec::len);
        let mut bins = vec![0u8; k * n];
        let mut x_norm = vec![0.0f32; k * n];
        let mut x_raw = vec![0.0f32; k * n];
        let mut n_bins = Vec::with_capacity(k);
        for j in 0..k {
            let col = &cols[j];
            let b_out = &mut bins[j * n..(j + 1) * n];
            let x_out = &mut x_norm[j * n..(j + 1) * n];
            let r_out = &mut x_raw[j * n..(j + 1) * n];
            if self.is_categorical[j] {
                let map = &self.cat_maps[j];
                n_bins.push(self.cat_n_bins[j].max(1));
                for i in 0..n {
                    let raw_v = col[i];
                    if raw_v.is_finite() {
                        let v = if raw_v == 0.0 { 0.0 } else { raw_v };
                        b_out[i] = match map.binary_search_by(|(kv, _)| kv.total_cmp(&v)) {
                            Ok(pos) => map[pos].1,
                            Err(_) => MISSING_BIN,
                        };
                    } else {
                        b_out[i] = MISSING_BIN;
                    }
                    x_out[i] = 0.0;
                    r_out[i] = 0.0;
                }
                continue;
            }
            let e = &self.edges[j];
            n_bins.push((e.len() + 1).min(MAX_VAL_BINS));
            let m = self.mean[j];
            let s = self.sd[j];
            for i in 0..n {
                let v = col[i];
                if v.is_finite() {
                    let vf = v as f32;
                    b_out[i] = e.partition_point(|edge| *edge < vf).min(MAX_VAL_BINS - 1) as u8;
                    let z = if s.is_finite() { ((v - m) / s) as f32 } else { 0.0 };
                    x_out[i] = z.clamp(-CLAMP_X, CLAMP_X);
                    r_out[i] = (v - m) as f32;
                } else {
                    b_out[i] = MISSING_BIN;
                    x_out[i] = 0.0;
                    r_out[i] = f32::NAN;
                }
            }
        }
        BinnedData {
            n,
            k,
            bins,
            n_bins,
            is_categorical: self.is_categorical.clone(),
            x_norm,
            x_raw,
            sd: self.sd.clone(),
            bin_mid_norm: self.bin_mid_norm.clone(),
            x_norm_nan_missing: false,
        }
    }

    /// Predict-only binning skipping `x_raw`, skipping columns not in `used_mask`, and computing
    /// `x_norm` (with `f32::NAN` for missing values) only for columns in `lin_used_mask`.
    pub fn apply_predict(
        &self,
        cols: &[Vec<f64>],
        used_mask: Option<&[bool]>,
        lin_used_mask: Option<&[bool]>,
    ) -> BinnedData {
        let slices: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
        self.apply_predict_cols(&slices, used_mask, lin_used_mask)
    }

    /// Zero-copy slice-based variant of [`Binner::apply_predict`].
    pub fn apply_predict_cols(
        &self,
        cols: &[&[f64]],
        used_mask: Option<&[bool]>,
        lin_used_mask: Option<&[bool]>,
    ) -> BinnedData {
        let k = self.n_features;
        let n = cols.first().map_or(0, |c| c.len());
        let any_lin = lin_used_mask.map_or(true, |m| m.iter().any(|&b| b));
        let mut bins = vec![0u8; k * n];
        let mut x_norm = if any_lin { vec![0.0f32; k * n] } else { Vec::new() };
        let mut n_bins = Vec::with_capacity(k);
        for j in 0..k {
            let is_used = used_mask.map_or(true, |m| m[j]);
            if self.is_categorical[j] {
                n_bins.push(self.cat_n_bins[j].max(1));
                if !is_used {
                    continue;
                }
                let col = &cols[j];
                let b_out = &mut bins[j * n..(j + 1) * n];
                let map = &self.cat_maps[j];
                for i in 0..n {
                    let raw_v = col[i];
                    if raw_v.is_finite() {
                        let v = if raw_v == 0.0 { 0.0 } else { raw_v };
                        b_out[i] = match map.binary_search_by(|(kv, _)| kv.total_cmp(&v)) {
                            Ok(pos) => map[pos].1,
                            Err(_) => MISSING_BIN,
                        };
                    } else {
                        b_out[i] = MISSING_BIN;
                    }
                }
                continue;
            }
            let e = &self.edges[j];
            n_bins.push((e.len() + 1).min(MAX_VAL_BINS));
            let need_x = any_lin && lin_used_mask.map_or(true, |m| m[j]);
            if !is_used && !need_x {
                continue;
            }
            let col = &cols[j];
            let b_out = &mut bins[j * n..(j + 1) * n];
            let small_edges = e.len() <= 16;
            if need_x {
                let x_out = &mut x_norm[j * n..(j + 1) * n];
                let m = self.mean[j];
                let s = self.sd[j];
                let inv_s = if s.is_finite() { 1.0 / s } else { 0.0 };
                for i in 0..n {
                    let v = col[i];
                    if v.is_finite() {
                        let vf = v as f32;
                        let bi = if small_edges {
                            let mut pos = 0usize;
                            while pos < e.len() && e[pos] < vf {
                                pos += 1;
                            }
                            pos
                        } else {
                            e.partition_point(|edge| *edge < vf)
                        };
                        b_out[i] = bi.min(MAX_VAL_BINS - 1) as u8;
                        let z = if s.is_finite() { ((v - m) * inv_s) as f32 } else { 0.0 };
                        x_out[i] = z.clamp(-CLAMP_X, CLAMP_X);
                    } else {
                        b_out[i] = MISSING_BIN;
                        x_out[i] = f32::NAN;
                    }
                }
            } else if small_edges {
                for i in 0..n {
                    let v = col[i];
                    if v.is_finite() {
                        let vf = v as f32;
                        let mut pos = 0usize;
                        while pos < e.len() && e[pos] < vf {
                            pos += 1;
                        }
                        b_out[i] = pos.min(MAX_VAL_BINS - 1) as u8;
                    } else {
                        b_out[i] = MISSING_BIN;
                    }
                }
            } else {
                for i in 0..n {
                    let v = col[i];
                    if v.is_finite() {
                        let vf = v as f32;
                        b_out[i] = e.partition_point(|edge| *edge < vf).min(MAX_VAL_BINS - 1) as u8;
                    } else {
                        b_out[i] = MISSING_BIN;
                    }
                }
            }
        }
        BinnedData {
            n,
            k,
            bins,
            n_bins,
            is_categorical: self.is_categorical.clone(),
            x_norm,
            x_raw: Vec::new(),
            sd: self.sd.clone(),
            bin_mid_norm: self.bin_mid_norm.clone(),
            x_norm_nan_missing: true,
        }
    }
}

impl BinnedData {
    /// Extract a subset of rows by index into a new `BinnedData` with identical bin geometry.
    pub fn subset_rows(&self, rows: &[usize]) -> Self {
        let m = rows.len();
        let k = self.k;
        let mut bins = vec![0u8; k * m];
        let mut x_norm = vec![0.0f32; k * m];
        let mut x_raw = vec![0.0f32; k * m];
        for j in 0..k {
            let src_b = &self.bins[j * self.n..(j + 1) * self.n];
            let src_x = &self.x_norm[j * self.n..(j + 1) * self.n];
            let src_r = &self.x_raw[j * self.n..(j + 1) * self.n];
            let dst_b = &mut bins[j * m..(j + 1) * m];
            let dst_x = &mut x_norm[j * m..(j + 1) * m];
            let dst_r = &mut x_raw[j * m..(j + 1) * m];
            for (t, &i) in rows.iter().enumerate() {
                dst_b[t] = src_b[i];
                dst_x[t] = src_x[i];
                dst_r[t] = src_r[i];
            }
        }
        Self {
            n: m,
            k,
            bins,
            n_bins: self.n_bins.clone(),
            is_categorical: self.is_categorical.clone(),
            x_norm,
            x_raw,
            sd: self.sd.clone(),
            bin_mid_norm: self.bin_mid_norm.clone(),
            x_norm_nan_missing: self.x_norm_nan_missing,
        }
    }
}

/// Target discretization geometry for distributional heads.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TargetBins {
    /// Strictly increasing interior cutpoints (length B - 1).
    pub cuts: Vec<f64>,
    /// Empirical training mean of raw y in each of the B bins.
    pub bin_means: Vec<f64>,
    /// Per-bin split-gain weights (length B for softmax/HL-Gauss, or B - 1 for ordinal).
    pub weights: Vec<f64>,
}

impl TargetBins {
    /// Uniform quantile bins on `y`.
    pub fn uniform(y: &[f64], n_bins: usize) -> Self {
        let probs: Vec<f64> = (1..n_bins).map(|q| q as f64 / n_bins as f64).collect();
        Self::from_quantiles(y, &probs, None)
    }

    /// Asymmetric tail-concentrated quantile bins.
    pub fn tail_focused(y: &[f64], probs: &[f64], tail_weight: f64) -> Self {
        let mut w = vec![1.0; probs.len() + 1];
        if tail_weight != 1.0 && !w.is_empty() {
            let b = w.len();
            w[0] = tail_weight;
            w[b - 1] = tail_weight;
            if b >= 4 {
                w[1] = 0.5 * (1.0 + tail_weight);
                w[b - 2] = 0.5 * (1.0 + tail_weight);
            }
        }
        Self::from_quantiles(y, probs, Some(w))
    }

    pub fn from_quantiles(y: &[f64], probs: &[f64], weights: Option<Vec<f64>>) -> Self {
        Self::from_quantiles_with_cuts(y, probs, &[], weights)
    }

    /// Build quantile bins on `y`, merging any caller-supplied explicit `extra_cuts` (such as a
    /// fixed risk threshold `0.5`) into the sorted cutpoint grid.
    pub fn from_quantiles_with_cuts(
        y: &[f64],
        probs: &[f64],
        extra_cuts: &[f64],
        weights: Option<Vec<f64>>,
    ) -> Self {
        let mut s: Vec<f64> = y.iter().copied().filter(|v| v.is_finite()).collect();
        s.sort_by(f64::total_cmp);
        let m = s.len();
        let mut cuts: Vec<f64> = probs
            .iter()
            .map(|&p| {
                let pos = ((m - 1) as f64 * p).clamp(0.0, (m - 1) as f64);
                let lo = pos.floor() as usize;
                let hi = pos.ceil() as usize;
                s[lo] + (pos - lo as f64) * (s[hi] - s[lo])
            })
            .collect();
        for &c in extra_cuts {
            if c.is_finite() {
                cuts.push(c);
            }
        }
        cuts.sort_by(f64::total_cmp);
        cuts.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);
        let b = cuts.len() + 1;
        let mut sums = vec![0.0; b];
        let mut cnts = vec![0usize; b];
        for &v in &s {
            let idx = cuts.partition_point(|&c| c < v);
            sums[idx] += v;
            cnts[idx] += 1;
        }
        let global_mean = s.iter().sum::<f64>() / m as f64;
        let bin_means: Vec<f64> = (0..b)
            .map(|k| if cnts[k] > 0 { sums[k] / cnts[k] as f64 } else { global_mean })
            .collect();
        let w = match weights {
            Some(wv) if wv.len() == b => wv,
            _ => vec![1.0; b],
        };
        Self { cuts, bin_means, weights: w }
    }

    #[inline]
    pub fn n_bins(&self) -> usize {
        self.bin_means.len()
    }

    #[inline]
    pub fn bin_of(&self, y: f64) -> usize {
        self.cuts.partition_point(|&c| c < y)
    }

    /// Invert a row's bin probability vector `probs` (length `n_bins()`, summing to 1) at quantile
    /// level `tau in (0, 1)`. Uses logit-linear CDF interpolation between interior cutpoints (exact
    /// for logistic/exponential tails and linear near the median) and mean-preserving exponential
    /// tails beyond the outermost cutpoints, guaranteeing a continuous, monotonically non-decreasing
    /// quantile function with no quantile crossing.
    pub fn quantile_from_probs(&self, probs: &[f64], tau: f64) -> f64 {
        #[inline]
        fn logit_clamped(p: f64) -> f64 {
            let pc = p.clamp(1e-9, 1.0 - 1e-9);
            (pc / (1.0 - pc)).ln()
        }
        let b = self.n_bins();
        let m = self.cuts.len();
        assert_eq!(probs.len(), b);
        if m == 0 {
            return self.bin_means[0];
        }
        let tau = tau.clamp(1e-12, 1.0 - 1e-12);
        let p0 = probs[0].max(0.0);
        if tau <= p0 {
            let mu_lo = (self.cuts[0] - self.bin_means[0]).max(1e-6);
            return self.cuts[0] - mu_lo * (p0.max(1e-12) / tau).ln();
        }
        let mut cdf = p0;
        let lt = logit_clamped(tau);
        for k in 0..(m - 1) {
            let next_cdf = (cdf + probs[k + 1].max(0.0)).min(1.0);
            if tau <= next_cdf {
                let l0 = logit_clamped(cdf);
                let l1 = logit_clamped(next_cdf);
                let t = if l1 - l0 > 1e-12 {
                    ((lt - l0) / (l1 - l0)).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                return self.cuts[k] + t * (self.cuts[k + 1] - self.cuts[k]);
            }
            cdf = next_cdf;
        }
        let p_hi = (1.0 - cdf).max(probs[b - 1]).max(1e-12);
        let mu_hi = (self.bin_means[b - 1] - self.cuts[m - 1]).max(1e-6);
        self.cuts[m - 1] + mu_hi * (p_hi / (1.0 - tau)).ln()
    }

    /// Evaluate the upper-tail exceedance probability `P(Y > threshold | probs)` consistent with
    /// `quantile_from_probs`: exact when `threshold` is in `cuts`, logit-linear between
    /// interior cutpoints, and mean-preserving exponential beyond the outermost cutpoints.
    pub fn prob_gt_from_probs(&self, probs: &[f64], threshold: f64) -> f64 {
        #[inline]
        fn logit_clamped(p: f64) -> f64 {
            let pc = p.clamp(1e-9, 1.0 - 1e-9);
            (pc / (1.0 - pc)).ln()
        }
        let b = self.n_bins();
        let m = self.cuts.len();
        assert_eq!(probs.len(), b);
        if m == 0 {
            return if self.bin_means[0] > threshold { 1.0 } else { 0.0 };
        }
        let p0 = probs[0].max(0.0);
        if threshold < self.cuts[0] - 1e-12 {
            let mu_lo = (self.cuts[0] - self.bin_means[0]).max(1e-6);
            let p_le = p0 * (-(self.cuts[0] - threshold) / mu_lo).exp();
            return (1.0 - p_le).clamp(0.0, 1.0);
        }
        let mut cdf = p0;
        for k in 0..m {
            if (threshold - self.cuts[k]).abs() <= 1e-12 {
                return (1.0 - cdf).clamp(0.0, 1.0);
            }
            if k + 1 < m {
                let next_cdf = (cdf + probs[k + 1].max(0.0)).min(1.0);
                if threshold < self.cuts[k + 1] - 1e-12 {
                    let span = (self.cuts[k + 1] - self.cuts[k]).max(1e-15);
                    let t = (threshold - self.cuts[k]) / span;
                    let l0 = logit_clamped(cdf);
                    let l1 = logit_clamped(next_cdf);
                    let lf = l0 + t * (l1 - l0);
                    let f_thr = 1.0 / (1.0 + (-lf).exp());
                    return (1.0 - f_thr).clamp(0.0, 1.0);
                }
                cdf = next_cdf;
            }
        }
        let p_hi = (1.0 - cdf).max(0.0);
        let mu_hi = (self.bin_means[b - 1] - self.cuts[m - 1]).max(1e-6);
        (p_hi * (-(threshold - self.cuts[m - 1]) / mu_hi).exp()).clamp(0.0, 1.0)
    }
}

/// Exact L2 isotonic projection onto non-increasing sequences via Pool Adjacent Violators (PAVA).
fn isotonic_decreasing(v: &mut [f64]) {
    let m = v.len();
    if m <= 1 {
        return;
    }
    let mut sum = [0.0f64; 128];
    let mut cnt = [0usize; 128];
    let mut top = 0usize;
    debug_assert!(m <= 128);
    for &x in v.iter() {
        sum[top] = x;
        cnt[top] = 1;
        top += 1;
        while top >= 2 && sum[top - 2] * (cnt[top - 1] as f64) < sum[top - 1] * (cnt[top - 2] as f64) {
            sum[top - 2] += sum[top - 1];
            cnt[top - 2] += cnt[top - 1];
            top -= 1;
        }
    }
    let mut pos = 0;
    for b in 0..top {
        let val = sum[b] / cnt[b] as f64;
        for _ in 0..cnt[b] {
            v[pos] = val;
            pos += 1;
        }
    }
}

/// Hosking-Wallis probability-weighted moments estimator for GPD shape parameter xi > 0.
pub fn estimate_gpd_xi(exceed: &[f64]) -> f64 {
    let mut s: Vec<f64> = exceed.iter().copied().filter(|v| v.is_finite() && *v > 0.0).collect();
    if s.len() < 10 {
        return 0.25;
    }
    s.sort_by(f64::total_cmp);
    let n = s.len() as f64;
    let b0 = s.iter().sum::<f64>() / n;
    let b1 = s
        .iter()
        .enumerate()
        .map(|(i, &v)| v * (1.0 - (i as f64 + 0.5) / n))
        .sum::<f64>()
        / n;
    let denom = b0 - 2.0 * b1;
    if denom <= 1e-12 {
        0.25
    } else {
        (2.0 - b0 / denom).clamp(0.15, 0.85)
    }
}

/// Supported scalar and distributional loss heads.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Loss {
    /// Ordinary squared error (1 output).
    L2,
    /// Multi-output squared error with shared vector-leaf trees (`n_outputs >= 1`).
    /// Targets `y` are row-major `[n * n_outputs]`; non-finite (`NaN`) target entries are masked
    /// (`g = 0, h = 0`) in training and skipped in base initialization and validation loss.
    /// `Model::predict_raw` returns the row-major `[n * n_outputs]` prediction matrix.
    MultiL2 { n_outputs: usize },
    /// Smooth Pseudo-Huber loss with scale delta (1 output).
    PseudoHuber { delta: f64 },
    /// Bounded-gradient Generalized Pareto log-scale loss for positive exceedances `e > 0` (1 output).
    /// Models `log sigma(x)` with shape `xi > 0`; gradient `(1 - e/sigma) / (1 + xi * e/sigma)` lies in `[-1/xi, 1]`.
    GpdScale { xi: f64 },
    /// Compound Poisson-Gamma log-link Tweedie regression for non-negative targets `y >= 0` (1 output).
    /// Requires `1.0 < power < 2.0` (e.g. `1.5` or `1.8`). Models `F = log E[y | x]`; `predict` returns `exp(F)`.
    /// Per-row Newton steps `-g/h` are bounded in `[-1/(2 - p), +1/(p - 1)]` for all `y >= 0`.
    Tweedie { power: f64 },
    /// Binary logistic classification (`y in {0, 1}`, 1 logit output; `predict` returns `P(y = 1 | x)`).
    BinaryLogLoss,
    /// K-class multiclass softmax cross-entropy (`y in {0, ..., n_classes - 1}`, `n_classes` logit outputs).
    Multiclass { n_classes: usize },
    /// Multiclass softmax cross-entropy over B target bins (B outputs).
    Softmax(TargetBins),
    /// HL-Gauss: softmax cross-entropy against Gaussian-smoothed bin targets (B outputs).
    /// `sigma_bins` is the smoothing standard deviation in bin-index units (typical: 0.75).
    HlGauss { bins: TargetBins, sigma_bins: f64 },
    /// Ordinal cumulative binary logistic heads predicting S_k(x) = P(y > cut_k | x) (B - 1 outputs).
    Ordinal(TargetBins),
    /// Value-weighted, variance-scaled ordinal cumulative logistic heads: weights cutoff k by
    /// `cut_weights[k]` in both split gain and validation early stopping, and scales leaf L2
    /// regularization by `lam_scales[k]` so extreme tail cutoffs are not over-shrunk.
    OrdinalWeighted { bins: TargetBins, cut_weights: Vec<f64>, lam_scales: Vec<f64> },
}

impl Loss {
    /// Construct a value-weighted, variance-scaled ordinal head automatically from `(bins, y)`.
    /// Cutoff `k` is weighted by `delta_k * sqrt(p_k * (1 - p_k))` (its standard-deviation
    /// contribution to `E[y | x]`), normalized to mean 1, with leaf penalty scaled by
    /// `(4 * p_k * (1 - p_k)).clamp(0.08, 1.0)`.
    pub fn ordinal_value_weighted(bins: TargetBins, y: &[f64]) -> Self {
        let m = bins.cuts.len();
        let n = y.len().max(1) as f64;
        let mut above = vec![0.0; m];
        for &v in y {
            let b = bins.bin_of(v);
            for k in 0..b {
                above[k] += 1.0;
            }
        }
        let mut raw_w = vec![1.0; m];
        let mut lam_scales = vec![1.0; m];
        for k in 0..m {
            let p = ((above[k] + 0.5) / (n + 1.0)).clamp(1e-4, 1.0 - 1e-4);
            let var = p * (1.0 - p);
            let delta = (bins.bin_means[k + 1] - bins.bin_means[k]).max(1e-9);
            raw_w[k] = delta * var.sqrt();
            lam_scales[k] = (4.0 * var).clamp(0.08, 1.0);
        }
        let mean_w = (raw_w.iter().sum::<f64>() / m.max(1) as f64).max(1e-12);
        let cut_weights: Vec<f64> = raw_w.iter().map(|&w| w / mean_w).collect();
        Loss::OrdinalWeighted { bins, cut_weights, lam_scales }
    }

    pub fn n_outputs(&self) -> usize {
        match self {
            Loss::L2
            | Loss::PseudoHuber { .. }
            | Loss::GpdScale { .. }
            | Loss::Tweedie { .. }
            | Loss::BinaryLogLoss => 1,
            Loss::Multiclass { n_classes } => *n_classes,
            Loss::MultiL2 { n_outputs } => *n_outputs,
            Loss::Softmax(tb) | Loss::HlGauss { bins: tb, .. } => tb.n_bins(),
            Loss::Ordinal(tb) | Loss::OrdinalWeighted { bins: tb, .. } => tb.cuts.len(),
        }
    }

    pub fn target_bins(&self) -> Option<&TargetBins> {
        match self {
            Loss::Softmax(tb)
            | Loss::HlGauss { bins: tb, .. }
            | Loss::Ordinal(tb)
            | Loss::OrdinalWeighted { bins: tb, .. } => Some(tb),
            _ => None,
        }
    }

    pub fn split_weights(&self) -> Vec<f64> {
        match self {
            Loss::L2
            | Loss::PseudoHuber { .. }
            | Loss::GpdScale { .. }
            | Loss::Tweedie { .. }
            | Loss::BinaryLogLoss => vec![1.0],
            Loss::Multiclass { n_classes } => vec![1.0; *n_classes],
            Loss::MultiL2 { n_outputs } => vec![1.0; *n_outputs],
            Loss::Softmax(tb) | Loss::HlGauss { bins: tb, .. } => tb.weights.clone(),
            Loss::Ordinal(tb) => (0..tb.cuts.len())
                .map(|k| 0.5 * (tb.weights[k] + tb.weights[k + 1]))
                .collect(),
            Loss::OrdinalWeighted { cut_weights, .. } => cut_weights.clone(),
        }
    }

    pub fn lambda_scales(&self) -> Vec<f64> {
        match self {
            Loss::OrdinalWeighted { lam_scales, .. } => lam_scales.clone(),
            _ => vec![1.0; self.n_outputs()],
        }
    }

    /// Initial base margins (length `n_outputs()`).
    pub fn init_base(&self, y: &[f64]) -> Vec<f64> {
        let n = y.len() as f64;
        match self {
            Loss::L2 | Loss::PseudoHuber { .. } => vec![y.iter().sum::<f64>() / n],
            Loss::MultiL2 { n_outputs } => {
                let m = *n_outputs;
                assert!(m >= 1, "MultiL2 requires n_outputs >= 1");
                assert_eq!(y.len() % m, 0, "MultiL2 y length must be a multiple of n_outputs");
                let mut sum = vec![0.0; m];
                let mut cnt = vec![0usize; m];
                for row in y.chunks_exact(m) {
                    for k in 0..m {
                        if row[k].is_finite() {
                            sum[k] += row[k];
                            cnt[k] += 1;
                        }
                    }
                }
                (0..m)
                    .map(|k| if cnt[k] > 0 { sum[k] / cnt[k] as f64 } else { 0.0 })
                    .collect()
            }
            Loss::GpdScale { xi } => {
                // Exact 1D MLE for constant log-scale f via damped Newton steps.
                let mean_e = (y.iter().sum::<f64>() / n).max(1e-9);
                let mut f = (mean_e * (1.0 - xi).clamp(0.1, 1.0)).max(1e-9).ln();
                for _ in 0..20 {
                    let inv_sig = (-f.clamp(-20.0, 20.0)).exp();
                    let (mut sg, mut sh) = (0.0, 0.0);
                    for &e in y {
                        let r = e.max(1e-12) * inv_sig;
                        let d = 1.0 + xi * r;
                        sg += (1.0 - r) / d;
                        sh += (1.0 + xi) * r / (d * d);
                    }
                    let step = (sg / sh.max(1e-6)).clamp(-1.0, 1.0);
                    f -= step;
                    if step.abs() < 1e-8 {
                        break;
                    }
                }
                vec![f]
            }
            Loss::Tweedie { .. } => {
                let mean_y = (y.iter().sum::<f64>() / n).max(1e-9);
                vec![mean_y.ln().clamp(-25.0, 25.0)]
            }
            Loss::BinaryLogLoss => {
                let pos = y.iter().filter(|&&v| v > 0.5).count() as f64;
                let p = ((pos + 0.5) / (n + 1.0)).clamp(1e-6, 1.0 - 1e-6);
                vec![(p / (1.0 - p)).ln()]
            }
            Loss::Multiclass { n_classes } => {
                let b = *n_classes;
                let mut cnt = vec![1e-3; b];
                for &v in y {
                    let cls = (v.round() as isize).clamp(0, (b - 1) as isize) as usize;
                    cnt[cls] += 1.0;
                }
                let tot: f64 = cnt.iter().sum();
                let mut logits: Vec<f64> = cnt.iter().map(|&c| (c / tot).ln()).collect();
                let m = logits.iter().sum::<f64>() / b as f64;
                logits.iter_mut().for_each(|v| *v -= m);
                logits
            }
            Loss::Softmax(tb) | Loss::HlGauss { bins: tb, .. } => {
                let b = tb.n_bins();
                let mut cnt = vec![1e-3; b];
                for &v in y {
                    cnt[tb.bin_of(v)] += 1.0;
                }
                let tot: f64 = cnt.iter().sum();
                let mut logits: Vec<f64> = cnt.iter().map(|&c| (c / tot).ln()).collect();
                let m = logits.iter().sum::<f64>() / b as f64;
                logits.iter_mut().for_each(|v| *v -= m);
                logits
            }
            Loss::Ordinal(tb) | Loss::OrdinalWeighted { bins: tb, .. } => {
                let m = tb.cuts.len();
                let mut above = vec![0.0; m];
                for &v in y {
                    let b = tb.bin_of(v);
                    for k in 0..b {
                        above[k] += 1.0;
                    }
                }
                above
                    .iter()
                    .map(|&c| {
                        let p = ((c + 0.5) / (n + 1.0)).clamp(1e-6, 1.0 - 1e-6);
                        (p / (1.0 - p)).ln()
                    })
                    .collect()
            }
        }
    }

    /// Precompute per-row targets (for HL-Gauss soft distributions or bin indices) once before boosting.
    fn prepare_targets(&self, y: &[f64]) -> PreparedTargets {
        match self {
            Loss::L2 | Loss::PseudoHuber { .. } | Loss::GpdScale { .. } => PreparedTargets::Scalar(y.to_vec()),
            Loss::MultiL2 { n_outputs } => {
                let m = *n_outputs;
                assert!(m >= 1, "MultiL2 requires n_outputs >= 1");
                assert_eq!(y.len() % m, 0, "MultiL2 y length must be a multiple of n_outputs");
                let n_finite = y.iter().filter(|v| v.is_finite()).count();
                PreparedTargets::Multi(y.to_vec(), m, n_finite)
            }
            Loss::Tweedie { .. } => PreparedTargets::Scalar(y.iter().map(|&v| v.max(0.0)).collect()),
            Loss::BinaryLogLoss => {
                PreparedTargets::Scalar(y.iter().map(|&v| if v > 0.5 { 1.0 } else { 0.0 }).collect())
            }
            Loss::Multiclass { n_classes } => {
                let hi = (*n_classes - 1) as isize;
                PreparedTargets::BinIndex(
                    y.iter().map(|&v| (v.round() as isize).clamp(0, hi) as usize).collect(),
                )
            }
            Loss::Softmax(tb) => PreparedTargets::BinIndex(y.iter().map(|&v| tb.bin_of(v)).collect()),
            Loss::Ordinal(tb) | Loss::OrdinalWeighted { bins: tb, .. } => {
                PreparedTargets::BinIndex(y.iter().map(|&v| tb.bin_of(v)).collect())
            }
            Loss::HlGauss { bins: tb, sigma_bins } => {
                let b = tb.n_bins();
                let mut q = vec![0.0f64; y.len() * b];
                let inv_2s2 = 0.5 / (sigma_bins * sigma_bins);
                for (i, &v) in y.iter().enumerate() {
                    let c = tb.bin_of(v) as f64;
                    let row = &mut q[i * b..(i + 1) * b];
                    let mut sum = 0.0;
                    for k in 0..b {
                        let d = k as f64 - c;
                        let w = (-d * d * inv_2s2).exp();
                        row[k] = w;
                        sum += w;
                    }
                    for k in 0..b {
                        row[k] /= sum;
                    }
                }
                PreparedTargets::SoftDist(q, b)
            }
        }
    }

    /// Compute training gradients and Hessians in parallel directly into interleaved `gh`
    /// (`[n * 2 * dim]`, where each row stores `[g_0..g_dim, h_0..h_dim]` with zero-padded tail
    /// lanes `out_dim..dim`), fusing optional `sample_weight` and skipping all loss `ln()` calls.
    fn grad_hess_into(
        &self,
        raw: &[f64],
        targets: &PreparedTargets,
        sample_weight: Option<&[f64]>,
        gh: &mut [f32],
        dim: usize,
        pool: Option<&SpinPool>,
    ) {
        const CHUNK_ROWS: usize = 4096;
        let out_dim = self.n_outputs();
        let stride = 2 * dim;
        let n = raw.len() / out_dim;
        debug_assert_eq!(gh.len(), n * stride);

        let run_chunk = |base_row: usize, gh_chunk: &mut [f32]| {
            let chunk_n = gh_chunk.len() / stride;
            match (self, targets) {
                (Loss::L2, PreparedTargets::Scalar(y)) => {
                    for r_idx in 0..chunk_n {
                        let i = base_row + r_idx;
                        let wi = sample_weight.map_or(1.0, |w| w[i]);
                        let res = raw[i] - y[i];
                        let dst = &mut gh_chunk[r_idx * 2..(r_idx + 1) * 2];
                        dst[0] = (res * wi) as f32;
                        dst[1] = wi as f32;
                    }
                }
                (Loss::MultiL2 { .. }, PreparedTargets::Multi(y, m, _)) => {
                    let m = *m;
                    for r_idx in 0..chunk_n {
                        let i = base_row + r_idx;
                        let wi = sample_weight.map_or(1.0, |w| w[i]);
                        let row = &raw[i * m..(i + 1) * m];
                        let yrow = &y[i * m..(i + 1) * m];
                        let dst = &mut gh_chunk[r_idx * stride..(r_idx + 1) * stride];
                        let (dg, dh) = dst.split_at_mut(dim);
                        for k in 0..m {
                            let yk = yrow[k];
                            if yk.is_finite() {
                                dg[k] = ((row[k] - yk) * wi) as f32;
                                dh[k] = wi as f32;
                            } else {
                                dg[k] = 0.0;
                                dh[k] = 0.0;
                            }
                        }
                        for k in m..dim {
                            dg[k] = 0.0;
                            dh[k] = 0.0;
                        }
                    }
                }
                (Loss::PseudoHuber { delta }, PreparedTargets::Scalar(y)) => {
                    let inv_d = 1.0 / *delta;
                    for r_idx in 0..chunk_n {
                        let i = base_row + r_idx;
                        let wi = sample_weight.map_or(1.0, |w| w[i]);
                        let res = raw[i] - y[i];
                        let t = res * inv_d;
                        let q = 1.0 + t * t;
                        let sq = q.sqrt();
                        let dst = &mut gh_chunk[r_idx * 2..(r_idx + 1) * 2];
                        dst[0] = ((res / sq) * wi) as f32;
                        dst[1] = (wi / (q * sq)) as f32;
                    }
                }
                (Loss::GpdScale { xi }, PreparedTargets::Scalar(y)) => {
                    let xi = *xi;
                    let h_fish = 1.0 / (1.0 + 2.0 * xi);
                    for r_idx in 0..chunk_n {
                        let i = base_row + r_idx;
                        let wi = sample_weight.map_or(1.0, |w| w[i]);
                        let f = raw[i].clamp(-20.0, 20.0);
                        let r = y[i].max(1e-12) * (-f).exp();
                        let gi = (1.0 - r) / (1.0 + xi * r);
                        let dst = &mut gh_chunk[r_idx * 2..(r_idx + 1) * 2];
                        dst[0] = (gi * wi) as f32;
                        dst[1] = (h_fish * wi) as f32;
                    }
                }
                (Loss::Tweedie { power }, PreparedTargets::Scalar(y)) => {
                    let p = power.clamp(1.01, 1.99);
                    let a = 2.0 - p;
                    let b = 1.0 - p;
                    let c = p - 1.0;
                    for r_idx in 0..chunk_n {
                        let i = base_row + r_idx;
                        let wi = sample_weight.map_or(1.0, |w| w[i]);
                        let f = raw[i].clamp(-25.0, 25.0);
                        let e_a = (a * f).exp();
                        let e_b = (b * f).exp();
                        let yi = y[i];
                        let gi = e_a - yi * e_b;
                        let hi = (a * e_a + c * yi * e_b).max(1e-12);
                        let dst = &mut gh_chunk[r_idx * 2..(r_idx + 1) * 2];
                        dst[0] = (gi * wi) as f32;
                        dst[1] = (hi * wi) as f32;
                    }
                }
                (Loss::BinaryLogLoss, PreparedTargets::Scalar(y)) => {
                    for r_idx in 0..chunk_n {
                        let i = base_row + r_idx;
                        let wi = sample_weight.map_or(1.0f32, |w| w[i] as f32);
                        let z = (raw[i] as f32).clamp(-20.0, 20.0);
                        let p = 1.0f32 / (1.0f32 + fast_exp_f32(-z));
                        let dst = &mut gh_chunk[r_idx * 2..(r_idx + 1) * 2];
                        dst[0] = (p - y[i] as f32) * wi;
                        dst[1] = (p * (1.0f32 - p)).max(1e-6f32) * wi;
                    }
                }
                (Loss::Softmax(_), PreparedTargets::BinIndex(bi))
                | (Loss::Multiclass { .. }, PreparedTargets::BinIndex(bi)) => {
                    let b = out_dim;
                    let mut exps_stack = [0.0f32; 64];
                    let mut exps_heap = if b > 64 { vec![0.0f32; b] } else { Vec::new() };
                    let exps: &mut [f32] = if b <= 64 { &mut exps_stack[..b] } else { &mut exps_heap };
                    for r_idx in 0..chunk_n {
                        let i = base_row + r_idx;
                        let wi = sample_weight.map_or(1.0f32, |w| w[i] as f32);
                        let row = &raw[i * b..(i + 1) * b];
                        let mut mx = f64::NEG_INFINITY;
                        for &v in row {
                            if v > mx {
                                mx = v;
                            }
                        }
                        let mut sum_e = 0.0f32;
                        for k in 0..b {
                            let e = fast_exp_f32(((row[k] - mx) as f32).clamp(-80.0, 0.0));
                            exps[k] = e;
                            sum_e += e;
                        }
                        let inv = 1.0f32 / sum_e;
                        let yi = bi[i];
                        let dst = &mut gh_chunk[r_idx * stride..(r_idx + 1) * stride];
                        let (dg, dh) = dst.split_at_mut(dim);
                        for k in 0..b {
                            let p = exps[k] * inv;
                            let target = if k == yi { 1.0f32 } else { 0.0f32 };
                            dg[k] = (p - target) * wi;
                            dh[k] = (2.0f32 * p * (1.0f32 - p)).max(1e-6f32) * wi;
                        }
                        for k in b..dim {
                            dg[k] = 0.0;
                            dh[k] = 0.0;
                        }
                    }
                }
                (Loss::HlGauss { .. }, PreparedTargets::SoftDist(q, b)) => {
                    let b = *b;
                    let mut exps_stack = [0.0f32; 64];
                    let mut exps_heap = if b > 64 { vec![0.0f32; b] } else { Vec::new() };
                    let exps: &mut [f32] = if b <= 64 { &mut exps_stack[..b] } else { &mut exps_heap };
                    for r_idx in 0..chunk_n {
                        let i = base_row + r_idx;
                        let wi = sample_weight.map_or(1.0f32, |w| w[i] as f32);
                        let row = &raw[i * b..(i + 1) * b];
                        let qrow = &q[i * b..(i + 1) * b];
                        let mut mx = f64::NEG_INFINITY;
                        for &v in row {
                            if v > mx {
                                mx = v;
                            }
                        }
                        let mut sum_e = 0.0f32;
                        for k in 0..b {
                            let e = fast_exp_f32(((row[k] - mx) as f32).clamp(-80.0, 0.0));
                            exps[k] = e;
                            sum_e += e;
                        }
                        let inv = 1.0f32 / sum_e;
                        let dst = &mut gh_chunk[r_idx * stride..(r_idx + 1) * stride];
                        let (dg, dh) = dst.split_at_mut(dim);
                        for k in 0..b {
                            let p = exps[k] * inv;
                            dg[k] = (p - qrow[k] as f32) * wi;
                            dh[k] = (2.0f32 * p * (1.0f32 - p)).max(1e-6f32) * wi;
                        }
                        for k in b..dim {
                            dg[k] = 0.0;
                            dh[k] = 0.0;
                        }
                    }
                }
                (Loss::Ordinal(_), PreparedTargets::BinIndex(bi))
                | (Loss::OrdinalWeighted { .. }, PreparedTargets::BinIndex(bi)) => {
                    let m = out_dim;
                    for r_idx in 0..chunk_n {
                        let i = base_row + r_idx;
                        let wi = sample_weight.map_or(1.0f32, |w| w[i] as f32);
                        let row = &raw[i * m..(i + 1) * m];
                        let yi = bi[i];
                        let dst = &mut gh_chunk[r_idx * stride..(r_idx + 1) * stride];
                        let (dg, dh) = dst.split_at_mut(dim);
                        for k in 0..m {
                            let z = (row[k] as f32).clamp(-20.0, 20.0);
                            let p = 1.0f32 / (1.0f32 + fast_exp_f32(-z));
                            let t = if yi > k { 1.0f32 } else { 0.0f32 };
                            dg[k] = (p - t) * wi;
                            dh[k] = (p * (1.0f32 - p)).max(1e-6f32) * wi;
                        }
                        for k in m..dim {
                            dg[k] = 0.0;
                            dh[k] = 0.0;
                        }
                    }
                }
                _ => unreachable!("mismatched loss and targets"),
            }
        };

        if n < CHUNK_ROWS * 2 || (pool.is_none() && inner_seq()) {
            run_chunk(0, gh);
        } else if let Some(p) = pool {
            p.par_chunks_mut(gh, CHUNK_ROWS * stride, |ci, chunk| run_chunk(ci * CHUNK_ROWS, chunk));
        } else {
            gh.par_chunks_mut(CHUNK_ROWS * stride)
                .enumerate()
                .for_each(|(ci, chunk)| run_chunk(ci * CHUNK_ROWS, chunk));
        }
    }

    /// Evaluate exact `f64` mean loss in parallel without allocating `g`/`h` buffers.
    fn eval_loss_prepared(&self, raw: &[f64], targets: &PreparedTargets, pool: Option<&SpinPool>) -> f64 {
        self.eval_loss_prepared_weighted(raw, targets, None, pool)
    }

    /// Evaluate exact `f64` weighted (or unweighted when `weights` is `None`) mean loss in parallel.
    fn eval_loss_prepared_weighted(
        &self,
        raw: &[f64],
        targets: &PreparedTargets,
        weights: Option<&[f64]>,
        pool: Option<&SpinPool>,
    ) -> f64 {
        const CHUNK_ROWS: usize = 4096;
        let out_dim = self.n_outputs();
        let n = raw.len() / out_dim;
        if n == 0 {
            return 0.0;
        }
        let chunk_sum = |start: usize, end: usize| -> (f64, f64) {
            let mut loss = 0.0;
            let mut w_sum = 0.0;
            let w_at = |i: usize| -> f64 { weights.map_or(1.0, |ws| ws[i].max(0.0)) };
            match (self, targets) {
                (Loss::L2, PreparedTargets::Scalar(y)) => {
                    for i in start..end {
                        let wi = w_at(i);
                        let r = raw[i] - y[i];
                        loss += wi * 0.5 * r * r;
                        w_sum += wi;
                    }
                }
                (Loss::MultiL2 { .. }, PreparedTargets::Multi(y, m, _)) => {
                    let m = *m;
                    for i in start..end {
                        let wi = w_at(i);
                        let row = &raw[i * m..(i + 1) * m];
                        let yrow = &y[i * m..(i + 1) * m];
                        for k in 0..m {
                            let yk = yrow[k];
                            if yk.is_finite() {
                                let r = row[k] - yk;
                                loss += wi * 0.5 * r * r;
                                w_sum += wi;
                            }
                        }
                    }
                }
                (Loss::PseudoHuber { delta }, PreparedTargets::Scalar(y)) => {
                    let d2 = delta * delta;
                    let inv_d = 1.0 / *delta;
                    for i in start..end {
                        let wi = w_at(i);
                        let t = (raw[i] - y[i]) * inv_d;
                        loss += wi * d2 * ((1.0 + t * t).sqrt() - 1.0);
                        w_sum += wi;
                    }
                }
                (Loss::GpdScale { xi }, PreparedTargets::Scalar(y)) => {
                    let xi = *xi;
                    let c = 1.0 + 1.0 / xi;
                    for i in start..end {
                        let wi = w_at(i);
                        let f = raw[i].clamp(-20.0, 20.0);
                        let r = y[i].max(1e-12) * (-f).exp();
                        loss += wi * (f + c * (1.0 + xi * r).ln());
                        w_sum += wi;
                    }
                }
                (Loss::Tweedie { power }, PreparedTargets::Scalar(y)) => {
                    let p = power.clamp(1.01, 1.99);
                    let a = 2.0 - p;
                    let b = 1.0 - p;
                    let inv_a = 1.0 / a;
                    let inv_c = 1.0 / (p - 1.0);
                    for i in start..end {
                        let wi = w_at(i);
                        let f = raw[i].clamp(-25.0, 25.0);
                        loss += wi * ((a * f).exp() * inv_a + y[i] * (b * f).exp() * inv_c);
                        w_sum += wi;
                    }
                }
                (Loss::BinaryLogLoss, PreparedTargets::Scalar(y)) => {
                    for i in start..end {
                        let wi = w_at(i);
                        let z = raw[i].clamp(-30.0, 30.0);
                        let sp = (-z.abs()).exp().ln_1p() + z.max(0.0);
                        loss += wi * (sp - y[i] * z);
                        w_sum += wi;
                    }
                }
                (Loss::Softmax(_), PreparedTargets::BinIndex(bi))
                | (Loss::Multiclass { .. }, PreparedTargets::BinIndex(bi)) => {
                    let b = out_dim;
                    for i in start..end {
                        let wi = w_at(i);
                        let row = &raw[i * b..(i + 1) * b];
                        let mx = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let mut sum_e = 0.0;
                        for &v in row {
                            sum_e += (v - mx).exp();
                        }
                        let p_yi = (row[bi[i]] - mx).exp() / sum_e;
                        loss -= wi * p_yi.max(1e-15).ln();
                        w_sum += wi;
                    }
                }
                (Loss::HlGauss { .. }, PreparedTargets::SoftDist(q, b)) => {
                    let b = *b;
                    for i in start..end {
                        let wi = w_at(i);
                        let row = &raw[i * b..(i + 1) * b];
                        let qrow = &q[i * b..(i + 1) * b];
                        let mx = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let mut sum_e = 0.0;
                        for &v in row {
                            sum_e += (v - mx).exp();
                        }
                        let inv = 1.0 / sum_e;
                        let mut row_l = 0.0;
                        for k in 0..b {
                            if qrow[k] > 1e-12 {
                                let p = (row[k] - mx).exp() * inv;
                                row_l -= qrow[k] * p.max(1e-15).ln();
                            }
                        }
                        loss += wi * row_l;
                        w_sum += wi;
                    }
                }
                (Loss::Ordinal(_), PreparedTargets::BinIndex(bi)) => {
                    let m = out_dim;
                    for i in start..end {
                        let wi = w_at(i);
                        let row = &raw[i * m..(i + 1) * m];
                        let yi = bi[i];
                        let mut row_l = 0.0;
                        for k in 0..m {
                            let z = row[k].clamp(-25.0, 25.0);
                            let p = 1.0 / (1.0 + (-z).exp());
                            row_l -= if yi > k { p.max(1e-15).ln() } else { (1.0 - p).max(1e-15).ln() };
                        }
                        loss += wi * row_l;
                        w_sum += wi * m as f64;
                    }
                }
                (Loss::OrdinalWeighted { cut_weights, .. }, PreparedTargets::BinIndex(bi)) => {
                    let m = out_dim;
                    for i in start..end {
                        let wi = w_at(i);
                        let row = &raw[i * m..(i + 1) * m];
                        let yi = bi[i];
                        let mut row_l = 0.0;
                        for k in 0..m {
                            let z = row[k].clamp(-25.0, 25.0);
                            let p = 1.0 / (1.0 + (-z).exp());
                            let term = if yi > k { p.max(1e-15).ln() } else { (1.0 - p).max(1e-15).ln() };
                            row_l -= cut_weights[k] * term;
                        }
                        loss += wi * row_l;
                        w_sum += wi * m as f64;
                    }
                }
                _ => unreachable!("mismatched loss and targets"),
            }
            (loss, w_sum)
        };

        let (total, total_w): (f64, f64) = if n < CHUNK_ROWS * 2 {
            chunk_sum(0, n)
        } else {
            let n_chunks = n.div_ceil(CHUNK_ROWS);
            let partials: Vec<(f64, f64)> = if let Some(p) = pool {
                p.par_map(n_chunks, |ci| chunk_sum(ci * CHUNK_ROWS, ((ci + 1) * CHUNK_ROWS).min(n)))
            } else {
                (0..n_chunks)
                    .into_par_iter()
                    .map(|ci| chunk_sum(ci * CHUNK_ROWS, ((ci + 1) * CHUNK_ROWS).min(n)))
                    .collect()
            };
            partials.into_iter().fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1))
        };
        if total_w <= 1e-12 { 0.0 } else { total / total_w }
    }

    /// Exact `f64` gradient/Hessian reference used by finite-difference unit tests.
    #[cfg(test)]
    fn grad_hess_f64(&self, raw: &[f64], targets: &PreparedTargets, g: &mut [f64], h: &mut [f64]) -> f64 {
        let out_dim = self.n_outputs();
        let n = raw.len() / out_dim;
        match (self, targets) {
            (Loss::L2, PreparedTargets::Scalar(y)) => {
                let mut loss = 0.0;
                for i in 0..n {
                    let r = raw[i] - y[i];
                    g[i] = r;
                    h[i] = 1.0;
                    loss += 0.5 * r * r;
                }
                loss / n as f64
            }
            (Loss::MultiL2 { .. }, PreparedTargets::Multi(y, m, n_finite)) => {
                let m = *m;
                let mut loss = 0.0;
                for i in 0..n {
                    let base = i * m;
                    for k in 0..m {
                        let yk = y[base + k];
                        if yk.is_finite() {
                            let r = raw[base + k] - yk;
                            g[base + k] = r;
                            h[base + k] = 1.0;
                            loss += 0.5 * r * r;
                        } else {
                            g[base + k] = 0.0;
                            h[base + k] = 0.0;
                        }
                    }
                }
                if *n_finite == 0 { 0.0 } else { loss / *n_finite as f64 }
            }
            (Loss::PseudoHuber { delta }, PreparedTargets::Scalar(y)) => {
                let mut loss = 0.0;
                let d2 = delta * delta;
                for i in 0..n {
                    let r = raw[i] - y[i];
                    let q = 1.0 + (r / delta).powi(2);
                    let sq = q.sqrt();
                    g[i] = r / sq;
                    h[i] = 1.0 / (q * sq);
                    loss += d2 * (sq - 1.0);
                }
                loss / n as f64
            }
            (Loss::BinaryLogLoss, PreparedTargets::Scalar(y)) => {
                let mut loss = 0.0;
                for i in 0..n {
                    let z = raw[i].clamp(-25.0, 25.0);
                    let p = 1.0 / (1.0 + (-z).exp());
                    g[i] = p - y[i];
                    h[i] = (p * (1.0 - p)).max(1e-6);
                    loss += (-z.abs()).exp().ln_1p() + z.max(0.0) - y[i] * z;
                }
                loss / n as f64
            }
            (Loss::Softmax(_), PreparedTargets::BinIndex(bi))
            | (Loss::Multiclass { .. }, PreparedTargets::BinIndex(bi)) => {
                let b = out_dim;
                let mut loss = 0.0;
                for i in 0..n {
                    let base = i * b;
                    let row = &raw[base..base + b];
                    let mx = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let mut sum_e = 0.0;
                    for k in 0..b {
                        let e = (row[k] - mx).exp();
                        g[base + k] = e;
                        sum_e += e;
                    }
                    let inv = 1.0 / sum_e;
                    let yi = bi[i];
                    for k in 0..b {
                        let p = g[base + k] * inv;
                        let target = if k == yi { 1.0 } else { 0.0 };
                        g[base + k] = p - target;
                        h[base + k] = (2.0 * p * (1.0 - p)).max(1e-6);
                        if k == yi {
                            loss -= p.max(1e-15).ln();
                        }
                    }
                }
                loss / n as f64
            }
            (Loss::HlGauss { .. }, PreparedTargets::SoftDist(q, b)) => {
                let b = *b;
                let mut loss = 0.0;
                for i in 0..n {
                    let base = i * b;
                    let row = &raw[base..base + b];
                    let qrow = &q[base..base + b];
                    let mx = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let mut sum_e = 0.0;
                    for k in 0..b {
                        let e = (row[k] - mx).exp();
                        g[base + k] = e;
                        sum_e += e;
                    }
                    let inv = 1.0 / sum_e;
                    for k in 0..b {
                        let p = g[base + k] * inv;
                        g[base + k] = p - qrow[k];
                        h[base + k] = (2.0 * p * (1.0 - p)).max(1e-6);
                        if qrow[k] > 1e-12 {
                            loss -= qrow[k] * p.max(1e-15).ln();
                        }
                    }
                }
                loss / n as f64
            }
            (Loss::GpdScale { xi }, PreparedTargets::Scalar(y)) => {
                let mut loss = 0.0;
                let h_fish = 1.0 / (1.0 + 2.0 * xi);
                for i in 0..n {
                    let f = raw[i].clamp(-20.0, 20.0);
                    let r = y[i].max(1e-12) * (-f).exp();
                    let denom = 1.0 + xi * r;
                    g[i] = (1.0 - r) / denom;
                    h[i] = h_fish;
                    loss += f + (1.0 + 1.0 / xi) * denom.ln();
                }
                loss / n as f64
            }
            (Loss::Tweedie { power }, PreparedTargets::Scalar(y)) => {
                let p = power.clamp(1.01, 1.99);
                let a = 2.0 - p;
                let b = 1.0 - p;
                let c = p - 1.0;
                let inv_a = 1.0 / a;
                let inv_c = 1.0 / c;
                let mut loss = 0.0;
                for i in 0..n {
                    let f = raw[i].clamp(-25.0, 25.0);
                    let e_a = (a * f).exp();
                    let e_b = (b * f).exp();
                    let yi = y[i];
                    g[i] = e_a - yi * e_b;
                    h[i] = (a * e_a + c * yi * e_b).max(1e-12);
                    loss += e_a * inv_a + yi * e_b * inv_c;
                }
                loss / n as f64
            }
            (Loss::Ordinal(_), PreparedTargets::BinIndex(bi)) => {
                let m = out_dim;
                let mut loss = 0.0;
                for i in 0..n {
                    let base = i * m;
                    let yi = bi[i];
                    for k in 0..m {
                        let z = raw[base + k].clamp(-25.0, 25.0);
                        let p = 1.0 / (1.0 + (-z).exp());
                        let t = if yi > k { 1.0 } else { 0.0 };
                        g[base + k] = p - t;
                        h[base + k] = (p * (1.0 - p)).max(1e-6);
                        loss -= if yi > k { p.max(1e-15).ln() } else { (1.0 - p).max(1e-15).ln() };
                    }
                }
                loss / (n * m) as f64
            }
            (Loss::OrdinalWeighted { cut_weights, .. }, PreparedTargets::BinIndex(bi)) => {
                let m = out_dim;
                let mut loss = 0.0;
                for i in 0..n {
                    let base = i * m;
                    let yi = bi[i];
                    for k in 0..m {
                        let z = raw[base + k].clamp(-25.0, 25.0);
                        let p = 1.0 / (1.0 + (-z).exp());
                        let t = if yi > k { 1.0 } else { 0.0 };
                        g[base + k] = p - t;
                        h[base + k] = (p * (1.0 - p)).max(1e-6);
                        let term = if yi > k { p.max(1e-15).ln() } else { (1.0 - p).max(1e-15).ln() };
                        loss -= cut_weights[k] * term;
                    }
                }
                loss / (n * m) as f64
            }
            _ => unreachable!("mismatched loss and targets"),
        }
    }

    /// Evaluate mean validation loss (without allocating g/h buffers).
    pub fn eval_loss(&self, raw: &[f64], y: &[f64]) -> f64 {
        let targets = self.prepare_targets(y);
        self.eval_loss_prepared(raw, &targets, None)
    }

    /// Convert raw margins (`[n * out_dim]`) into per-row bin probabilities (`[n * B]`, row-major)
    /// for distributional heads. Returns `None` for scalar losses.
    pub fn bin_probs(&self, raw: &[f64]) -> Option<(Vec<f64>, usize)> {
        let out_dim = self.n_outputs();
        let n = raw.len() / out_dim;
        match self {
            Loss::BinaryLogLoss => {
                let mut out = vec![0.0; n * 2];
                for i in 0..n {
                    let p = 1.0 / (1.0 + (-raw[i].clamp(-30.0, 30.0)).exp());
                    out[i * 2] = 1.0 - p;
                    out[i * 2 + 1] = p;
                }
                Some((out, 2))
            }
            Loss::Softmax(_) | Loss::HlGauss { .. } | Loss::Multiclass { .. } => {
                let b = out_dim;
                let mut out = vec![0.0; n * b];
                for i in 0..n {
                    let row = &raw[i * b..(i + 1) * b];
                    let dst = &mut out[i * b..(i + 1) * b];
                    let mx = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let mut sum_e = 0.0;
                    for k in 0..b {
                        let e = (row[k] - mx).exp();
                        dst[k] = e;
                        sum_e += e;
                    }
                    let inv = 1.0 / sum_e;
                    for k in 0..b {
                        dst[k] *= inv;
                    }
                }
                Some((out, b))
            }
            Loss::Ordinal(tb) | Loss::OrdinalWeighted { bins: tb, .. } => {
                let m = out_dim;
                let b = tb.n_bins();
                let mut out = vec![0.0; n * b];
                let mut surv = vec![0.0; m];
                for i in 0..n {
                    let row = &raw[i * m..(i + 1) * m];
                    for k in 0..m {
                        surv[k] = 1.0 / (1.0 + (-row[k].clamp(-25.0, 25.0)).exp());
                    }
                    isotonic_decreasing(&mut surv);
                    let dst = &mut out[i * b..(i + 1) * b];
                    dst[0] = (1.0 - surv[0]).max(0.0);
                    for k in 1..m {
                        dst[k] = (surv[k - 1] - surv[k]).max(0.0);
                    }
                    dst[b - 1] = surv[m - 1].max(0.0);
                }
                Some((out, b))
            }
            _ => None,
        }
    }

    /// Convert raw margins (`[n * out_dim]`) into scalar expected-value predictions (`[n]`).
    pub fn expected_values(&self, raw: &[f64]) -> Vec<f64> {
        let out_dim = self.n_outputs();
        let n = raw.len() / out_dim;
        match self {
            Loss::L2 | Loss::PseudoHuber { .. } => raw.to_vec(),
            Loss::MultiL2 { n_outputs } => {
                let m = *n_outputs;
                raw.chunks_exact(m).map(|row| row[0]).collect()
            }
            Loss::GpdScale { .. } => {
                if n >= 4096 {
                    raw.par_iter().map(|&f| f.clamp(-20.0, 20.0).exp()).collect()
                } else {
                    raw.iter().map(|&f| f.clamp(-20.0, 20.0).exp()).collect()
                }
            }
            Loss::Tweedie { .. } => {
                if n >= 4096 {
                    raw.par_iter().map(|&f| f.clamp(-25.0, 25.0).exp()).collect()
                } else {
                    raw.iter().map(|&f| f.clamp(-25.0, 25.0).exp()).collect()
                }
            }
            Loss::BinaryLogLoss => {
                if n >= 4096 {
                    raw.par_iter().map(|&z| 1.0 / (1.0 + (-z.clamp(-30.0, 30.0)).exp())).collect()
                } else {
                    raw.iter().map(|&z| 1.0 / (1.0 + (-z.clamp(-30.0, 30.0)).exp())).collect()
                }
            }
            Loss::Multiclass { n_classes } => {
                let b = *n_classes;
                raw.chunks_exact(b)
                    .map(|row| {
                        let mut best_k = 0usize;
                        let mut best_v = f64::NEG_INFINITY;
                        for (k, &v) in row.iter().enumerate() {
                            if v > best_v {
                                best_v = v;
                                best_k = k;
                            }
                        }
                        best_k as f64
                    })
                    .collect()
            }
            Loss::Softmax(tb) | Loss::HlGauss { bins: tb, .. } => {
                let b = tb.n_bins();
                let means = &tb.bin_means;
                let eval_row = |row: &[f64]| -> f64 {
                    let mut mx = f64::NEG_INFINITY;
                    for &v in row {
                        if v > mx {
                            mx = v;
                        }
                    }
                    let mut sum_e = 0.0;
                    let mut num = 0.0;
                    for k in 0..b {
                        let e = (row[k] - mx).exp();
                        sum_e += e;
                        num += e * means[k];
                    }
                    num / sum_e
                };
                if n >= 2048 {
                    raw.par_chunks_exact(b).map(eval_row).collect()
                } else {
                    raw.chunks_exact(b).map(eval_row).collect()
                }
            }
            Loss::Ordinal(tb) | Loss::OrdinalWeighted { bins: tb, .. } => {
                let m = out_dim;
                let means = &tb.bin_means;
                let eval_row = |row: &[f64]| -> f64 {
                    if m <= 64 {
                        let mut surv = [0.0f64; 64];
                        let s = &mut surv[..m];
                        for k in 0..m {
                            s[k] = 1.0 / (1.0 + (-row[k].clamp(-25.0, 25.0)).exp());
                        }
                        isotonic_decreasing(s);
                        let mut acc = (1.0 - s[0]).max(0.0) * means[0];
                        for k in 1..m {
                            acc += (s[k - 1] - s[k]).max(0.0) * means[k];
                        }
                        acc + s[m - 1].max(0.0) * means[m]
                    } else {
                        let mut surv = vec![0.0f64; m];
                        for k in 0..m {
                            surv[k] = 1.0 / (1.0 + (-row[k].clamp(-25.0, 25.0)).exp());
                        }
                        isotonic_decreasing(&mut surv);
                        let mut acc = (1.0 - surv[0]).max(0.0) * means[0];
                        for k in 1..m {
                            acc += (surv[k - 1] - surv[k]).max(0.0) * means[k];
                        }
                        acc + surv[m - 1].max(0.0) * means[m]
                    }
                };
                if n >= 2048 {
                    raw.par_chunks_exact(m).map(eval_row).collect()
                } else {
                    raw.chunks_exact(m).map(eval_row).collect()
                }
            }
        }
    }

    /// Sequential expected-value conversion for a tile (`out.len() == raw.len() / out_dim`), never spawning Rayon.
    pub fn expected_values_seq(&self, raw: &[f64], out: &mut [f64]) {
        let out_dim = self.n_outputs();
        debug_assert_eq!(out.len() * out_dim, raw.len());
        match self {
            Loss::L2 | Loss::PseudoHuber { .. } => out.copy_from_slice(raw),
            Loss::MultiL2 { n_outputs } => {
                let m = *n_outputs;
                for (dst, row) in out.iter_mut().zip(raw.chunks_exact(m)) {
                    *dst = row[0];
                }
            }
            Loss::GpdScale { .. } => {
                for (dst, &f) in out.iter_mut().zip(raw) {
                    *dst = f.clamp(-20.0, 20.0).exp();
                }
            }
            Loss::Tweedie { .. } => {
                for (dst, &f) in out.iter_mut().zip(raw) {
                    *dst = f.clamp(-25.0, 25.0).exp();
                }
            }
            Loss::BinaryLogLoss => {
                for (dst, &z) in out.iter_mut().zip(raw) {
                    *dst = 1.0 / (1.0 + (-z.clamp(-30.0, 30.0)).exp());
                }
            }
            Loss::Multiclass { n_classes } => {
                let b = *n_classes;
                for (dst, row) in out.iter_mut().zip(raw.chunks_exact(b)) {
                    let mut best_k = 0usize;
                    let mut best_v = f64::NEG_INFINITY;
                    for (k, &v) in row.iter().enumerate() {
                        if v > best_v {
                            best_v = v;
                            best_k = k;
                        }
                    }
                    *dst = best_k as f64;
                }
            }
            Loss::Softmax(tb) | Loss::HlGauss { bins: tb, .. } => {
                let b = tb.n_bins();
                let means = &tb.bin_means;
                for (dst, row) in out.iter_mut().zip(raw.chunks_exact(b)) {
                    let mut mx = f64::NEG_INFINITY;
                    for &v in row {
                        if v > mx {
                            mx = v;
                        }
                    }
                    let mut sum_e = 0.0;
                    let mut num = 0.0;
                    for k in 0..b {
                        let e = (row[k] - mx).exp();
                        sum_e += e;
                        num += e * means[k];
                    }
                    *dst = num / sum_e;
                }
            }
            Loss::Ordinal(tb) | Loss::OrdinalWeighted { bins: tb, .. } => {
                let m = out_dim;
                let means = &tb.bin_means;
                for (dst, row) in out.iter_mut().zip(raw.chunks_exact(m)) {
                    if m <= 64 {
                        let mut surv = [0.0f64; 64];
                        let s = &mut surv[..m];
                        for k in 0..m {
                            s[k] = 1.0 / (1.0 + (-row[k].clamp(-25.0, 25.0)).exp());
                        }
                        isotonic_decreasing(s);
                        let mut acc = (1.0 - s[0]).max(0.0) * means[0];
                        for k in 1..m {
                            acc += (s[k - 1] - s[k]).max(0.0) * means[k];
                        }
                        *dst = acc + s[m - 1].max(0.0) * means[m];
                    } else {
                        let mut surv = vec![0.0f64; m];
                        for k in 0..m {
                            surv[k] = 1.0 / (1.0 + (-row[k].clamp(-25.0, 25.0)).exp());
                        }
                        isotonic_decreasing(&mut surv);
                        let mut acc = (1.0 - surv[0]).max(0.0) * means[0];
                        for k in 1..m {
                            acc += (surv[k - 1] - surv[k]).max(0.0) * means[k];
                        }
                        *dst = acc + surv[m - 1].max(0.0) * means[m];
                    }
                }
            }
        }
    }
}

enum PreparedTargets {
    Scalar(Vec<f64>),
    #[allow(dead_code)]
    Multi(Vec<f64>, usize, usize),
    BinIndex(Vec<usize>),
    SoftDist(Vec<f64>, usize),
}

#[derive(Clone, Copy, Debug)]
pub enum TreeType {
    LeafWise { max_leaves: usize, max_depth: usize },
    Oblivious { depth: usize },
}

/// Split gain criterion for numeric histogram scans.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SplitGainMode {
    /// Standard constant-leaf variance reduction (default).
    Constant,
    /// Histogram-native 1D piecewise-linear split gain (PILOT / GBDT-PL style) using 5 bin moments.
    PiecewiseLinear { lin_lambda: f64, pen: f64 },
    /// Histogram-native 1D continuous hinge split gain w0 + wL*(x-c)_- + wR*(x-c)_+ solved in closed form.
    ContinuousHinge { lin_lambda: f64, pen: f64 },
}

/// Optional per-leaf linear-vs-constant gating mode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LinearGateMode {
    /// Keep every eligible linear leaf (default).
    Off,
    /// Rank leaves by in-sample Q_j/df_j and pick one round threshold c_t minimizing pooled OOB loss (EMA smoothed).
    PooledOob { ema_alpha: f64 },
    /// Cheating per-leaf validation oracle (`tau_j = 1[D_val > 0]`): internal benchmark ceiling only.
    #[doc(hidden)]
    OracleValid,
}

/// Per-leaf gating diagnostics collected during training.
#[derive(Clone, Debug, Default)]
pub struct GateDiagnostics {
    /// `(round, max_rounds, t_score = Q_j/df_j, d_oob = L_const - L_lin, d_val = L_const - L_lin)`
    pub leaf_records: Vec<(usize, usize, f64, f64, f64)>,
    pub n_leaves_eligible: usize,
    pub n_leaves_kept_linear: usize,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub tree_type: TreeType,
    pub lr: f64,
    pub max_rounds: usize,
    pub patience: usize,
    pub lambda_l2: f64,
    pub min_child_weight: f64,
    pub min_data_in_leaf: usize,
    pub subsample: f64,
    pub colsample: f64,
    /// Optional branch-feature linear leaves: `Some(linear_lambda)` enables per-(leaf, bin)
    /// regularized slopes on the leaf's root-to-leaf split features (for rounds > 0).
    pub linear_lambda: Option<f64>,
    /// When `true`, matches LightGBM `linear_tree` convention: penalizes slopes on raw
    /// unstandardized feature scale (`linear_lambda / sd_f^2` on `x_norm`) with unpenalized
    /// leaf intercept. When `false` (default), uses scale-invariant ridge on standardized `x_norm`.
    pub linear_raw_scale: bool,
    /// Minimum effective Hessian for bin `b` inside a leaf to fit linear slopes (otherwise constant).
    pub min_linear_hessian: f64,
    /// When `true`, enables hardened linear leaves: non-missing leaf centering (missing -> 0),
    /// degenerate branch feature drop, Mallows leverage damping (max l_i > 0.5), predict-time
    /// leaf support clamping [lo_j, hi_j], and non-L2 logit/Hessian/zero-sum/proportional-odds guards.
    pub linear_safe: bool,
    /// When `true`, evaluates linear leaf slopes on dequantized u8 bin midpoints instead of f32 x_norm.
    pub linear_bin_midpoints: bool,
    /// Split gain criterion for numeric features (default: Constant).
    pub split_gain: SplitGainMode,
    /// Optional per-leaf linear-vs-constant gate (default: Off).
    pub linear_gate: LinearGateMode,
    /// Hierarchical parent shrinkage strength (LightGBM `path_smooth` / Agarwal et al. 2022).
    /// When > 0, shrinks each child leaf's intercept toward its parent node value instead of 0.
    pub path_smooth: f64,
    /// Extra L2 regularization added to multi-level categorical splits (`nb > 2`; default `10.0`).
    pub cat_l2: f64,
    /// Per-active-level extra L2 regularization on categorical splits (`nb > 2`; default `1.5`).
    pub cat_l2_per_level: f64,
    /// Denominator smoothing for Fisher gradient-sorted categorical ordering (default `20.0`).
    pub cat_smooth: f64,
    /// When `true` and `out_dim > 1` (e.g., `Loss::Multiclass`), grow `out_dim` independent scalar
    /// trees per round (one per output/class, LightGBM/XGBoost style) instead of one shared vector
    /// tree. Enables class-specific splits, exact 1D Fisher categorical sorting per class, and
    /// `PiecewiseLinear`/`ContinuousHinge` split gains on multiclass.
    pub per_class_trees: bool,
    /// When `true`, uses a per-fit userspace spin-then-park worker pool (matching OpenMP/LightGBM
    /// `GOMP_SPINCOUNT`) for minimum single-seed wall time at high thread counts. When `false`
    /// (default), uses Rayon's kernel-parking pool so idle threads yield cores to background load.
    /// When `true`, use the persistent busy-wait spin thread pool instead of Rayon work-stealing.
    pub use_spin_pool: bool,
    pub seed: u64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            tree_type: TreeType::LeafWise { max_leaves: 15, max_depth: 6 },
            lr: 0.05,
            max_rounds: 500,
            patience: 50,
            lambda_l2: 5.0,
            min_child_weight: 5.0,
            min_data_in_leaf: 20,
            subsample: 0.8,
            colsample: 0.8,
            linear_lambda: None,
            linear_raw_scale: false,
            min_linear_hessian: 10.0,
            linear_safe: true,
            linear_bin_midpoints: false,
            split_gain: SplitGainMode::Constant,
            linear_gate: LinearGateMode::Off,
            path_smooth: 0.0,
            cat_l2: CAT_L2_EXTRA,
            cat_l2_per_level: CAT_L2_PER_LEVEL,
            cat_smooth: CAT_SMOOTH,
            per_class_trees: false,
            use_spin_pool: false,
            seed: 42,
        }
    }
}

/// Optional per-leaf linear model over `features`, one slope vector per output.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LeafModel {
    /// Intercepts (length `out_dim`).
    intercept: Vec<f64>,
    /// Constant leaf fallback values (used when `raw_scale` encounters a NaN feature at predict time).
    const_fallback: Vec<f64>,
    /// Unique branch features (empty if constant leaf).
    features: Vec<usize>,
    /// Slopes flat `[features.len() * out_dim]` in feature-outer order (empty if constant leaf).
    slopes: Vec<f64>,
    /// Whether `slopes` operate on unclamped centered `d.x_raw` (LightGBM mode) or clamped `d.x_norm`.
    raw_scale: bool,
    /// Non-missing h-weighted leaf feature means `[features.len()]` when `linear_safe` is enabled.
    x_bar: Vec<f64>,
    /// Per-output lower clamp on centered linear contribution `[out_dim]` when `linear_safe` is enabled.
    s_lo: Vec<f64>,
    /// Per-output upper clamp on centered linear contribution `[out_dim]` when `linear_safe` is enabled.
    s_hi: Vec<f64>,
    /// When true, evaluate linear features via `d.bin_mid_norm[f][bin]` instead of `d.x_norm`.
    use_bin_mid: bool,
    /// In-sample ridge score Q_j / df_j (0.0 for constant leaves; training-only diagnostic).
    #[cfg_attr(feature = "serde", serde(skip, default))]
    in_sample_score: f64,
}

impl LeafModel {
    fn constant(intercept: Vec<f64>) -> Self {
        let const_fallback = intercept.clone();
        Self {
            intercept,
            const_fallback,
            features: Vec::new(),
            slopes: Vec::new(),
            raw_scale: false,
            x_bar: Vec::new(),
            s_lo: Vec::new(),
            s_hi: Vec::new(),
            use_bin_mid: false,
            in_sample_score: 0.0,
        }
    }

    fn make_constant(&mut self) {
        self.intercept.copy_from_slice(&self.const_fallback);
        self.features.clear();
        self.slopes.clear();
        self.x_bar.clear();
        self.s_lo.clear();
        self.s_hi.clear();
    }

    #[inline]
    fn eval_scalar(&self, d: &BinnedData, i: usize) -> f64 {
        let mut out = [0.0f64; 1];
        self.add_to(d, i, &mut out);
        out[0]
    }

    #[inline]
    fn add_to(&self, d: &BinnedData, i: usize, out: &mut [f64]) {
        let out_dim = self.intercept.len();
        if self.features.is_empty() {
            for b in 0..out_dim {
                out[b] += self.intercept[b];
            }
        } else if !self.s_lo.is_empty() {
            let nf = self.features.len();
            let mut xv = [0.0f64; 16];
            for (t, &f) in self.features.iter().enumerate() {
                let bin = d.bins[f * d.n + i];
                xv[t] = if bin == MISSING_BIN {
                    0.0
                } else {
                    let raw_x = if self.use_bin_mid {
                        f64::from(d.bin_mid_norm[f][bin as usize])
                    } else {
                        f64::from(d.x_norm[f * d.n + i])
                    };
                    raw_x - self.x_bar[t]
                };
            }
            if out_dim == 1 {
                let mut s = 0.0;
                for t in 0..nf {
                    s += xv[t] * self.slopes[t];
                }
                out[0] += self.intercept[0] + s.clamp(self.s_lo[0], self.s_hi[0]);
            } else {
                for b in 0..out_dim {
                    let mut s = 0.0;
                    for t in 0..nf {
                        s += xv[t] * self.slopes[t * out_dim + b];
                    }
                    out[b] += self.intercept[b] + s.clamp(self.s_lo[b], self.s_hi[b]);
                }
            }
        } else {
            let nf = self.features.len();
            let mut xv = [0.0f64; 16];
            if self.raw_scale {
                let mut nan_found = false;
                for (t, &f) in self.features.iter().enumerate() {
                    let v = d.x_raw[f * d.n + i];
                    if !v.is_finite() {
                        nan_found = true;
                        break;
                    }
                    xv[t] = f64::from(v);
                }
                if nan_found {
                    for b in 0..out_dim {
                        out[b] += self.const_fallback[b];
                    }
                    return;
                }
            } else if self.use_bin_mid {
                for (t, &f) in self.features.iter().enumerate() {
                    let bin = d.bins[f * d.n + i];
                    xv[t] = f64::from(d.bin_mid_norm[f][bin as usize]);
                }
            } else {
                for (t, &f) in self.features.iter().enumerate() {
                    xv[t] = f64::from(d.x_norm[f * d.n + i]);
                }
            }
            for b in 0..out_dim {
                out[b] += self.intercept[b];
            }
            for t in 0..nf {
                let x = xv[t];
                let s = &self.slopes[t * out_dim..(t + 1) * out_dim];
                for b in 0..out_dim {
                    out[b] += x * s[b];
                }
            }
        }
    }
}

const LEAF_SENTINEL: u16 = u16::MAX;
const PRED_TILE: usize = 512;

#[inline(always)]
fn cat_mask_bit(mask: &[u64; 4], b: u8) -> bool {
    ((mask[(b >> 6) as usize] >> (b & 63)) & 1) != 0
}

#[inline(always)]
fn cat_mask_set(mask: &mut [u64; 4], b: u8) {
    mask[(b >> 6) as usize] |= 1u64 << (b & 63);
}

#[derive(Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SplitNode {
    feature: u16,
    left: u16,
    right: u16,
    /// Numeric split: `bin.wrapping_add(missing_shift)` (`missing_shift` in `{0, 1}`).
    /// Categorical split (`missing_shift >= 2`): low 8 bits of index into `cat_masks`.
    bin_shifted: u8,
    /// `0` or `1` for numeric splits; `2 + (mask_idx >> 8)` for categorical splits.
    missing_shift: u8,
}

impl SplitNode {
    #[inline]
    fn placeholder() -> Self {
        Self { feature: 0, left: LEAF_SENTINEL, right: 0, bin_shifted: 0, missing_shift: 1 }
    }
    #[inline]
    fn split(feature: u16, left: u16, right: u16, bin: u8, missing_left: bool) -> Self {
        debug_assert!(bin < MISSING_BIN);
        let missing_shift = u8::from(missing_left);
        Self {
            feature,
            left,
            right,
            bin_shifted: bin.wrapping_add(missing_shift),
            missing_shift,
        }
    }
    #[inline]
    fn cat_split(feature: u16, left: u16, right: u16, mask_idx: usize) -> Self {
        debug_assert!(mask_idx < 254 * 256);
        Self {
            feature,
            left,
            right,
            bin_shifted: (mask_idx & 0xFF) as u8,
            missing_shift: 2u8 + (mask_idx >> 8) as u8,
        }
    }
    #[inline]
    fn is_leaf(self) -> bool {
        self.left == LEAF_SENTINEL
    }
    #[inline(always)]
    fn next_idx(self, b: u8) -> usize {
        let go_left = b.wrapping_add(self.missing_shift) <= self.bin_shifted;
        if go_left { self.left as usize } else { self.right as usize }
    }
    #[inline(always)]
    fn next_idx_cat(self, b: u8, cat_masks: &[[u64; 4]]) -> usize {
        let go_left = if self.missing_shift >= 2 {
            let mi = ((self.missing_shift - 2) as usize) * 256 + self.bin_shifted as usize;
            cat_mask_bit(&cat_masks[mi], b)
        } else {
            b.wrapping_add(self.missing_shift) <= self.bin_shifted
        };
        if go_left { self.left as usize } else { self.right as usize }
    }
}

#[inline]
fn min_leaf_depth(nodes: &[SplitNode]) -> usize {
    let mut stack = [(0usize, 0usize); 64];
    let mut sp = 1usize;
    let mut md = usize::MAX;
    while sp > 0 {
        sp -= 1;
        let (idx, dep) = stack[sp];
        let nd = nodes[idx];
        if nd.left == LEAF_SENTINEL {
            if dep < md {
                md = dep;
            }
        } else if sp + 2 <= stack.len() {
            stack[sp] = (nd.left as usize, dep + 1);
            stack[sp + 1] = (nd.right as usize, dep + 1);
            sp += 2;
        } else {
            return 0;
        }
    }
    if md == usize::MAX { 0 } else { md }
}

#[inline(always)]
fn walk_leafwise(nodes: &[SplitNode], bins: &[u8], n: usize, i: usize) -> usize {
    let mut idx = 0usize;
    loop {
        let nd = nodes[idx];
        if nd.left == LEAF_SENTINEL {
            return nd.right as usize;
        }
        idx = nd.next_idx(bins[nd.feature as usize * n + i]);
    }
}

#[inline(always)]
fn walk_leafwise_cat(
    nodes: &[SplitNode],
    cat_masks: &[[u64; 4]],
    bins: &[u8],
    n: usize,
    i: usize,
) -> usize {
    let mut idx = 0usize;
    loop {
        let nd = nodes[idx];
        if nd.left == LEAF_SENTINEL {
            return nd.right as usize;
        }
        idx = nd.next_idx_cat(bins[nd.feature as usize * n + i], cat_masks);
    }
}

/// Evaluate grouped leaf buckets (`order[offsets[li]..offsets[li+1]]`) into `chunk`.
fn apply_leaf_buckets(
    leaves: &[LeafModel],
    d: &BinnedData,
    base_row: usize,
    tile_len: usize,
    out_dim: usize,
    counts: &[u16; 64],
    leaf_ids: &[u8],
    chunk: &mut [f64],
) {
    let n_leaves = leaves.len();
    let mut offsets = [0u16; 65];
    let mut acc = 0u16;
    for li in 0..n_leaves {
        offsets[li] = acc;
        acc += counts[li];
    }
    offsets[n_leaves] = acc;

    let mut cursor = [0u16; 64];
    cursor[..n_leaves].copy_from_slice(&offsets[..n_leaves]);
    let mut order = [0u16; PRED_TILE];
    for r in 0..tile_len {
        let li = leaf_ids[r] as usize;
        let pos = cursor[li] as usize;
        order[pos] = r as u16;
        cursor[li] = (pos + 1) as u16;
    }

    let n = d.n;
    for li in 0..n_leaves {
        let start = offsets[li] as usize;
        let end = offsets[li + 1] as usize;
        if start == end {
            continue;
        }
        let bucket = &order[start..end];
        let lf = &leaves[li];
        if lf.features.is_empty() {
            if out_dim == 1 {
                let v = lf.intercept[0];
                for &r in bucket {
                    chunk[r as usize] += v;
                }
            } else {
                let iv = &lf.intercept;
                for &r in bucket {
                    let dst = &mut chunk[r as usize * out_dim..(r as usize + 1) * out_dim];
                    for b in 0..out_dim {
                        dst[b] += iv[b];
                    }
                }
            }
            continue;
        }

        let nf = lf.features.len();
        if !lf.s_lo.is_empty() || lf.use_bin_mid {
            if !lf.s_lo.is_empty() {
                let mut bcols: [&[u8]; 16] = [&[]; 16];
                let mut xcols: [&[f32]; 16] = [&[]; 16];
                for t in 0..nf {
                    let f = lf.features[t];
                    bcols[t] = &d.bins[f * n + base_row..f * n + base_row + tile_len];
                    if !lf.use_bin_mid {
                        xcols[t] = &d.x_norm[f * n + base_row..f * n + base_row + tile_len];
                    }
                }
                if out_dim == 1 {
                    let b0 = lf.intercept[0];
                    let lo = lf.s_lo[0];
                    let hi = lf.s_hi[0];
                    let sl = &lf.slopes;
                    let xb = &lf.x_bar;
                    if lf.use_bin_mid {
                        for &r in bucket {
                            let ri = r as usize;
                            let mut s = 0.0;
                            for t in 0..nf {
                                let bin = bcols[t][ri];
                                if bin != MISSING_BIN {
                                    let f = lf.features[t];
                                    s += sl[t] * (f64::from(d.bin_mid_norm[f][bin as usize]) - xb[t]);
                                }
                            }
                            chunk[ri] += b0 + s.clamp(lo, hi);
                        }
                    } else {
                        for &r in bucket {
                            let ri = r as usize;
                            let mut s = 0.0;
                            for t in 0..nf {
                                if bcols[t][ri] != MISSING_BIN {
                                    s += sl[t] * (f64::from(xcols[t][ri]) - xb[t]);
                                }
                            }
                            chunk[ri] += b0 + s.clamp(lo, hi);
                        }
                    }
                } else {
                    let iv = &lf.intercept;
                    let sl = &lf.slopes;
                    let xb = &lf.x_bar;
                    let mut xv = [0.0f64; 16];
                    for &r in bucket {
                        let ri = r as usize;
                        for t in 0..nf {
                            let bin = bcols[t][ri];
                            xv[t] = if bin == MISSING_BIN {
                                0.0
                            } else if lf.use_bin_mid {
                                let f = lf.features[t];
                                f64::from(d.bin_mid_norm[f][bin as usize]) - xb[t]
                            } else {
                                f64::from(xcols[t][ri]) - xb[t]
                            };
                        }
                        let dst = &mut chunk[ri * out_dim..(ri + 1) * out_dim];
                        for b in 0..out_dim {
                            let mut s = 0.0;
                            for t in 0..nf {
                                s += xv[t] * sl[t * out_dim + b];
                            }
                            dst[b] += iv[b] + s.clamp(lf.s_lo[b], lf.s_hi[b]);
                        }
                    }
                }
            } else {
                // use_bin_mid without linear_safe: direct u8 lookup into L1-resident bin_mid_norm
                let mut bcols: [&[u8]; 16] = [&[]; 16];
                for t in 0..nf {
                    let f = lf.features[t];
                    bcols[t] = &d.bins[f * n + base_row..f * n + base_row + tile_len];
                }
                if out_dim == 1 {
                    let b0 = lf.intercept[0];
                    let sl = &lf.slopes;
                    for &r in bucket {
                        let ri = r as usize;
                        let mut v = b0;
                        for t in 0..nf {
                            let f = lf.features[t];
                            v += sl[t] * f64::from(d.bin_mid_norm[f][bcols[t][ri] as usize]);
                        }
                        chunk[ri] += v;
                    }
                } else {
                    let iv = &lf.intercept;
                    let sl = &lf.slopes;
                    for &r in bucket {
                        let ri = r as usize;
                        let dst = &mut chunk[ri * out_dim..(ri + 1) * out_dim];
                        for b in 0..out_dim {
                            dst[b] += iv[b];
                        }
                        for t in 0..nf {
                            let f = lf.features[t];
                            let x = f64::from(d.bin_mid_norm[f][bcols[t][ri] as usize]);
                            let s = &sl[t * out_dim..(t + 1) * out_dim];
                            for b in 0..out_dim {
                                dst[b] += x * s[b];
                            }
                        }
                    }
                }
            }
            continue;
        }
        let x_src: &[f32] = if lf.raw_scale { &d.x_raw } else { &d.x_norm };
        let mut cols: [&[f32]; 16] = [&[]; 16];
        for t in 0..nf {
            let f = lf.features[t];
            cols[t] = &x_src[f * n + base_row..f * n + base_row + tile_len];
        }

        if out_dim == 1 {
            let b0 = lf.intercept[0];
            let sl = &lf.slopes;
            if !lf.raw_scale {
                match nf {
                    1 => {
                        let (c0, s0) = (cols[0], sl[0]);
                        for &r in bucket {
                            let ri = r as usize;
                            chunk[ri] += b0 + s0 * f64::from(c0[ri]);
                        }
                    }
                    2 => {
                        let (c0, c1) = (cols[0], cols[1]);
                        let (s0, s1) = (sl[0], sl[1]);
                        for &r in bucket {
                            let ri = r as usize;
                            chunk[ri] += b0 + s0 * f64::from(c0[ri]) + s1 * f64::from(c1[ri]);
                        }
                    }
                    3 => {
                        let (c0, c1, c2) = (cols[0], cols[1], cols[2]);
                        let (s0, s1, s2) = (sl[0], sl[1], sl[2]);
                        for &r in bucket {
                            let ri = r as usize;
                            chunk[ri] += b0
                                + s0 * f64::from(c0[ri])
                                + s1 * f64::from(c1[ri])
                                + s2 * f64::from(c2[ri]);
                        }
                    }
                    4 => {
                        let (c0, c1, c2, c3) = (cols[0], cols[1], cols[2], cols[3]);
                        let (s0, s1, s2, s3) = (sl[0], sl[1], sl[2], sl[3]);
                        for &r in bucket {
                            let ri = r as usize;
                            chunk[ri] += b0
                                + s0 * f64::from(c0[ri])
                                + s1 * f64::from(c1[ri])
                                + s2 * f64::from(c2[ri])
                                + s3 * f64::from(c3[ri]);
                        }
                    }
                    _ => {
                        for &r in bucket {
                            let ri = r as usize;
                            let mut v = b0;
                            for t in 0..nf {
                                v += sl[t] * f64::from(cols[t][ri]);
                            }
                            chunk[ri] += v;
                        }
                    }
                }
            } else {
                let fb = lf.const_fallback[0];
                for &r in bucket {
                    let ri = r as usize;
                    let mut v = b0;
                    let mut ok = true;
                    for t in 0..nf {
                        let x = cols[t][ri];
                        if !x.is_finite() {
                            ok = false;
                            break;
                        }
                        v += sl[t] * f64::from(x);
                    }
                    chunk[ri] += if ok { v } else { fb };
                }
            }
        } else {
            let iv = &lf.intercept;
            let sl = &lf.slopes;
            if !lf.raw_scale {
                for &r in bucket {
                    let ri = r as usize;
                    let dst = &mut chunk[ri * out_dim..(ri + 1) * out_dim];
                    for b in 0..out_dim {
                        dst[b] += iv[b];
                    }
                    for t in 0..nf {
                        let x = f64::from(cols[t][ri]);
                        let s = &sl[t * out_dim..(t + 1) * out_dim];
                        for b in 0..out_dim {
                            dst[b] += x * s[b];
                        }
                    }
                }
            } else {
                let fb = &lf.const_fallback;
                let mut xv = [0.0f64; 16];
                for &r in bucket {
                    let ri = r as usize;
                    let dst = &mut chunk[ri * out_dim..(ri + 1) * out_dim];
                    let mut ok = true;
                    for t in 0..nf {
                        let x = cols[t][ri];
                        if !x.is_finite() {
                            ok = false;
                            break;
                        }
                        xv[t] = f64::from(x);
                    }
                    if !ok {
                        for b in 0..out_dim {
                            dst[b] += fb[b];
                        }
                    } else {
                        for b in 0..out_dim {
                            dst[b] += iv[b];
                        }
                        for t in 0..nf {
                            let x = xv[t];
                            let s = &sl[t * out_dim..(t + 1) * out_dim];
                            for b in 0..out_dim {
                                dst[b] += x * s[b];
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Flat Structure-of-Arrays storage for a scalar (`out_dim == 1`) tree with at least one linear leaf.
/// Eliminates per-leaf `Vec` heap allocations while preserving exact `f64` weights and clamp bounds.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ScalarLinearStore {
    intercept: Vec<f64>,
    /// Empty unless `raw_scale == true`.
    const_fallback: Vec<f64>,
    /// Empty unless `has_safe_clamp == true`.
    s_lo: Vec<f64>,
    /// Empty unless `has_safe_clamp == true`.
    s_hi: Vec<f64>,
    /// CSR offsets into `feats`/`slopes`/`x_bar` (length = `intercept.len() + 1`).
    /// Constant leaves within a linear tree have `offsets[li] == offsets[li + 1]`.
    offsets: Vec<u16>,
    feats: Vec<u16>,
    slopes: Vec<f64>,
    /// Centered leaf feature means (empty unless `has_safe_clamp == true`).
    x_bar: Vec<f64>,
    raw_scale: bool,
    use_bin_mid: bool,
    has_safe_clamp: bool,
}

impl ScalarLinearStore {
    #[inline]
    fn len(&self) -> usize {
        self.intercept.len()
    }

    #[inline]
    fn add_row(&self, li: usize, d: &BinnedData, i: usize, out: &mut [f64]) {
        let start = self.offsets[li] as usize;
        let end = self.offsets[li + 1] as usize;
        if start == end {
            out[0] += self.intercept[li];
            return;
        }
        let feats = &self.feats[start..end];
        let slopes = &self.slopes[start..end];
        if self.has_safe_clamp {
            let xb = &self.x_bar[start..end];
            let mut s = 0.0;
            for t in 0..feats.len() {
                let f = feats[t] as usize;
                let bin = d.bins[f * d.n + i];
                if bin != MISSING_BIN {
                    let raw_x = if self.use_bin_mid {
                        f64::from(d.bin_mid_norm[f][bin as usize])
                    } else {
                        f64::from(d.x_norm[f * d.n + i])
                    };
                    s += (raw_x - xb[t]) * slopes[t];
                }
            }
            out[0] += self.intercept[li] + s.clamp(self.s_lo[li], self.s_hi[li]);
        } else if self.raw_scale {
            let mut v = self.intercept[li];
            for t in 0..feats.len() {
                let f = feats[t] as usize;
                let x = d.x_raw[f * d.n + i];
                if !x.is_finite() {
                    out[0] += self.const_fallback[li];
                    return;
                }
                v += f64::from(x) * slopes[t];
            }
            out[0] += v;
        } else if self.use_bin_mid {
            let mut v = self.intercept[li];
            for t in 0..feats.len() {
                let f = feats[t] as usize;
                let bin = d.bins[f * d.n + i];
                v += f64::from(d.bin_mid_norm[f][bin as usize]) * slopes[t];
            }
            out[0] += v;
        } else {
            let mut v = self.intercept[li];
            for t in 0..feats.len() {
                let f = feats[t] as usize;
                v += f64::from(d.x_norm[f * d.n + i]) * slopes[t];
            }
            out[0] += v;
        }
    }
}

/// Compact per-tree leaf storage replacing `Vec<LeafModel>`.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub enum LeafStore {
    /// All leaves are scalar constants (`out_dim == 1`): 8 bytes/leaf, 1 allocation per tree.
    ScalarConst(Vec<f64>),
    /// All leaves are multi-output constants (`out_dim > 1`): `8 * out_dim` bytes/leaf, 1 allocation per tree.
    VecConst { out_dim: usize, vals: Vec<f64> },
    /// Scalar tree (`out_dim == 1`) with at least one linear leaf in flat SoA form.
    ScalarLinear(ScalarLinearStore),
    /// General fallback (multi-output linear leaves, >65,535 features/terms, or pre-gate training).
    General(Vec<LeafModel>),
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for LeafStore {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        enum LeafStoreV2 {
            ScalarConst(Vec<f64>),
            VecConst { out_dim: usize, vals: Vec<f64> },
            ScalarLinear(ScalarLinearStore),
            General(Vec<LeafModel>),
        }

        impl From<LeafStoreV2> for LeafStore {
            fn from(v: LeafStoreV2) -> Self {
                match v {
                    LeafStoreV2::ScalarConst(x) => LeafStore::ScalarConst(x),
                    LeafStoreV2::VecConst { out_dim, vals } => LeafStore::VecConst { out_dim, vals },
                    LeafStoreV2::ScalarLinear(s) => LeafStore::ScalarLinear(s),
                    LeafStoreV2::General(g) => LeafStore::General(g),
                }
            }
        }

        if !deserializer.is_human_readable() {
            return LeafStoreV2::deserialize(deserializer).map(Into::into);
        }

        #[derive(serde::Deserialize)]
        struct VecConstBody {
            out_dim: usize,
            vals: Vec<f64>,
        }

        struct LeafStoreVisitor;

        impl<'de> serde::de::Visitor<'de> for LeafStoreVisitor {
            type Value = LeafStore;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a format-2 LeafStore map or a format-1 array of LeafModel objects")
            }

            // Format 1: `"leaves": [{"intercept": [...], ...}, ...]`
            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut leaves = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(leaf) = seq.next_element::<LeafModel>()? {
                    leaves.push(leaf);
                }
                let out_dim = leaves.first().map_or(1, |l| l.intercept.len().max(1));
                Ok(LeafStore::from_leaves(leaves, out_dim))
            }

            // Format 2: externally-tagged enum map `{"ScalarConst": ...}`, etc.
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let Some(key) = map.next_key::<String>()? else {
                    return Err(serde::de::Error::custom("empty LeafStore enum map"));
                };
                let store = match key.as_str() {
                    "ScalarConst" => LeafStore::ScalarConst(map.next_value::<Vec<f64>>()?),
                    "VecConst" => {
                        let body = map.next_value::<VecConstBody>()?;
                        LeafStore::VecConst { out_dim: body.out_dim, vals: body.vals }
                    }
                    "ScalarLinear" => LeafStore::ScalarLinear(map.next_value::<ScalarLinearStore>()?),
                    "General" => LeafStore::General(map.next_value::<Vec<LeafModel>>()?),
                    other => {
                        return Err(serde::de::Error::unknown_variant(
                            other,
                            &["ScalarConst", "VecConst", "ScalarLinear", "General"],
                        ));
                    }
                };
                if let Some(extra) = map.next_key::<serde::de::IgnoredAny>()? {
                    let _ = extra;
                    return Err(serde::de::Error::custom("unexpected extra key in LeafStore enum map"));
                }
                Ok(store)
            }
        }

        deserializer.deserialize_any(LeafStoreVisitor)
    }
}

impl LeafStore {
    fn from_leaves(mut leaves: Vec<LeafModel>, out_dim: usize) -> Self {
        if leaves.is_empty() {
            return if out_dim == 1 {
                LeafStore::ScalarConst(Vec::new())
            } else {
                LeafStore::VecConst { out_dim, vals: Vec::new() }
            };
        }
        let all_const = leaves.iter().all(|l| l.features.is_empty());
        if all_const {
            if out_dim == 1 && leaves.iter().all(|l| l.intercept.len() == 1) {
                let vals: Vec<f64> = leaves.into_iter().map(|l| l.intercept[0]).collect();
                return LeafStore::ScalarConst(vals);
            }
            if out_dim > 1 && leaves.iter().all(|l| l.intercept.len() == out_dim) {
                let mut vals = Vec::with_capacity(leaves.len() * out_dim);
                for l in leaves {
                    vals.extend_from_slice(&l.intercept);
                }
                return LeafStore::VecConst { out_dim, vals };
            }
        }
        if out_dim == 1 && leaves.iter().all(|l| l.intercept.len() == 1) {
            let mut raw_scale = None;
            let mut use_bin_mid = None;
            let mut has_safe = None;
            let mut total_terms = 0usize;
            let mut ok = true;
            for l in &leaves {
                if !l.features.is_empty() {
                    let rs = l.raw_scale;
                    let bm = l.use_bin_mid;
                    let sc = !l.s_lo.is_empty();
                    if raw_scale.is_some_and(|v| v != rs)
                        || use_bin_mid.is_some_and(|v| v != bm)
                        || has_safe.is_some_and(|v| v != sc)
                    {
                        ok = false;
                        break;
                    }
                    raw_scale = Some(rs);
                    use_bin_mid = Some(bm);
                    has_safe = Some(sc);
                    total_terms += l.features.len();
                    if l.features.iter().any(|&f| f > u16::MAX as usize) {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && total_terms <= u16::MAX as usize {
                let rs = raw_scale.unwrap_or(false);
                let bm = use_bin_mid.unwrap_or(false);
                let sc = has_safe.unwrap_or(false);
                let n = leaves.len();
                let mut intercept = Vec::with_capacity(n);
                let mut const_fallback = if rs { Vec::with_capacity(n) } else { Vec::new() };
                let mut s_lo = if sc { Vec::with_capacity(n) } else { Vec::new() };
                let mut s_hi = if sc { Vec::with_capacity(n) } else { Vec::new() };
                let mut offsets = Vec::with_capacity(n + 1);
                let mut feats = Vec::with_capacity(total_terms);
                let mut slopes = Vec::with_capacity(total_terms);
                let mut x_bar = if sc { Vec::with_capacity(total_terms) } else { Vec::new() };
                offsets.push(0u16);
                for l in leaves {
                    intercept.push(l.intercept[0]);
                    if rs {
                        const_fallback.push(l.const_fallback.first().copied().unwrap_or(l.intercept[0]));
                    }
                    if sc {
                        s_lo.push(l.s_lo.first().copied().unwrap_or(0.0));
                        s_hi.push(l.s_hi.first().copied().unwrap_or(0.0));
                    }
                    if !l.features.is_empty() {
                        for &f in &l.features {
                            feats.push(f as u16);
                        }
                        slopes.extend_from_slice(&l.slopes);
                        if sc {
                            x_bar.extend_from_slice(&l.x_bar);
                        }
                    }
                    offsets.push(feats.len() as u16);
                }
                return LeafStore::ScalarLinear(ScalarLinearStore {
                    intercept,
                    const_fallback,
                    s_lo,
                    s_hi,
                    offsets,
                    feats,
                    slopes,
                    x_bar,
                    raw_scale: rs,
                    use_bin_mid: bm,
                    has_safe_clamp: sc,
                });
            }
        }
        // Multi-output linear fallback: drop training-only `const_fallback` when `!raw_scale`.
        for l in &mut leaves {
            if !l.raw_scale {
                l.const_fallback = Vec::new();
            }
        }
        LeafStore::General(leaves)
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            LeafStore::ScalarConst(v) => v.len(),
            LeafStore::VecConst { out_dim, vals } => if *out_dim > 0 { vals.len() / *out_dim } else { 0 },
            LeafStore::ScalarLinear(s) => s.len(),
            LeafStore::General(v) => v.len(),
        }
    }

    #[inline]
    fn add_row(&self, li: usize, d: &BinnedData, i: usize, out: &mut [f64]) {
        match self {
            LeafStore::ScalarConst(v) => out[0] += v[li],
            LeafStore::VecConst { out_dim, vals } => {
                let od = *out_dim;
                let src = &vals[li * od..(li + 1) * od];
                for b in 0..od {
                    out[b] += src[b];
                }
            }
            LeafStore::ScalarLinear(s) => s.add_row(li, d, i, out),
            LeafStore::General(v) => v[li].add_to(d, i, out),
        }
    }

    fn collect_lin_features(&self, used_mask: &mut [bool], lin_mask: &mut [bool]) {
        match self {
            LeafStore::ScalarConst(_) | LeafStore::VecConst { .. } => {}
            LeafStore::ScalarLinear(s) => {
                for &f in &s.feats {
                    let fu = f as usize;
                    if fu < used_mask.len() {
                        used_mask[fu] = true;
                    }
                    if fu < lin_mask.len() {
                        lin_mask[fu] = true;
                    }
                }
            }
            LeafStore::General(v) => {
                for lf in v {
                    for &f in &lf.features {
                        if f < used_mask.len() {
                            used_mask[f] = true;
                        }
                        if f < lin_mask.len() {
                            lin_mask[f] = true;
                        }
                    }
                }
            }
        }
    }

    fn lin_mask_u64(&self) -> u64 {
        let mut m = 0u64;
        match self {
            LeafStore::ScalarConst(_) | LeafStore::VecConst { .. } => {}
            LeafStore::ScalarLinear(s) => {
                for li in 0..s.len().min(64) {
                    if s.offsets[li] < s.offsets[li + 1] {
                        m |= 1u64 << li;
                    }
                }
            }
            LeafStore::General(v) => {
                for (li, lf) in v.iter().take(64).enumerate() {
                    if !lf.features.is_empty() {
                        m |= 1u64 << li;
                    }
                }
            }
        }
        m
    }
}

/// Evaluate grouped leaf buckets for compact `ScalarLinearStore` (`out_dim == 1`).
fn apply_scalar_linear_buckets(
    sl_store: &ScalarLinearStore,
    d: &BinnedData,
    base_row: usize,
    tile_len: usize,
    counts: &[u16; 64],
    leaf_ids: &[u8],
    chunk: &mut [f64],
) {
    let n_leaves = sl_store.len();
    let mut offsets = [0u16; 65];
    let mut acc = 0u16;
    for li in 0..n_leaves {
        offsets[li] = acc;
        acc += counts[li];
    }
    offsets[n_leaves] = acc;

    let mut cursor = [0u16; 64];
    cursor[..n_leaves].copy_from_slice(&offsets[..n_leaves]);
    let mut order = [0u16; PRED_TILE];
    for r in 0..tile_len {
        let li = leaf_ids[r] as usize;
        let pos = cursor[li] as usize;
        order[pos] = r as u16;
        cursor[li] = (pos + 1) as u16;
    }

    let n = d.n;
    for li in 0..n_leaves {
        let start_r = offsets[li] as usize;
        let end_r = offsets[li + 1] as usize;
        if start_r == end_r {
            continue;
        }
        let bucket = &order[start_r..end_r];
        let t0 = sl_store.offsets[li] as usize;
        let t1 = sl_store.offsets[li + 1] as usize;
        let b0 = sl_store.intercept[li];
        if t0 == t1 {
            for &r in bucket {
                chunk[r as usize] += b0;
            }
            continue;
        }
        let feats = &sl_store.feats[t0..t1];
        let sl = &sl_store.slopes[t0..t1];
        let nf = feats.len();
        if sl_store.has_safe_clamp {
            let mut bcols: [&[u8]; 16] = [&[]; 16];
            let mut xcols: [&[f32]; 16] = [&[]; 16];
            for t in 0..nf {
                let f = feats[t] as usize;
                bcols[t] = &d.bins[f * n + base_row..f * n + base_row + tile_len];
                if !sl_store.use_bin_mid {
                    xcols[t] = &d.x_norm[f * n + base_row..f * n + base_row + tile_len];
                }
            }
            let lo = sl_store.s_lo[li];
            let hi = sl_store.s_hi[li];
            let xb = &sl_store.x_bar[t0..t1];
            if sl_store.use_bin_mid {
                for &r in bucket {
                    let ri = r as usize;
                    let mut s = 0.0;
                    for t in 0..nf {
                        let bin = bcols[t][ri];
                        if bin != MISSING_BIN {
                            let f = feats[t] as usize;
                            s += sl[t] * (f64::from(d.bin_mid_norm[f][bin as usize]) - xb[t]);
                        }
                    }
                    chunk[ri] += b0 + s.clamp(lo, hi);
                }
            } else {
                for &r in bucket {
                    let ri = r as usize;
                    let mut s = 0.0;
                    for t in 0..nf {
                        if bcols[t][ri] != MISSING_BIN {
                            s += sl[t] * (f64::from(xcols[t][ri]) - xb[t]);
                        }
                    }
                    chunk[ri] += b0 + s.clamp(lo, hi);
                }
            }
        } else if sl_store.use_bin_mid {
            let mut bcols: [&[u8]; 16] = [&[]; 16];
            for t in 0..nf {
                let f = feats[t] as usize;
                bcols[t] = &d.bins[f * n + base_row..f * n + base_row + tile_len];
            }
            for &r in bucket {
                let ri = r as usize;
                let mut v = b0;
                for t in 0..nf {
                    let f = feats[t] as usize;
                    let bin = bcols[t][ri];
                    v += sl[t] * f64::from(d.bin_mid_norm[f][bin as usize]);
                }
                chunk[ri] += v;
            }
        } else if !sl_store.raw_scale {
            let mut cols: [&[f32]; 16] = [&[]; 16];
            for t in 0..nf {
                let f = feats[t] as usize;
                cols[t] = &d.x_norm[f * n + base_row..f * n + base_row + tile_len];
            }
            for &r in bucket {
                let ri = r as usize;
                let mut v = b0;
                for t in 0..nf {
                    v += sl[t] * f64::from(cols[t][ri]);
                }
                chunk[ri] += v;
            }
        } else {
            let mut cols: [&[f32]; 16] = [&[]; 16];
            for t in 0..nf {
                let f = feats[t] as usize;
                cols[t] = &d.x_raw[f * n + base_row..f * n + base_row + tile_len];
            }
            let fb = sl_store.const_fallback[li];
            for &r in bucket {
                let ri = r as usize;
                let mut v = b0;
                let mut ok = true;
                for t in 0..nf {
                    let x = cols[t][ri];
                    if !x.is_finite() {
                        ok = false;
                        break;
                    }
                    v += sl[t] * f64::from(x);
                }
                chunk[ri] += if ok { v } else { fb };
            }
        }
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum VectorTree {
    LeafWise {
        nodes: Vec<SplitNode>,
        cat_masks: Vec<[u64; 4]>,
        leaves: LeafStore,
    },
    Oblivious {
        feature: Vec<usize>,
        bin: Vec<u8>,
        missing_left: Vec<bool>,
        cat_masks: Vec<Option<[u64; 4]>>,
        leaves: LeafStore,
    },
    PerOutput(Vec<VectorTree>),
}

impl VectorTree {
    #[inline]
    pub fn leaf_of_row(&self, d: &BinnedData, i: usize) -> usize {
        match self {
            VectorTree::LeafWise { nodes, cat_masks, .. } => {
                if cat_masks.is_empty() {
                    walk_leafwise(nodes, &d.bins, d.n, i)
                } else {
                    walk_leafwise_cat(nodes, cat_masks, &d.bins, d.n, i)
                }
            }
            VectorTree::Oblivious { feature, bin, missing_left, cat_masks, .. } => {
                let mut leaf = 0usize;
                for l in 0..feature.len() {
                    let b = d.bins[feature[l] * d.n + i];
                    let go_right = if let Some(mask) = cat_masks[l] {
                        !cat_mask_bit(&mask, b)
                    } else {
                        let shift = u8::from(missing_left[l]);
                        b.wrapping_add(shift) > bin[l].wrapping_add(shift)
                    };
                    leaf = (leaf << 1) | usize::from(go_right);
                }
                leaf
            }
            VectorTree::PerOutput(trees) => trees.first().map_or(0, |t| t.leaf_of_row(d, i)),
        }
    }

    fn leaves_mut(&mut self) -> &mut [LeafModel] {
        match self {
            VectorTree::LeafWise { leaves: LeafStore::General(v), .. }
            | VectorTree::Oblivious { leaves: LeafStore::General(v), .. } => v,
            _ => &mut [],
        }
    }

    fn compact_leaves(&mut self, out_dim: usize) {
        match self {
            VectorTree::LeafWise { leaves, .. } | VectorTree::Oblivious { leaves, .. } => {
                if matches!(leaves, LeafStore::General(_)) {
                    let old = std::mem::replace(leaves, LeafStore::ScalarConst(Vec::new()));
                    if let LeafStore::General(v) = old {
                        *leaves = LeafStore::from_leaves(v, out_dim);
                    }
                }
            }
            VectorTree::PerOutput(sub) => {
                for st in sub {
                    st.compact_leaves(1);
                }
            }
        }
    }

    #[inline]
    pub fn add_row(&self, d: &BinnedData, i: usize, out: &mut [f64]) {
        match self {
            VectorTree::LeafWise { nodes, cat_masks, leaves } => {
                let li = if cat_masks.is_empty() {
                    walk_leafwise(nodes, &d.bins, d.n, i)
                } else {
                    walk_leafwise_cat(nodes, cat_masks, &d.bins, d.n, i)
                };
                leaves.add_row(li, d, i, out);
            }
            VectorTree::Oblivious { feature, bin, missing_left, cat_masks, leaves } => {
                let mut leaf = 0usize;
                for l in 0..feature.len() {
                    let b = d.bins[feature[l] * d.n + i];
                    let go_right = if let Some(mask) = cat_masks[l] {
                        !cat_mask_bit(&mask, b)
                    } else {
                        let shift = u8::from(missing_left[l]);
                        b.wrapping_add(shift) > bin[l].wrapping_add(shift)
                    };
                    leaf = (leaf << 1) | usize::from(go_right);
                }
                leaves.add_row(leaf, d, i, out);
            }
            VectorTree::PerOutput(trees) => {
                for (c, st) in trees.iter().enumerate() {
                    let mut tmp = [0.0f64; 1];
                    st.add_row(d, i, &mut tmp);
                    out[c] += tmp[0];
                }
            }
        }
    }

    /// Add this tree's contribution to `chunk` covering rows `base_row..base_row + tile_len`
    /// (`tile_len == chunk.len() / out_dim <= PRED_TILE`).
    fn add_tile(&self, d: &BinnedData, base_row: usize, out_dim: usize, chunk: &mut [f64]) {
        let tile_len = chunk.len() / out_dim;
        if tile_len == 0 {
            return;
        }
        let bins = &d.bins;
        let n = d.n;
        match self {
            VectorTree::LeafWise { nodes, cat_masks, leaves } => {
                let n_leaves = leaves.len();
                if !cat_masks.is_empty() {
                    if let LeafStore::ScalarConst(vals) = leaves {
                        let md = min_leaf_depth(nodes);
                        let mut r = 0usize;
                        while r + 4 <= tile_len {
                            let i0 = base_row + r;
                            let i1 = i0 + 1;
                            let i2 = i0 + 2;
                            let i3 = i0 + 3;
                            let (mut n0, mut n1, mut n2, mut n3) = (0usize, 0usize, 0usize, 0usize);
                            for _ in 0..md {
                                let d0 = nodes[n0];
                                let d1 = nodes[n1];
                                let d2 = nodes[n2];
                                let d3 = nodes[n3];
                                n0 = d0.next_idx_cat(bins[d0.feature as usize * n + i0], cat_masks);
                                n1 = d1.next_idx_cat(bins[d1.feature as usize * n + i1], cat_masks);
                                n2 = d2.next_idx_cat(bins[d2.feature as usize * n + i2], cat_masks);
                                n3 = d3.next_idx_cat(bins[d3.feature as usize * n + i3], cat_masks);
                            }
                            while nodes[n0].left != LEAF_SENTINEL {
                                let nd = nodes[n0];
                                n0 = nd.next_idx_cat(bins[nd.feature as usize * n + i0], cat_masks);
                            }
                            while nodes[n1].left != LEAF_SENTINEL {
                                let nd = nodes[n1];
                                n1 = nd.next_idx_cat(bins[nd.feature as usize * n + i1], cat_masks);
                            }
                            while nodes[n2].left != LEAF_SENTINEL {
                                let nd = nodes[n2];
                                n2 = nd.next_idx_cat(bins[nd.feature as usize * n + i2], cat_masks);
                            }
                            while nodes[n3].left != LEAF_SENTINEL {
                                let nd = nodes[n3];
                                n3 = nd.next_idx_cat(bins[nd.feature as usize * n + i3], cat_masks);
                            }
                            chunk[r] += vals[nodes[n0].right as usize];
                            chunk[r + 1] += vals[nodes[n1].right as usize];
                            chunk[r + 2] += vals[nodes[n2].right as usize];
                            chunk[r + 3] += vals[nodes[n3].right as usize];
                            r += 4;
                        }
                        while r < tile_len {
                            let li = walk_leafwise_cat(nodes, cat_masks, bins, n, base_row + r);
                            chunk[r] += vals[li];
                            r += 1;
                        }
                        return;
                    }
                    if let LeafStore::VecConst { out_dim: od, vals } = leaves {
                        let od = *od;
                        for r in 0..tile_len {
                            let li = walk_leafwise_cat(nodes, cat_masks, bins, n, base_row + r);
                            let src = &vals[li * od..(li + 1) * od];
                            let dst = &mut chunk[r * od..(r + 1) * od];
                            for b in 0..od {
                                dst[b] += src[b];
                            }
                        }
                        return;
                    }
                    if n_leaves <= 64 && tile_len <= PRED_TILE {
                        let mut leaf_ids = [0u8; PRED_TILE];
                        let mut counts = [0u16; 64];
                        for r in 0..tile_len {
                            let li = walk_leafwise_cat(nodes, cat_masks, bins, n, base_row + r);
                            leaf_ids[r] = li as u8;
                            counts[li] += 1;
                        }
                        match leaves {
                            LeafStore::ScalarLinear(sl) => apply_scalar_linear_buckets(
                                sl,
                                d,
                                base_row,
                                tile_len,
                                &counts,
                                &leaf_ids[..tile_len],
                                chunk,
                            ),
                            LeafStore::General(gv) => apply_leaf_buckets(
                                gv,
                                d,
                                base_row,
                                tile_len,
                                out_dim,
                                &counts,
                                &leaf_ids[..tile_len],
                                chunk,
                            ),
                            _ => unreachable!(),
                        }
                        return;
                    }
                    for r in 0..tile_len {
                        self.add_row(d, base_row + r, &mut chunk[r * out_dim..(r + 1) * out_dim]);
                    }
                    return;
                }
                if let LeafStore::ScalarConst(vals) = leaves {
                    let md = min_leaf_depth(nodes);
                    let mut r = 0usize;
                    while r + 4 <= tile_len {
                        let i0 = base_row + r;
                        let i1 = i0 + 1;
                        let i2 = i0 + 2;
                        let i3 = i0 + 3;
                        let (mut n0, mut n1, mut n2, mut n3) = (0usize, 0usize, 0usize, 0usize);
                        for _ in 0..md {
                            let d0 = nodes[n0];
                            let d1 = nodes[n1];
                            let d2 = nodes[n2];
                            let d3 = nodes[n3];
                            n0 = d0.next_idx(bins[d0.feature as usize * n + i0]);
                            n1 = d1.next_idx(bins[d1.feature as usize * n + i1]);
                            n2 = d2.next_idx(bins[d2.feature as usize * n + i2]);
                            n3 = d3.next_idx(bins[d3.feature as usize * n + i3]);
                        }
                        while nodes[n0].left != LEAF_SENTINEL {
                            let nd = nodes[n0];
                            n0 = nd.next_idx(bins[nd.feature as usize * n + i0]);
                        }
                        while nodes[n1].left != LEAF_SENTINEL {
                            let nd = nodes[n1];
                            n1 = nd.next_idx(bins[nd.feature as usize * n + i1]);
                        }
                        while nodes[n2].left != LEAF_SENTINEL {
                            let nd = nodes[n2];
                            n2 = nd.next_idx(bins[nd.feature as usize * n + i2]);
                        }
                        while nodes[n3].left != LEAF_SENTINEL {
                            let nd = nodes[n3];
                            n3 = nd.next_idx(bins[nd.feature as usize * n + i3]);
                        }
                        chunk[r] += vals[nodes[n0].right as usize];
                        chunk[r + 1] += vals[nodes[n1].right as usize];
                        chunk[r + 2] += vals[nodes[n2].right as usize];
                        chunk[r + 3] += vals[nodes[n3].right as usize];
                        r += 4;
                    }
                    while r < tile_len {
                        let li = walk_leafwise(nodes, bins, n, base_row + r);
                        chunk[r] += vals[li];
                        r += 1;
                    }
                    return;
                }

                if let LeafStore::VecConst { out_dim: od, vals } = leaves {
                    let od = *od;
                    let md = min_leaf_depth(nodes);
                    let mut r = 0usize;
                    while r + 4 <= tile_len {
                        let i0 = base_row + r;
                        let i1 = i0 + 1;
                        let i2 = i0 + 2;
                        let i3 = i0 + 3;
                        let (mut n0, mut n1, mut n2, mut n3) = (0usize, 0usize, 0usize, 0usize);
                        for _ in 0..md {
                            let d0 = nodes[n0];
                            let d1 = nodes[n1];
                            let d2 = nodes[n2];
                            let d3 = nodes[n3];
                            n0 = d0.next_idx(bins[d0.feature as usize * n + i0]);
                            n1 = d1.next_idx(bins[d1.feature as usize * n + i1]);
                            n2 = d2.next_idx(bins[d2.feature as usize * n + i2]);
                            n3 = d3.next_idx(bins[d3.feature as usize * n + i3]);
                        }
                        while nodes[n0].left != LEAF_SENTINEL {
                            let nd = nodes[n0];
                            n0 = nd.next_idx(bins[nd.feature as usize * n + i0]);
                        }
                        while nodes[n1].left != LEAF_SENTINEL {
                            let nd = nodes[n1];
                            n1 = nd.next_idx(bins[nd.feature as usize * n + i1]);
                        }
                        while nodes[n2].left != LEAF_SENTINEL {
                            let nd = nodes[n2];
                            n2 = nd.next_idx(bins[nd.feature as usize * n + i2]);
                        }
                        while nodes[n3].left != LEAF_SENTINEL {
                            let nd = nodes[n3];
                            n3 = nd.next_idx(bins[nd.feature as usize * n + i3]);
                        }
                        let ls = [
                            nodes[n0].right as usize,
                            nodes[n1].right as usize,
                            nodes[n2].right as usize,
                            nodes[n3].right as usize,
                        ];
                        for (k, &li) in ls.iter().enumerate() {
                            let src = &vals[li * od..(li + 1) * od];
                            let dst = &mut chunk[(r + k) * od..(r + k + 1) * od];
                            for b in 0..od {
                                dst[b] += src[b];
                            }
                        }
                        r += 4;
                    }
                    while r < tile_len {
                        let li = walk_leafwise(nodes, bins, n, base_row + r);
                        let src = &vals[li * od..(li + 1) * od];
                        let dst = &mut chunk[r * od..(r + 1) * od];
                        for b in 0..od {
                            dst[b] += src[b];
                        }
                        r += 1;
                    }
                    return;
                }

                if n_leaves <= 64 && tile_len <= PRED_TILE {
                    let mut leaf_ids = [0u8; PRED_TILE];
                    let mut counts = [0u16; 64];
                    let md = min_leaf_depth(nodes);
                    let mut r = 0usize;
                    while r + 4 <= tile_len {
                        let i0 = base_row + r;
                        let i1 = i0 + 1;
                        let i2 = i0 + 2;
                        let i3 = i0 + 3;
                        let (mut n0, mut n1, mut n2, mut n3) = (0usize, 0usize, 0usize, 0usize);
                        for _ in 0..md {
                            let d0 = nodes[n0];
                            let d1 = nodes[n1];
                            let d2 = nodes[n2];
                            let d3 = nodes[n3];
                            n0 = d0.next_idx(bins[d0.feature as usize * n + i0]);
                            n1 = d1.next_idx(bins[d1.feature as usize * n + i1]);
                            n2 = d2.next_idx(bins[d2.feature as usize * n + i2]);
                            n3 = d3.next_idx(bins[d3.feature as usize * n + i3]);
                        }
                        while nodes[n0].left != LEAF_SENTINEL {
                            let nd = nodes[n0];
                            n0 = nd.next_idx(bins[nd.feature as usize * n + i0]);
                        }
                        while nodes[n1].left != LEAF_SENTINEL {
                            let nd = nodes[n1];
                            n1 = nd.next_idx(bins[nd.feature as usize * n + i1]);
                        }
                        while nodes[n2].left != LEAF_SENTINEL {
                            let nd = nodes[n2];
                            n2 = nd.next_idx(bins[nd.feature as usize * n + i2]);
                        }
                        while nodes[n3].left != LEAF_SENTINEL {
                            let nd = nodes[n3];
                            n3 = nd.next_idx(bins[nd.feature as usize * n + i3]);
                        }
                        let l0 = nodes[n0].right as usize;
                        let l1 = nodes[n1].right as usize;
                        let l2 = nodes[n2].right as usize;
                        let l3 = nodes[n3].right as usize;
                        leaf_ids[r] = l0 as u8;
                        leaf_ids[r + 1] = l1 as u8;
                        leaf_ids[r + 2] = l2 as u8;
                        leaf_ids[r + 3] = l3 as u8;
                        counts[l0] += 1;
                        counts[l1] += 1;
                        counts[l2] += 1;
                        counts[l3] += 1;
                        r += 4;
                    }
                    while r < tile_len {
                        let li = walk_leafwise(nodes, bins, n, base_row + r);
                        leaf_ids[r] = li as u8;
                        counts[li] += 1;
                        r += 1;
                    }
                    match leaves {
                        LeafStore::ScalarLinear(sl) => apply_scalar_linear_buckets(
                            sl,
                            d,
                            base_row,
                            tile_len,
                            &counts,
                            &leaf_ids[..tile_len],
                            chunk,
                        ),
                        LeafStore::General(gv) => apply_leaf_buckets(
                            gv,
                            d,
                            base_row,
                            tile_len,
                            out_dim,
                            &counts,
                            &leaf_ids[..tile_len],
                            chunk,
                        ),
                        _ => unreachable!(),
                    }
                    return;
                }

                for r in 0..tile_len {
                    self.add_row(d, base_row + r, &mut chunk[r * out_dim..(r + 1) * out_dim]);
                }
            }
            VectorTree::Oblivious { feature, bin, missing_left, cat_masks, leaves } => {
                let n_leaves = leaves.len();
                if n_leaves <= 64 && tile_len <= PRED_TILE {
                    let mut leaf_ids = [0u8; PRED_TILE];
                    for l in 0..feature.len() {
                        let col = &bins[feature[l] * n + base_row..feature[l] * n + base_row + tile_len];
                        if let Some(mask) = cat_masks[l] {
                            for r in 0..tile_len {
                                let go_right = u8::from(!cat_mask_bit(&mask, col[r]));
                                leaf_ids[r] = (leaf_ids[r] << 1) | go_right;
                            }
                        } else {
                            let shift = u8::from(missing_left[l]);
                            let thresh = bin[l].wrapping_add(shift);
                            for r in 0..tile_len {
                                let go_right = u8::from(col[r].wrapping_add(shift) > thresh);
                                leaf_ids[r] = (leaf_ids[r] << 1) | go_right;
                            }
                        }
                    }
                    if let LeafStore::ScalarConst(vals) = leaves {
                        for r in 0..tile_len {
                            chunk[r] += vals[leaf_ids[r] as usize];
                        }
                        return;
                    }
                    if let LeafStore::VecConst { out_dim: od, vals } = leaves {
                        let od = *od;
                        for r in 0..tile_len {
                            let li = leaf_ids[r] as usize;
                            let src = &vals[li * od..(li + 1) * od];
                            let dst = &mut chunk[r * od..(r + 1) * od];
                            for b in 0..od {
                                dst[b] += src[b];
                            }
                        }
                        return;
                    }
                    let mut counts = [0u16; 64];
                    for r in 0..tile_len {
                        counts[leaf_ids[r] as usize] += 1;
                    }
                    match leaves {
                        LeafStore::ScalarLinear(sl) => apply_scalar_linear_buckets(
                            sl,
                            d,
                            base_row,
                            tile_len,
                            &counts,
                            &leaf_ids[..tile_len],
                            chunk,
                        ),
                        LeafStore::General(gv) => apply_leaf_buckets(
                            gv,
                            d,
                            base_row,
                            tile_len,
                            out_dim,
                            &counts,
                            &leaf_ids[..tile_len],
                            chunk,
                        ),
                        _ => unreachable!(),
                    }
                    return;
                }
                for r in 0..tile_len {
                    self.add_row(d, base_row + r, &mut chunk[r * out_dim..(r + 1) * out_dim]);
                }
            }
            VectorTree::PerOutput(trees) => {
                if tile_len <= PRED_TILE {
                    let mut tmp = [0.0f64; PRED_TILE];
                    for (c, st) in trees.iter().enumerate() {
                        tmp[..tile_len].fill(0.0);
                        st.add_tile(d, base_row, 1, &mut tmp[..tile_len]);
                        for r in 0..tile_len {
                            chunk[r * out_dim + c] += tmp[r];
                        }
                    }
                } else {
                    let mut tmp = vec![0.0f64; tile_len];
                    for (c, st) in trees.iter().enumerate() {
                        tmp.fill(0.0);
                        st.add_tile(d, base_row, 1, &mut tmp);
                        for r in 0..tile_len {
                            chunk[r * out_dim + c] += tmp[r];
                        }
                    }
                }
            }
        }
    }

    pub fn add_all(&self, d: &BinnedData, out_dim: usize, raw: &mut [f64]) {
        self.add_all_pool(d, out_dim, raw, None);
    }

    fn add_all_pool(&self, d: &BinnedData, out_dim: usize, raw: &mut [f64], pool: Option<&SpinPool>) {
        const CHUNK_ROWS: usize = 4096;
        let eval_chunk = |ci: usize, chunk: &mut [f64]| {
            let base = ci * CHUNK_ROWS;
            let n_rows = chunk.len() / out_dim;
            let mut off = 0usize;
            while off < n_rows {
                let len = (n_rows - off).min(PRED_TILE);
                self.add_tile(
                    d,
                    base + off,
                    out_dim,
                    &mut chunk[off * out_dim..(off + len) * out_dim],
                );
                off += len;
            }
        };
        if d.n < CHUNK_ROWS * 2 || (pool.is_none() && inner_seq()) {
            eval_chunk(0, raw);
        } else if let Some(p) = pool {
            p.par_chunks_mut(raw, CHUNK_ROWS * out_dim, eval_chunk);
        } else {
            raw.par_chunks_mut(CHUNK_ROWS * out_dim)
                .enumerate()
                .for_each(|(ci, chunk)| eval_chunk(ci, chunk));
        }
    }
}

const COMPILED_TILE: usize = 1024;
const LIN_SLOT_NONE: u16 = u16::MAX;
const LW_LEAF_BIT: u16 = 0x8000;

#[derive(Clone, Copy)]
#[repr(C)]
struct ObLevel {
    feature: u16,
    bin_shifted: u8,
    missing_shift: u8,
    cat_mask_idx: u32,
}

#[derive(Clone, Copy)]
struct ObTreeMeta {
    level_off: u32,
    leaf_off: u32,
    lin_slot_off: u32,
    lin_meta_off: u32,
    lin_mask: u64,
    n_lin: u16,
    depth: u8,
    has_cats: bool,
}

/// Unified branchless split node for mixed numeric+categorical LeafWise trees: every split
/// (numeric or categorical, including `MISSING_BIN = 255`) compiles to a 256-bit `mask` so
/// traversal executes zero `missing_shift >= 2` branches and zero indirect `cat_masks` loads.
#[derive(Clone, Copy)]
#[repr(C)]
struct CatSplitNode {
    mask: [u64; 4],
    feature: u16,
    left: u16,
    right: u16,
    _pad: u16,
}

impl CatSplitNode {
    #[inline(always)]
    fn next_idx(&self, b: u8) -> usize {
        let go_left = ((self.mask[(b >> 6) as usize] >> (b & 63)) & 1) != 0;
        if go_left { self.left as usize } else { self.right as usize }
    }
}

#[derive(Clone, Copy)]
struct LwTreeMeta {
    node_off: u32,
    leaf_off: u32,
    lin_slot_off: u32,
    lin_meta_off: u32,
    n_nodes: u16,
    n_lin: u16,
    has_cats: bool,
}

#[derive(Clone, Copy)]
#[repr(C)]
struct LinearLeafMeta {
    lo: f32,
    hi: f32,
    off: u32,
    nf: u8,
    _pad: [u8; 3],
}

#[derive(Clone)]
struct CompiledFlat {
    out_dim: usize,
    ob_trees: Vec<ObTreeMeta>,
    ob_levels: Vec<ObLevel>,
    lw_trees: Vec<LwTreeMeta>,
    lw_nodes: Vec<SplitNode>,
    lw_cat_nodes: Vec<CatSplitNode>,
    cat_masks: Vec<[u64; 4]>,
    leaf_vals: Vec<f32>,
    lin_slots: Vec<u16>,
    lin_metas: Vec<LinearLeafMeta>,
    lin_feats: Vec<u16>,
    lin_sl_xb: Vec<[f32; 2]>,
}

#[derive(Clone)]
enum CompiledKind {
    Single(CompiledFlat),
    PerOutput(Vec<CompiledFlat>),
}

#[derive(Clone)]
pub(crate) struct CompiledModel {
    out_dim: usize,
    n_trees: usize,
    kind: CompiledKind,
}

impl CompiledFlat {
    fn empty(out_dim: usize) -> Self {
        Self {
            out_dim,
            ob_trees: Vec::new(),
            ob_levels: Vec::new(),
            lw_trees: Vec::new(),
            lw_nodes: Vec::new(),
            lw_cat_nodes: Vec::new(),
            cat_masks: Vec::new(),
            leaf_vals: Vec::new(),
            lin_slots: Vec::new(),
            lin_metas: Vec::new(),
            lin_feats: Vec::new(),
            lin_sl_xb: Vec::new(),
        }
    }

    /// Compiled memory footprint in bytes (flat arrays only).
    fn ram_bytes(&self) -> usize {
        self.ob_trees.len() * std::mem::size_of::<ObTreeMeta>()
            + self.ob_levels.len() * std::mem::size_of::<ObLevel>()
            + self.lw_trees.len() * std::mem::size_of::<LwTreeMeta>()
            + self.lw_nodes.len() * std::mem::size_of::<SplitNode>()
            + self.lw_cat_nodes.len() * std::mem::size_of::<CatSplitNode>()
            + self.cat_masks.len() * std::mem::size_of::<[u64; 4]>()
            + self.leaf_vals.len() * std::mem::size_of::<f32>()
            + self.lin_slots.len() * std::mem::size_of::<u16>()
            + self.lin_metas.len() * std::mem::size_of::<LinearLeafMeta>()
            + self.lin_feats.len() * std::mem::size_of::<u16>()
            + self.lin_sl_xb.len() * std::mem::size_of::<[f32; 2]>()
    }

    /// Deterministic structural per-row predict cost estimate derived directly from compiled ops.
    fn predict_cost(&self) -> f64 {
        let od = self.out_dim.max(1) as f64;
        let mut cost = 0.0f64;
        for tm in &self.ob_trees {
            let d = tm.depth.max(1) as f64;
            let base = if !tm.has_cats && tm.n_lin == 0 && self.out_dim == 1 {
                // Fused AVX2/FMA numeric constant oblivious kernel.
                0.65 * d
            } else {
                let cat_mul = if tm.has_cats { 1.35 } else { 1.0 };
                let lin_add = if tm.n_lin > 0 { 2.0 } else { 0.0 };
                0.9 * d * cat_mul + lin_add + 0.35 * (od - 1.0)
            };
            cost += base;
        }
        for tm in &self.lw_trees {
            let avg_depth = ((tm.n_nodes as f64) + 1.0).log2().max(1.0);
            let cat_mul = if tm.has_cats { 1.3 } else { 1.0 };
            let lin_add = if tm.n_lin > 0 { 2.5 } else { 0.0 };
            cost += 1.35 * avg_depth * cat_mul + lin_add + 0.4 * (od - 1.0);
        }
        cost
    }

    fn push_leaves(&mut self, leaves: &LeafStore, out_dim: usize) -> Option<(u32, u32, u32, u16)> {
        let leaf_off = u32::try_from(self.leaf_vals.len()).ok()?;
        match leaves {
            LeafStore::ScalarConst(vals) => {
                if out_dim != 1 {
                    return None;
                }
                for &v in vals {
                    self.leaf_vals.push(v as f32);
                }
                Some((leaf_off, 0, 0, 0))
            }
            LeafStore::VecConst { out_dim: od, vals } => {
                if *od != out_dim {
                    return None;
                }
                for &v in vals {
                    self.leaf_vals.push(v as f32);
                }
                Some((leaf_off, 0, 0, 0))
            }
            LeafStore::ScalarLinear(sl) => {
                if out_dim != 1 || sl.raw_scale || sl.use_bin_mid {
                    return None;
                }
                for &v in &sl.intercept {
                    self.leaf_vals.push(v as f32);
                }
                let lin_slot_off = u32::try_from(self.lin_slots.len()).ok()?;
                let lin_meta_off = u32::try_from(self.lin_metas.len()).ok()?;
                let mut local_slot: u16 = 0;
                for li in 0..sl.len() {
                    let t0 = sl.offsets[li] as usize;
                    let t1 = sl.offsets[li + 1] as usize;
                    if t0 == t1 {
                        self.lin_slots.push(LIN_SLOT_NONE);
                    } else {
                        let nf = t1 - t0;
                        if nf > 255 || local_slot == LIN_SLOT_NONE {
                            return None;
                        }
                        self.lin_slots.push(local_slot);
                        local_slot += 1;
                        let off = u32::try_from(self.lin_feats.len()).ok()?;
                        let (lo, hi) = if sl.has_safe_clamp {
                            let lo = sl.s_lo[li] as f32;
                            let hi = (sl.s_hi[li] as f32).max(lo);
                            (lo, hi)
                        } else {
                            (f32::NEG_INFINITY, f32::INFINITY)
                        };
                        for t in t0..t1 {
                            let f = sl.feats[t];
                            let s = sl.slopes[t] as f32;
                            let xb = if sl.has_safe_clamp { sl.x_bar[t] as f32 } else { 0.0f32 };
                            self.lin_feats.push(f);
                            self.lin_sl_xb.push([s, xb]);
                        }
                        self.lin_metas.push(LinearLeafMeta {
                            lo,
                            hi,
                            off,
                            nf: nf as u8,
                            _pad: [0; 3],
                        });
                    }
                }
                Some((leaf_off, lin_slot_off, lin_meta_off, local_slot))
            }
            LeafStore::General(leaves) => {
                let has_linear = leaves.iter().any(|l| !l.features.is_empty());
                if has_linear && out_dim != 1 {
                    return None;
                }
                for lf in leaves {
                    if lf.intercept.len() != out_dim {
                        return None;
                    }
                    for &v in &lf.intercept {
                        self.leaf_vals.push(v as f32);
                    }
                }
                if !has_linear {
                    return Some((leaf_off, 0, 0, 0));
                }
                let lin_slot_off = u32::try_from(self.lin_slots.len()).ok()?;
                let lin_meta_off = u32::try_from(self.lin_metas.len()).ok()?;
                let mut local_slot: u16 = 0;
                for lf in leaves {
                    if lf.features.is_empty() {
                        self.lin_slots.push(LIN_SLOT_NONE);
                    } else {
                        if lf.raw_scale || lf.use_bin_mid || lf.features.len() > 255 {
                            return None;
                        }
                        if local_slot == LIN_SLOT_NONE {
                            return None;
                        }
                        self.lin_slots.push(local_slot);
                        local_slot += 1;
                        let off = u32::try_from(self.lin_feats.len()).ok()?;
                        let nf = lf.features.len();
                        let (lo, hi, has_xb) = if !lf.s_lo.is_empty() {
                            let lo = lf.s_lo[0] as f32;
                            let hi = (lf.s_hi[0] as f32).max(lo);
                            (lo, hi, true)
                        } else {
                            (f32::NEG_INFINITY, f32::INFINITY, false)
                        };
                        for t in 0..nf {
                            let f = u16::try_from(lf.features[t]).ok()?;
                            let sl = lf.slopes[t] as f32;
                            let xb = if has_xb { lf.x_bar[t] as f32 } else { 0.0f32 };
                            self.lin_feats.push(f);
                            self.lin_sl_xb.push([sl, xb]);
                        }
                        self.lin_metas.push(LinearLeafMeta {
                            lo,
                            hi,
                            off,
                            nf: nf as u8,
                            _pad: [0; 3],
                        });
                    }
                }
                Some((leaf_off, lin_slot_off, lin_meta_off, local_slot))
            }
        }
    }

    fn push_tree(&mut self, tree: &VectorTree, out_dim: usize) -> Option<()> {
        match tree {
            VectorTree::Oblivious { feature, bin, missing_left, cat_masks, leaves } => {
                assert_eq!(MISSING_BIN, 255);
                let depth = feature.len();
                if depth == 0 || depth > 8 || leaves.len() != (1usize << depth) {
                    return None;
                }
                let level_off = u32::try_from(self.ob_levels.len()).ok()?;
                let mut has_cats = false;
                for l in 0..depth {
                    let feat = u16::try_from(feature[l]).ok()?;
                    if let Some(mask) = cat_masks[l] {
                        has_cats = true;
                        let mi = u32::try_from(self.cat_masks.len()).ok()?;
                        self.cat_masks.push(mask);
                        self.ob_levels.push(ObLevel {
                            feature: feat,
                            bin_shifted: 0,
                            missing_shift: 2,
                            cat_mask_idx: mi,
                        });
                    } else {
                        if bin[l] >= MISSING_BIN {
                            return None;
                        }
                        let shift = u8::from(missing_left[l]);
                        let thresh = bin[l].wrapping_add(shift);
                        self.ob_levels.push(ObLevel {
                            feature: feat,
                            bin_shifted: thresh,
                            missing_shift: shift,
                            cat_mask_idx: 0,
                        });
                    }
                }
                let (leaf_off, lin_slot_off, lin_meta_off, n_lin) =
                    self.push_leaves(leaves, out_dim)?;
                let lin_mask = if n_lin > 0 && depth <= 6 {
                    leaves.lin_mask_u64()
                } else {
                    0u64
                };
                self.ob_trees.push(ObTreeMeta {
                    level_off,
                    leaf_off,
                    lin_slot_off,
                    lin_meta_off,
                    lin_mask,
                    n_lin,
                    depth: depth as u8,
                    has_cats,
                });
                Some(())
            }
            VectorTree::LeafWise { nodes, cat_masks, leaves } => {
                if nodes.is_empty() || leaves.len() >= LW_LEAF_BIT as usize {
                    return None;
                }
                let mut old_to_new = vec![0u16; nodes.len()];
                let mut n_internal = 0usize;
                for (i, nd) in nodes.iter().enumerate() {
                    if nd.left == LEAF_SENTINEL {
                        let li = nd.right as usize;
                        if li >= leaves.len() {
                            return None;
                        }
                        old_to_new[i] = LW_LEAF_BIT | nd.right;
                    } else {
                        if n_internal >= LW_LEAF_BIT as usize {
                            return None;
                        }
                        old_to_new[i] = n_internal as u16;
                        n_internal += 1;
                    }
                }
                if n_internal == 0 {
                    if nodes[0].left != LEAF_SENTINEL || nodes[0].right != 0 {
                        return None;
                    }
                } else if old_to_new[0] != 0 {
                    return None;
                }
                let has_cats = !cat_masks.is_empty();
                let node_off = if has_cats {
                    u32::try_from(self.lw_cat_nodes.len()).ok()?
                } else {
                    u32::try_from(self.lw_nodes.len()).ok()?
                };
                for nd in nodes {
                    if nd.left != LEAF_SENTINEL {
                        let l_idx = nd.left as usize;
                        let r_idx = nd.right as usize;
                        if l_idx >= nodes.len() || r_idx >= nodes.len() {
                            return None;
                        }
                        if has_cats {
                            let mask = if nd.missing_shift >= 2 {
                                let mi = ((nd.missing_shift - 2) as usize) * 256 + nd.bin_shifted as usize;
                                if mi >= cat_masks.len() {
                                    return None;
                                }
                                cat_masks[mi]
                            } else {
                                let mut m = [0u64; 4];
                                for b in 0u8..=255 {
                                    if b.wrapping_add(nd.missing_shift) <= nd.bin_shifted {
                                        cat_mask_set(&mut m, b);
                                    }
                                }
                                m
                            };
                            self.lw_cat_nodes.push(CatSplitNode {
                                mask,
                                feature: nd.feature,
                                left: old_to_new[l_idx],
                                right: old_to_new[r_idx],
                                _pad: 0,
                            });
                        } else {
                            self.lw_nodes.push(SplitNode {
                                feature: nd.feature,
                                left: old_to_new[l_idx],
                                right: old_to_new[r_idx],
                                bin_shifted: nd.bin_shifted,
                                missing_shift: nd.missing_shift,
                            });
                        }
                    }
                }
                let (leaf_off, lin_slot_off, lin_meta_off, n_lin) =
                    self.push_leaves(leaves, out_dim)?;
                self.lw_trees.push(LwTreeMeta {
                    node_off,
                    leaf_off,
                    lin_slot_off,
                    lin_meta_off,
                    n_nodes: n_internal as u16,
                    n_lin,
                    has_cats,
                });
                Some(())
            }
            VectorTree::PerOutput(_) => None,
        }
    }

    /// Evaluate linear-leaf adjustments for a compact pre-filtered list of `(row_in_tile, slot)` pairs.
    /// Avoids scanning constant rows completely (on `ob6_safelin`, 68%-98% of rows never enter here).
    #[inline(never)]
    fn eval_linear_pairs(
        &self,
        d: &BinnedData,
        base_row: usize,
        tile_len: usize,
        lin_meta_off: u32,
        n_lin: usize,
        lin_rows: &[u16],
        lin_slots_hit: &[u16],
        chunk: &mut [f64],
    ) {
        let m = lin_rows.len();
        if m == 0 {
            return;
        }
        let n = d.n;
        let x_norm = &d.x_norm;
        let metas = &self.lin_metas[lin_meta_off as usize..];

        // Small hit count or >64 linear leaves: evaluate directly without building 64-bin buckets.
        if m <= 16 || n_lin > 64 {
            if d.x_norm_nan_missing {
                for idx in 0..m {
                    let ri = lin_rows[idx] as usize;
                    let meta = metas[lin_slots_hit[idx] as usize];
                    let off = meta.off as usize;
                    let nf = meta.nf as usize;
                    let row = base_row + ri;
                    let mut s = 0.0f32;
                    for k in 0..nf {
                        let f = self.lin_feats[off + k] as usize;
                        let x = x_norm[f * n + row];
                        if !x.is_nan() {
                            let [sl, xb] = self.lin_sl_xb[off + k];
                            s += sl * (x - xb);
                        }
                    }
                    chunk[ri] += f64::from(s.clamp(meta.lo, meta.hi));
                }
            } else {
                let bins = &d.bins;
                for idx in 0..m {
                    let ri = lin_rows[idx] as usize;
                    let meta = metas[lin_slots_hit[idx] as usize];
                    let off = meta.off as usize;
                    let nf = meta.nf as usize;
                    let row = base_row + ri;
                    let mut s = 0.0f32;
                    for k in 0..nf {
                        let f = self.lin_feats[off + k] as usize;
                        if bins[f * n + row] != MISSING_BIN {
                            let [sl, xb] = self.lin_sl_xb[off + k];
                            s += sl * (x_norm[f * n + row] - xb);
                        }
                    }
                    chunk[ri] += f64::from(s.clamp(meta.lo, meta.hi));
                }
            }
            return;
        }

        let mut counts = [0u16; 64];
        for &sl in &lin_slots_hit[..m] {
            counts[(sl as usize) & 63] += 1;
        }
        let mut offsets = [0u16; 65];
        let mut acc = 0u16;
        for s in 0..n_lin {
            offsets[s] = acc;
            acc += counts[s];
        }
        offsets[n_lin] = acc;
        let mut cursor = [0u16; 64];
        cursor[..n_lin].copy_from_slice(&offsets[..n_lin]);
        let mut order = [0u16; COMPILED_TILE];
        for idx in 0..m {
            let s = (lin_slots_hit[idx] as usize) & 63;
            let pos = cursor[s] as usize;
            order[pos] = lin_rows[idx];
            cursor[s] = (pos + 1) as u16;
        }

        if d.x_norm_nan_missing {
            for s in 0..n_lin {
                let start = offsets[s] as usize;
                let end = offsets[s + 1] as usize;
                if start == end {
                    continue;
                }
                let bucket = &order[start..end];
                let meta = metas[s];
                let off = meta.off as usize;
                let nf = meta.nf as usize;
                let lo = meta.lo;
                let hi = meta.hi;
                match nf {
                    1 => {
                        let f0 = self.lin_feats[off] as usize;
                        let c0 = &x_norm[f0 * n + base_row..f0 * n + base_row + tile_len];
                        let [s0, x0] = self.lin_sl_xb[off];
                        for &r in bucket {
                            let ri = r as usize;
                            let v0 = c0[ri];
                            let v = if !v0.is_nan() { s0 * (v0 - x0) } else { 0.0 };
                            chunk[ri] += f64::from(v.clamp(lo, hi));
                        }
                    }
                    2 => {
                        let f0 = self.lin_feats[off] as usize;
                        let f1 = self.lin_feats[off + 1] as usize;
                        let c0 = &x_norm[f0 * n + base_row..f0 * n + base_row + tile_len];
                        let c1 = &x_norm[f1 * n + base_row..f1 * n + base_row + tile_len];
                        let [s0, x0] = self.lin_sl_xb[off];
                        let [s1, x1] = self.lin_sl_xb[off + 1];
                        for &r in bucket {
                            let ri = r as usize;
                            let v0 = c0[ri];
                            let v1 = c1[ri];
                            let mut v = 0.0f32;
                            if !v0.is_nan() { v += s0 * (v0 - x0); }
                            if !v1.is_nan() { v += s1 * (v1 - x1); }
                            chunk[ri] += f64::from(v.clamp(lo, hi));
                        }
                    }
                    3 => {
                        let f0 = self.lin_feats[off] as usize;
                        let f1 = self.lin_feats[off + 1] as usize;
                        let f2 = self.lin_feats[off + 2] as usize;
                        let c0 = &x_norm[f0 * n + base_row..f0 * n + base_row + tile_len];
                        let c1 = &x_norm[f1 * n + base_row..f1 * n + base_row + tile_len];
                        let c2 = &x_norm[f2 * n + base_row..f2 * n + base_row + tile_len];
                        let [s0, x0] = self.lin_sl_xb[off];
                        let [s1, x1] = self.lin_sl_xb[off + 1];
                        let [s2, x2] = self.lin_sl_xb[off + 2];
                        for &r in bucket {
                            let ri = r as usize;
                            let v0 = c0[ri];
                            let v1 = c1[ri];
                            let v2 = c2[ri];
                            let mut v = 0.0f32;
                            if !v0.is_nan() { v += s0 * (v0 - x0); }
                            if !v1.is_nan() { v += s1 * (v1 - x1); }
                            if !v2.is_nan() { v += s2 * (v2 - x2); }
                            chunk[ri] += f64::from(v.clamp(lo, hi));
                        }
                    }
                    4 => {
                        let f0 = self.lin_feats[off] as usize;
                        let f1 = self.lin_feats[off + 1] as usize;
                        let f2 = self.lin_feats[off + 2] as usize;
                        let f3 = self.lin_feats[off + 3] as usize;
                        let c0 = &x_norm[f0 * n + base_row..f0 * n + base_row + tile_len];
                        let c1 = &x_norm[f1 * n + base_row..f1 * n + base_row + tile_len];
                        let c2 = &x_norm[f2 * n + base_row..f2 * n + base_row + tile_len];
                        let c3 = &x_norm[f3 * n + base_row..f3 * n + base_row + tile_len];
                        let [s0, x0] = self.lin_sl_xb[off];
                        let [s1, x1] = self.lin_sl_xb[off + 1];
                        let [s2, x2] = self.lin_sl_xb[off + 2];
                        let [s3, x3] = self.lin_sl_xb[off + 3];
                        for &r in bucket {
                            let ri = r as usize;
                            let v0 = c0[ri];
                            let v1 = c1[ri];
                            let v2 = c2[ri];
                            let v3 = c3[ri];
                            let mut v = 0.0f32;
                            if !v0.is_nan() { v += s0 * (v0 - x0); }
                            if !v1.is_nan() { v += s1 * (v1 - x1); }
                            if !v2.is_nan() { v += s2 * (v2 - x2); }
                            if !v3.is_nan() { v += s3 * (v3 - x3); }
                            chunk[ri] += f64::from(v.clamp(lo, hi));
                        }
                    }
                    _ => {
                        let mut xcols: [&[f32]; 16] = [&[]; 16];
                        let nf_c = nf.min(16);
                        for k in 0..nf_c {
                            let f = self.lin_feats[off + k] as usize;
                            xcols[k] = &x_norm[f * n + base_row..f * n + base_row + tile_len];
                        }
                        let sl_xb = &self.lin_sl_xb[off..off + nf_c];
                        for &r in bucket {
                            let ri = r as usize;
                            let mut v = 0.0f32;
                            for k in 0..nf_c {
                                let x = xcols[k][ri];
                                if !x.is_nan() {
                                    let [sl, xb] = sl_xb[k];
                                    v += sl * (x - xb);
                                }
                            }
                            chunk[ri] += f64::from(v.clamp(lo, hi));
                        }
                    }
                }
            }
        } else {
            let bins = &d.bins;
            for s in 0..n_lin {
                let start = offsets[s] as usize;
                let end = offsets[s + 1] as usize;
                if start == end {
                    continue;
                }
                let bucket = &order[start..end];
                let meta = metas[s];
                let off = meta.off as usize;
                let nf = meta.nf.min(16) as usize;
                let lo = meta.lo;
                let hi = meta.hi;
                let mut xcols: [&[f32]; 16] = [&[]; 16];
                let mut bcols: [&[u8]; 16] = [&[]; 16];
                for k in 0..nf {
                    let f = self.lin_feats[off + k] as usize;
                    xcols[k] = &x_norm[f * n + base_row..f * n + base_row + tile_len];
                    bcols[k] = &bins[f * n + base_row..f * n + base_row + tile_len];
                }
                let sl_xb = &self.lin_sl_xb[off..off + nf];
                for &r in bucket {
                    let ri = r as usize;
                    let mut v = 0.0f32;
                    for k in 0..nf {
                        if bcols[k][ri] != MISSING_BIN {
                            let [sl, xb] = sl_xb[k];
                            v += sl * (xcols[k][ri] - xb);
                        }
                    }
                    chunk[ri] += f64::from(v.clamp(lo, hi));
                }
            }
        }
    }

    /// Single-pass compaction of `lids` into linear-leaf `(row, slot)` pairs, then hoisted evaluation.
    #[inline(never)]
    fn eval_linear_bucketed(
        &self,
        d: &BinnedData,
        base_row: usize,
        tile_len: usize,
        lin_slot_off: u32,
        lin_meta_off: u32,
        n_lin: usize,
        lids: &[u16],
        chunk: &mut [f64],
    ) {
        let slots = &self.lin_slots[lin_slot_off as usize..];
        let mut lin_rows = [0u16; COMPILED_TILE];
        let mut lin_slots_hit = [0u16; COMPILED_TILE];
        let mut m = 0usize;
        for r in 0..tile_len {
            let sl = slots[lids[r] as usize];
            let hit = usize::from(sl != LIN_SLOT_NONE);
            lin_rows[m] = r as u16;
            lin_slots_hit[m] = sl;
            m += hit;
        }
        if m > 0 {
            self.eval_linear_pairs(
                d, base_row, tile_len, lin_meta_off, n_lin, &lin_rows[..m], &lin_slots_hit[..m], chunk,
            );
        }
    }

    /// Fused depth-6 numeric constant oblivious kernel (`out_dim == 1`): zero intermediate `lids`,
    /// zero bounds checks on `[f32; 64]`, zero stack spills.
    #[inline(always)]
    fn eval_ob6_num_const_1d_core(
        c0: &[u8], s0: u8, t0: u8,
        c1: &[u8], s1: u8, t1: u8,
        c2: &[u8], s2: u8, t2: u8,
        c3: &[u8], s3: u8, t3: u8,
        c4: &[u8], s4: u8, t4: u8,
        c5: &[u8], s5: u8, t5: u8,
        vals: &[f32; 64],
        chunk: &mut [f64],
    ) {
        let len = chunk.len();
        debug_assert!(c0.len() >= len && c1.len() >= len && c2.len() >= len && c3.len() >= len && c4.len() >= len && c5.len() >= len);
        for r in 0..len {
            let b0 = u8::from(c0[r].wrapping_add(s0) > t0);
            let b1 = u8::from(c1[r].wrapping_add(s1) > t1);
            let b2 = u8::from(c2[r].wrapping_add(s2) > t2);
            let b3 = u8::from(c3[r].wrapping_add(s3) > t3);
            let b4 = u8::from(c4[r].wrapping_add(s4) > t4);
            let b5 = u8::from(c5[r].wrapping_add(s5) > t5);
            let lid = (b0 << 5) | (b1 << 4) | (b2 << 3) | (b3 << 2) | (b4 << 1) | b5;
            chunk[r] += f64::from(vals[(lid & 63) as usize]);
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn eval_ob6_num_const_1d_avx2(
        c0: &[u8], s0: u8, t0: u8,
        c1: &[u8], s1: u8, t1: u8,
        c2: &[u8], s2: u8, t2: u8,
        c3: &[u8], s3: u8, t3: u8,
        c4: &[u8], s4: u8, t4: u8,
        c5: &[u8], s5: u8, t5: u8,
        vals: &[f32; 64],
        chunk: &mut [f64],
    ) {
        Self::eval_ob6_num_const_1d_core(
            c0, s0, t0, c1, s1, t1, c2, s2, t2, c3, s3, t3, c4, s4, t4, c5, s5, t5, vals, chunk,
        );
    }

    #[inline(never)]
    fn eval_ob_trees(&self, d: &BinnedData, base_row: usize, tile_len: usize, chunk: &mut [f64]) {
        let bins = &d.bins;
        let n = d.n;
        let od = self.out_dim;
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let has_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        let mut lids = [0u16; COMPILED_TILE];
        let lids_slice = &mut lids[..tile_len];

        for t in &self.ob_trees {
            let lv_start = t.level_off as usize;
            let lvs = &self.ob_levels[lv_start..lv_start + t.depth as usize];
            if t.depth == 6 && !t.has_cats && t.n_lin == 0 && od == 1 {
                let c0 = &bins[lvs[0].feature as usize * n + base_row..lvs[0].feature as usize * n + base_row + tile_len];
                let c1 = &bins[lvs[1].feature as usize * n + base_row..lvs[1].feature as usize * n + base_row + tile_len];
                let c2 = &bins[lvs[2].feature as usize * n + base_row..lvs[2].feature as usize * n + base_row + tile_len];
                let c3 = &bins[lvs[3].feature as usize * n + base_row..lvs[3].feature as usize * n + base_row + tile_len];
                let c4 = &bins[lvs[4].feature as usize * n + base_row..lvs[4].feature as usize * n + base_row + tile_len];
                let c5 = &bins[lvs[5].feature as usize * n + base_row..lvs[5].feature as usize * n + base_row + tile_len];
                let vals: &[f32; 64] = self.leaf_vals[t.leaf_off as usize..t.leaf_off as usize + 64]
                    .try_into()
                    .unwrap();
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                if has_avx2 {
                    unsafe {
                        Self::eval_ob6_num_const_1d_avx2(
                            c0, lvs[0].missing_shift, lvs[0].bin_shifted,
                            c1, lvs[1].missing_shift, lvs[1].bin_shifted,
                            c2, lvs[2].missing_shift, lvs[2].bin_shifted,
                            c3, lvs[3].missing_shift, lvs[3].bin_shifted,
                            c4, lvs[4].missing_shift, lvs[4].bin_shifted,
                            c5, lvs[5].missing_shift, lvs[5].bin_shifted,
                            vals,
                            &mut chunk[..tile_len],
                        );
                    }
                    continue;
                }
                Self::eval_ob6_num_const_1d_core(
                    c0, lvs[0].missing_shift, lvs[0].bin_shifted,
                    c1, lvs[1].missing_shift, lvs[1].bin_shifted,
                    c2, lvs[2].missing_shift, lvs[2].bin_shifted,
                    c3, lvs[3].missing_shift, lvs[3].bin_shifted,
                    c4, lvs[4].missing_shift, lvs[4].bin_shifted,
                    c5, lvs[5].missing_shift, lvs[5].bin_shifted,
                    vals,
                    &mut chunk[..tile_len],
                );
                continue;
            }

            if t.depth == 6 && !t.has_cats {
                let c0 = &bins[lvs[0].feature as usize * n + base_row..lvs[0].feature as usize * n + base_row + tile_len];
                let c1 = &bins[lvs[1].feature as usize * n + base_row..lvs[1].feature as usize * n + base_row + tile_len];
                let c2 = &bins[lvs[2].feature as usize * n + base_row..lvs[2].feature as usize * n + base_row + tile_len];
                let c3 = &bins[lvs[3].feature as usize * n + base_row..lvs[3].feature as usize * n + base_row + tile_len];
                let c4 = &bins[lvs[4].feature as usize * n + base_row..lvs[4].feature as usize * n + base_row + tile_len];
                let c5 = &bins[lvs[5].feature as usize * n + base_row..lvs[5].feature as usize * n + base_row + tile_len];
                let (s0, t0) = (lvs[0].missing_shift, lvs[0].bin_shifted);
                let (s1, t1) = (lvs[1].missing_shift, lvs[1].bin_shifted);
                let (s2, t2) = (lvs[2].missing_shift, lvs[2].bin_shifted);
                let (s3, t3) = (lvs[3].missing_shift, lvs[3].bin_shifted);
                let (s4, t4) = (lvs[4].missing_shift, lvs[4].bin_shifted);
                let (s5, t5) = (lvs[5].missing_shift, lvs[5].bin_shifted);
                if od == 1 {
                    let vals: &[f32; 64] = self.leaf_vals[t.leaf_off as usize..t.leaf_off as usize + 64]
                        .try_into()
                        .unwrap();
                    let lmask = t.lin_mask;
                    let slots = &self.lin_slots[t.lin_slot_off as usize..];
                    let mut lin_rows = [0u16; COMPILED_TILE];
                    let mut lin_hits = [0u16; COMPILED_TILE];
                    let mut m = 0usize;
                    for r in 0..tile_len {
                        let b0 = u8::from(c0[r].wrapping_add(s0) > t0);
                        let b1 = u8::from(c1[r].wrapping_add(s1) > t1);
                        let b2 = u8::from(c2[r].wrapping_add(s2) > t2);
                        let b3 = u8::from(c3[r].wrapping_add(s3) > t3);
                        let b4 = u8::from(c4[r].wrapping_add(s4) > t4);
                        let b5 = u8::from(c5[r].wrapping_add(s5) > t5);
                        let lid = ((b0 << 5) | (b1 << 4) | (b2 << 3) | (b3 << 2) | (b4 << 1) | b5) & 63;
                        chunk[r] += f64::from(vals[lid as usize]);
                        let hit = ((lmask >> lid) & 1) as usize;
                        lin_rows[m] = r as u16;
                        lin_hits[m] = lid as u16;
                        m += hit;
                    }
                    if m > 0 {
                        for k in 0..m {
                            lin_hits[k] = slots[lin_hits[k] as usize];
                        }
                        self.eval_linear_pairs(
                            d, base_row, tile_len, t.lin_meta_off, t.n_lin as usize, &lin_rows[..m], &lin_hits[..m], chunk,
                        );
                    }
                } else {
                    let vals = &self.leaf_vals[t.leaf_off as usize..];
                    for r in 0..tile_len {
                        let b0 = u8::from(c0[r].wrapping_add(s0) > t0);
                        let b1 = u8::from(c1[r].wrapping_add(s1) > t1);
                        let b2 = u8::from(c2[r].wrapping_add(s2) > t2);
                        let b3 = u8::from(c3[r].wrapping_add(s3) > t3);
                        let b4 = u8::from(c4[r].wrapping_add(s4) > t4);
                        let b5 = u8::from(c5[r].wrapping_add(s5) > t5);
                        let lid = (((b0 << 5) | (b1 << 4) | (b2 << 3) | (b3 << 2) | (b4 << 1) | b5) & 63) as usize;
                        let src = &vals[lid * od..(lid + 1) * od];
                        let dst = &mut chunk[r * od..(r + 1) * od];
                        for b in 0..od {
                            dst[b] += f64::from(src[b]);
                        }
                    }
                }
                continue;
            }

            let mut lids8 = [0u8; COMPILED_TILE];
            let l8 = &mut lids8[..tile_len];
            for lv in lvs {
                let col = &bins[lv.feature as usize * n + base_row..lv.feature as usize * n + base_row + tile_len];
                if lv.missing_shift >= 2 {
                    let mask = &self.cat_masks[lv.cat_mask_idx as usize];
                    for r in 0..tile_len {
                        let go_right = u8::from(!cat_mask_bit(mask, col[r]));
                        l8[r] = (l8[r] << 1) | go_right;
                    }
                } else {
                    let shift = lv.missing_shift;
                    let thresh = lv.bin_shifted;
                    for r in 0..tile_len {
                        let go_right = u8::from(col[r].wrapping_add(shift) > thresh);
                        l8[r] = (l8[r] << 1) | go_right;
                    }
                }
            }
            let vals = &self.leaf_vals[t.leaf_off as usize..];
            if od == 1 {
                if t.n_lin > 0 && t.depth <= 6 {
                    let lmask = t.lin_mask;
                    let slots = &self.lin_slots[t.lin_slot_off as usize..];
                    let mut lin_rows = [0u16; COMPILED_TILE];
                    let mut lin_hits = [0u16; COMPILED_TILE];
                    let mut m = 0usize;
                    for r in 0..tile_len {
                        let lid = l8[r];
                        chunk[r] += f64::from(vals[lid as usize]);
                        let hit = ((lmask >> lid) & 1) as usize;
                        lin_rows[m] = r as u16;
                        lin_hits[m] = lid as u16;
                        m += hit;
                    }
                    if m > 0 {
                        for k in 0..m {
                            lin_hits[k] = slots[lin_hits[k] as usize];
                        }
                        self.eval_linear_pairs(
                            d, base_row, tile_len, t.lin_meta_off, t.n_lin as usize, &lin_rows[..m], &lin_hits[..m], chunk,
                        );
                    }
                } else {
                    for r in 0..tile_len {
                        chunk[r] += f64::from(vals[l8[r] as usize]);
                    }
                    if t.n_lin > 0 {
                        for r in 0..tile_len {
                            lids_slice[r] = l8[r] as u16;
                        }
                        self.eval_linear_bucketed(
                            d, base_row, tile_len, t.lin_slot_off, t.lin_meta_off, t.n_lin as usize, lids_slice, chunk,
                        );
                    }
                }
            } else {
                for r in 0..tile_len {
                    let base_v = l8[r] as usize * od;
                    let src = &vals[base_v..base_v + od];
                    let dst = &mut chunk[r * od..(r + 1) * od];
                    for b in 0..od {
                        dst[b] += f64::from(src[b]);
                    }
                }
            }
        }
    }

    /// Pack `[base_row..base_row + tile_len]` from column-major `d.bins` into row-major `[tile_len][k]`
    /// so every LeafWise hop reads `row[feat]` from one L1 cache line with zero `f * n` multiplies.
    #[inline(never)]
    fn pack_tile_row_major(d: &BinnedData, base_row: usize, tile_len: usize) -> Vec<u8> {
        let k = d.k;
        let n = d.n;
        let mut rm = vec![0u8; tile_len * k];
        for f in 0..k {
            let col = &d.bins[f * n + base_row..f * n + base_row + tile_len];
            for r in 0..tile_len {
                rm[r * k + f] = col[r];
            }
        }
        rm
    }

    /// Spill-free 4-row lockstep constant LeafWise kernel (`out_dim == 1`, row-major bins, zero `lids` buffer).
    #[inline(never)]
    fn eval_lw_const_1d(&self, rm: &[u8], k: usize, tile_len: usize, chunk: &mut [f64]) {
        for t in &self.lw_trees {
            if t.n_lin != 0 {
                continue;
            }
            let vals = &self.leaf_vals[t.leaf_off as usize..];
            if t.n_nodes == 0 {
                let v = f64::from(vals[0]);
                for c in &mut chunk[..tile_len] {
                    *c += v;
                }
                continue;
            }
            if !t.has_cats {
                let nodes = &self.lw_nodes[t.node_off as usize..t.node_off as usize + t.n_nodes as usize];
                let mut r = 0usize;
                while r + 4 <= tile_len {
                    let row0 = &rm[r * k..(r + 1) * k];
                    let row1 = &rm[(r + 1) * k..(r + 2) * k];
                    let row2 = &rm[(r + 2) * k..(r + 3) * k];
                    let row3 = &rm[(r + 3) * k..(r + 4) * k];
                    let (mut n0, mut n1, mut n2, mut n3) = (0usize, 0usize, 0usize, 0usize);
                    while ((n0 | n1 | n2 | n3) & (LW_LEAF_BIT as usize)) == 0 {
                        let d0 = nodes[n0];
                        let d1 = nodes[n1];
                        let d2 = nodes[n2];
                        let d3 = nodes[n3];
                        n0 = d0.next_idx(row0[d0.feature as usize]);
                        n1 = d1.next_idx(row1[d1.feature as usize]);
                        n2 = d2.next_idx(row2[d2.feature as usize]);
                        n3 = d3.next_idx(row3[d3.feature as usize]);
                    }
                    while n0 < LW_LEAF_BIT as usize {
                        let nd = nodes[n0];
                        n0 = nd.next_idx(row0[nd.feature as usize]);
                    }
                    while n1 < LW_LEAF_BIT as usize {
                        let nd = nodes[n1];
                        n1 = nd.next_idx(row1[nd.feature as usize]);
                    }
                    while n2 < LW_LEAF_BIT as usize {
                        let nd = nodes[n2];
                        n2 = nd.next_idx(row2[nd.feature as usize]);
                    }
                    while n3 < LW_LEAF_BIT as usize {
                        let nd = nodes[n3];
                        n3 = nd.next_idx(row3[nd.feature as usize]);
                    }
                    chunk[r] += f64::from(vals[n0 & 0x7FFF]);
                    chunk[r + 1] += f64::from(vals[n1 & 0x7FFF]);
                    chunk[r + 2] += f64::from(vals[n2 & 0x7FFF]);
                    chunk[r + 3] += f64::from(vals[n3 & 0x7FFF]);
                    r += 4;
                }
                while r < tile_len {
                    let row = &rm[r * k..(r + 1) * k];
                    let mut idx = 0usize;
                    while idx < LW_LEAF_BIT as usize {
                        let nd = nodes[idx];
                        idx = nd.next_idx(row[nd.feature as usize]);
                    }
                    chunk[r] += f64::from(vals[idx & 0x7FFF]);
                    r += 1;
                }
            } else {
                let nodes = &self.lw_cat_nodes[t.node_off as usize..t.node_off as usize + t.n_nodes as usize];
                let mut r = 0usize;
                while r + 4 <= tile_len {
                    let row0 = &rm[r * k..(r + 1) * k];
                    let row1 = &rm[(r + 1) * k..(r + 2) * k];
                    let row2 = &rm[(r + 2) * k..(r + 3) * k];
                    let row3 = &rm[(r + 3) * k..(r + 4) * k];
                    let (mut n0, mut n1, mut n2, mut n3) = (0usize, 0usize, 0usize, 0usize);
                    while ((n0 | n1 | n2 | n3) & (LW_LEAF_BIT as usize)) == 0 {
                        let d0 = &nodes[n0];
                        let d1 = &nodes[n1];
                        let d2 = &nodes[n2];
                        let d3 = &nodes[n3];
                        n0 = d0.next_idx(row0[d0.feature as usize]);
                        n1 = d1.next_idx(row1[d1.feature as usize]);
                        n2 = d2.next_idx(row2[d2.feature as usize]);
                        n3 = d3.next_idx(row3[d3.feature as usize]);
                    }
                    while n0 < LW_LEAF_BIT as usize {
                        let nd = &nodes[n0];
                        n0 = nd.next_idx(row0[nd.feature as usize]);
                    }
                    while n1 < LW_LEAF_BIT as usize {
                        let nd = &nodes[n1];
                        n1 = nd.next_idx(row1[nd.feature as usize]);
                    }
                    while n2 < LW_LEAF_BIT as usize {
                        let nd = &nodes[n2];
                        n2 = nd.next_idx(row2[nd.feature as usize]);
                    }
                    while n3 < LW_LEAF_BIT as usize {
                        let nd = &nodes[n3];
                        n3 = nd.next_idx(row3[nd.feature as usize]);
                    }
                    chunk[r] += f64::from(vals[n0 & 0x7FFF]);
                    chunk[r + 1] += f64::from(vals[n1 & 0x7FFF]);
                    chunk[r + 2] += f64::from(vals[n2 & 0x7FFF]);
                    chunk[r + 3] += f64::from(vals[n3 & 0x7FFF]);
                    r += 4;
                }
                while r < tile_len {
                    let row = &rm[r * k..(r + 1) * k];
                    let mut idx = 0usize;
                    while idx < LW_LEAF_BIT as usize {
                        let nd = &nodes[idx];
                        idx = nd.next_idx(row[nd.feature as usize]);
                    }
                    chunk[r] += f64::from(vals[idx & 0x7FFF]);
                    r += 1;
                }
            }
        }
    }

    /// Spill-free LeafWise kernel for linear trees (`n_lin > 0`) and multi-output constant trees (row-major bins).
    #[inline(never)]
    fn eval_lw_other(&self, d: &BinnedData, rm: &[u8], k: usize, base_row: usize, tile_len: usize, chunk: &mut [f64]) {
        let od = self.out_dim;
        let mut lids = [0u16; COMPILED_TILE];
        let lids_slice = &mut lids[..tile_len];

        for t in &self.lw_trees {
            if od == 1 && t.n_lin == 0 {
                continue;
            }
            if t.n_nodes == 0 {
                lids_slice.fill(0);
            } else if !t.has_cats {
                let nodes = &self.lw_nodes[t.node_off as usize..t.node_off as usize + t.n_nodes as usize];
                let mut r = 0usize;
                while r + 4 <= tile_len {
                    let row0 = &rm[r * k..(r + 1) * k];
                    let row1 = &rm[(r + 1) * k..(r + 2) * k];
                    let row2 = &rm[(r + 2) * k..(r + 3) * k];
                    let row3 = &rm[(r + 3) * k..(r + 4) * k];
                    let (mut n0, mut n1, mut n2, mut n3) = (0usize, 0usize, 0usize, 0usize);
                    while ((n0 | n1 | n2 | n3) & (LW_LEAF_BIT as usize)) == 0 {
                        let d0 = nodes[n0];
                        let d1 = nodes[n1];
                        let d2 = nodes[n2];
                        let d3 = nodes[n3];
                        n0 = d0.next_idx(row0[d0.feature as usize]);
                        n1 = d1.next_idx(row1[d1.feature as usize]);
                        n2 = d2.next_idx(row2[d2.feature as usize]);
                        n3 = d3.next_idx(row3[d3.feature as usize]);
                    }
                    while n0 < LW_LEAF_BIT as usize {
                        let nd = nodes[n0];
                        n0 = nd.next_idx(row0[nd.feature as usize]);
                    }
                    while n1 < LW_LEAF_BIT as usize {
                        let nd = nodes[n1];
                        n1 = nd.next_idx(row1[nd.feature as usize]);
                    }
                    while n2 < LW_LEAF_BIT as usize {
                        let nd = nodes[n2];
                        n2 = nd.next_idx(row2[nd.feature as usize]);
                    }
                    while n3 < LW_LEAF_BIT as usize {
                        let nd = nodes[n3];
                        n3 = nd.next_idx(row3[nd.feature as usize]);
                    }
                    lids_slice[r] = (n0 & 0x7FFF) as u16;
                    lids_slice[r + 1] = (n1 & 0x7FFF) as u16;
                    lids_slice[r + 2] = (n2 & 0x7FFF) as u16;
                    lids_slice[r + 3] = (n3 & 0x7FFF) as u16;
                    r += 4;
                }
                while r < tile_len {
                    let row = &rm[r * k..(r + 1) * k];
                    let mut idx = 0usize;
                    while idx < LW_LEAF_BIT as usize {
                        let nd = nodes[idx];
                        idx = nd.next_idx(row[nd.feature as usize]);
                    }
                    lids_slice[r] = (idx & 0x7FFF) as u16;
                    r += 1;
                }
            } else {
                let nodes = &self.lw_cat_nodes[t.node_off as usize..t.node_off as usize + t.n_nodes as usize];
                let mut r = 0usize;
                while r + 4 <= tile_len {
                    let row0 = &rm[r * k..(r + 1) * k];
                    let row1 = &rm[(r + 1) * k..(r + 2) * k];
                    let row2 = &rm[(r + 2) * k..(r + 3) * k];
                    let row3 = &rm[(r + 3) * k..(r + 4) * k];
                    let (mut n0, mut n1, mut n2, mut n3) = (0usize, 0usize, 0usize, 0usize);
                    while ((n0 | n1 | n2 | n3) & (LW_LEAF_BIT as usize)) == 0 {
                        let d0 = &nodes[n0];
                        let d1 = &nodes[n1];
                        let d2 = &nodes[n2];
                        let d3 = &nodes[n3];
                        n0 = d0.next_idx(row0[d0.feature as usize]);
                        n1 = d1.next_idx(row1[d1.feature as usize]);
                        n2 = d2.next_idx(row2[d2.feature as usize]);
                        n3 = d3.next_idx(row3[d3.feature as usize]);
                    }
                    while n0 < LW_LEAF_BIT as usize {
                        let nd = &nodes[n0];
                        n0 = nd.next_idx(row0[nd.feature as usize]);
                    }
                    while n1 < LW_LEAF_BIT as usize {
                        let nd = &nodes[n1];
                        n1 = nd.next_idx(row1[nd.feature as usize]);
                    }
                    while n2 < LW_LEAF_BIT as usize {
                        let nd = &nodes[n2];
                        n2 = nd.next_idx(row2[nd.feature as usize]);
                    }
                    while n3 < LW_LEAF_BIT as usize {
                        let nd = &nodes[n3];
                        n3 = nd.next_idx(row3[nd.feature as usize]);
                    }
                    lids_slice[r] = (n0 & 0x7FFF) as u16;
                    lids_slice[r + 1] = (n1 & 0x7FFF) as u16;
                    lids_slice[r + 2] = (n2 & 0x7FFF) as u16;
                    lids_slice[r + 3] = (n3 & 0x7FFF) as u16;
                    r += 4;
                }
                while r < tile_len {
                    let row = &rm[r * k..(r + 1) * k];
                    let mut idx = 0usize;
                    while idx < LW_LEAF_BIT as usize {
                        let nd = &nodes[idx];
                        idx = nd.next_idx(row[nd.feature as usize]);
                    }
                    lids_slice[r] = (idx & 0x7FFF) as u16;
                    r += 1;
                }
            }

            let vals = &self.leaf_vals[t.leaf_off as usize..];
            if od == 1 {
                for r in 0..tile_len {
                    chunk[r] += f64::from(vals[lids_slice[r] as usize]);
                }
                if t.n_lin > 0 {
                    self.eval_linear_bucketed(
                        d, base_row, tile_len, t.lin_slot_off, t.lin_meta_off, t.n_lin as usize, lids_slice, chunk,
                    );
                }
            } else {
                for r in 0..tile_len {
                    let base_v = lids_slice[r] as usize * od;
                    let src = &vals[base_v..base_v + od];
                    let dst = &mut chunk[r * od..(r + 1) * od];
                    for b in 0..od {
                        dst[b] += f64::from(src[b]);
                    }
                }
            }
        }
    }

    fn eval_tile(&self, d: &BinnedData, base_row: usize, tile_len: usize, chunk: &mut [f64]) {
        debug_assert!(tile_len <= COMPILED_TILE);
        if !self.ob_trees.is_empty() {
            self.eval_ob_trees(d, base_row, tile_len, chunk);
        }
        if !self.lw_trees.is_empty() {
            let rm = Self::pack_tile_row_major(d, base_row, tile_len);
            if self.out_dim == 1 && self.lw_trees.iter().any(|t| t.n_lin == 0) {
                self.eval_lw_const_1d(&rm, d.k, tile_len, chunk);
            }
            if self.out_dim > 1 || self.lw_trees.iter().any(|t| t.n_lin > 0) {
                self.eval_lw_other(d, &rm, d.k, base_row, tile_len, chunk);
            }
        }
    }
}

impl CompiledModel {
    fn try_compile(trees: &[VectorTree], out_dim: usize) -> Option<Self> {
        if trees.is_empty() {
            return Some(Self {
                out_dim,
                n_trees: 0,
                kind: CompiledKind::Single(CompiledFlat::empty(out_dim)),
            });
        }
        if matches!(trees[0], VectorTree::PerOutput(_)) {
            let mut flats: Vec<CompiledFlat> = (0..out_dim).map(|_| CompiledFlat::empty(1)).collect();
            for t in trees {
                let VectorTree::PerOutput(sub) = t else {
                    return None;
                };
                if sub.len() != out_dim {
                    return None;
                }
                for (c, st) in sub.iter().enumerate() {
                    flats[c].push_tree(st, 1)?;
                }
            }
            return Some(Self {
                out_dim,
                n_trees: trees.len(),
                kind: CompiledKind::PerOutput(flats),
            });
        }
        let mut flat = CompiledFlat::empty(out_dim);
        for t in trees {
            flat.push_tree(t, out_dim)?;
        }
        Some(Self {
            out_dim,
            n_trees: trees.len(),
            kind: CompiledKind::Single(flat),
        })
    }

    fn predict_raw_tile(
        &self,
        d: &BinnedData,
        base: &[f64],
        base_row: usize,
        tile_len: usize,
        out: &mut [f64],
    ) {
        let od = self.out_dim;
        let mut off = 0usize;
        while off < tile_len {
            let len = (tile_len - off).min(COMPILED_TILE);
            let chunk = &mut out[off * od..(off + len) * od];
            match &self.kind {
                CompiledKind::Single(flat) => {
                    if od == 1 {
                        chunk.fill(base[0]);
                    } else {
                        for slot in chunk.chunks_exact_mut(od) {
                            slot.copy_from_slice(base);
                        }
                    }
                    flat.eval_tile(d, base_row + off, len, chunk);
                }
                CompiledKind::PerOutput(flats) => {
                    let mut tmp = [0.0f64; COMPILED_TILE];
                    for (c, flat) in flats.iter().enumerate() {
                        let acc = &mut tmp[..len];
                        acc.fill(base[c]);
                        flat.eval_tile(d, base_row + off, len, acc);
                        for r in 0..len {
                            chunk[r * od + c] = acc[r];
                        }
                    }
                }
            }
            off += len;
        }
    }
}

/// Fitted ensemble of vector-leaf trees.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Model {
    #[cfg_attr(
        feature = "serde",
        serde(
            default = "crate::default_format_version",
            with = "crate::serde_util::format_version"
        )
    )]
    pub format_version: u32,
    pub loss: Loss,
    pub base: Vec<f64>,
    pub trees: Vec<VectorTree>,
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_util::f64_nonfinite"))]
    pub best_val_loss: f64,
    /// Per-round validation loss curve `[L(0), L(1), ..., L(best_round)]` recorded during fit
    /// when a validation set is provided (not serialized).
    #[cfg_attr(feature = "serde", serde(skip))]
    pub val_loss_curve: Vec<f64>,
    #[cfg_attr(feature = "serde", serde(skip))]
    compiled: Option<CompiledModel>,
}

#[cfg(feature = "serde")]
impl Model {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }

    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        let mut m: Self = serde_json::from_str(json)?;
        m.compile_in_place();
        Ok(m)
    }
}

impl Model {
    /// Build or refresh the internal flat compiled inference representation.
    pub fn compile_in_place(&mut self) {
        self.compiled = CompiledModel::try_compile(&self.trees, self.loss.n_outputs());
    }

    /// Compiled representation footprint in bytes (0 if uncompiled fallback).
    pub fn compiled_ram_bytes(&self) -> usize {
        match &self.compiled {
            Some(c) => match &c.kind {
                CompiledKind::Single(f) => f.ram_bytes(),
                CompiledKind::PerOutput(fs) => fs.iter().map(CompiledFlat::ram_bytes).sum(),
            },
            None => 0,
        }
    }

    /// Total tree nodes/leaves across all boosted trees in this model.
    pub fn total_nodes(&self) -> usize {
        fn count_t(t: &VectorTree) -> usize {
            match t {
                VectorTree::Oblivious { leaves, .. } => leaves.len(),
                VectorTree::LeafWise { nodes, .. } => nodes.len(),
                VectorTree::PerOutput(sub) => sub.iter().map(count_t).sum(),
            }
        }
        self.trees.iter().map(count_t).sum()
    }

    /// Deterministic structural per-row predict cost estimate derived from the compiled
    /// representation (or legacy fallback when uncompiled, e.g. multi-output linear trees).
    pub(crate) fn compiled_predict_cost(&self) -> f64 {
        if let Some(ref c) = self.compiled {
            return match &c.kind {
                CompiledKind::Single(flat) => flat.predict_cost(),
                CompiledKind::PerOutput(flats) => flats.iter().map(CompiledFlat::predict_cost).sum(),
            };
        }
        // Legacy VectorTree fallback (uncompiled, e.g. 11-output linear ord12_gpd).
        let od = self.loss.n_outputs().max(1) as f64;
        let mut cost = 0.0f64;
        for t in &self.trees {
            match t {
                VectorTree::Oblivious { feature, .. } => {
                    cost += 6.0 * (feature.len().max(1) as f64) * od;
                }
                VectorTree::LeafWise { nodes, .. } => {
                    let d = ((nodes.len() as f64) + 1.0).log2().max(1.0);
                    cost += 6.5 * d * od;
                }
                VectorTree::PerOutput(sub) => {
                    for st in sub {
                        let d = match st {
                            VectorTree::Oblivious { feature, .. } => feature.len().max(1) as f64,
                            VectorTree::LeafWise { nodes, .. } => ((nodes.len() as f64) + 1.0).log2().max(1.0),
                            VectorTree::PerOutput(_) => 4.0,
                        };
                        cost += 6.5 * d;
                    }
                }
            }
        }
        cost
    }

    /// Record feature indices referenced by any split (`used_mask`) or linear leaf (`lin_mask`).
    pub(crate) fn collect_feature_masks(&self, used_mask: &mut [bool], lin_mask: &mut [bool]) {
        fn scan_tree(t: &VectorTree, used_mask: &mut [bool], lin_mask: &mut [bool]) {
            match t {
                VectorTree::LeafWise { nodes, leaves, .. } => {
                    for nd in nodes {
                        if nd.left != LEAF_SENTINEL {
                            let f = nd.feature as usize;
                            if f < used_mask.len() {
                                used_mask[f] = true;
                            }
                        }
                    }
                    leaves.collect_lin_features(used_mask, lin_mask);
                }
                VectorTree::Oblivious { feature, leaves, .. } => {
                    for &f in feature {
                        if f < used_mask.len() {
                            used_mask[f] = true;
                        }
                    }
                    leaves.collect_lin_features(used_mask, lin_mask);
                }
                VectorTree::PerOutput(sub) => {
                    for st in sub {
                        scan_tree(st, used_mask, lin_mask);
                    }
                }
            }
        }
        for t in &self.trees {
            scan_tree(t, used_mask, lin_mask);
        }
    }

    pub fn predict_raw(&self, d: &BinnedData) -> Vec<f64> {
        let out_dim = self.loss.n_outputs();
        let mut raw = vec![0.0; d.n * out_dim];
        if d.n == 0 {
            return raw;
        }
        let n_threads = rayon::current_num_threads().max(1);
        let use_par = n_threads > 1 && d.n >= 256 && d.n * self.trees.len() >= 16_384;
        if use_par {
            let max_tile = if self.compiled.is_some() { COMPILED_TILE } else { PRED_TILE };
            let tile_rows = (d.n / (n_threads * 4)).clamp(128, max_tile);
            raw.par_chunks_mut(tile_rows * out_dim)
                .enumerate()
                .for_each(|(ti, chunk)| {
                    let len = chunk.len() / out_dim;
                    self.predict_raw_tile(d, ti * tile_rows, len, chunk);
                });
        } else {
            self.predict_raw_tile(d, 0, d.n, &mut raw);
        }
        raw
    }

    /// Sequential raw-margin evaluation for rows `base_row..base_row + tile_len` into `out`
    /// (`out.len() == tile_len * out_dim`), never spawning Rayon.
    pub fn predict_raw_tile(&self, d: &BinnedData, base_row: usize, tile_len: usize, out: &mut [f64]) {
        let out_dim = self.loss.n_outputs();
        debug_assert_eq!(out.len(), tile_len * out_dim);
        if tile_len == 0 {
            return;
        }
        if let Some(ref cm) = self.compiled {
            if cm.n_trees == self.trees.len() && cm.out_dim == out_dim {
                cm.predict_raw_tile(d, &self.base, base_row, tile_len, out);
                return;
            }
        }
        self.predict_raw_tile_legacy(d, base_row, tile_len, out);
    }

    /// Legacy uncompiled raw-margin evaluation (used as fallback and parity reference).
    pub(crate) fn predict_raw_tile_legacy(
        &self,
        d: &BinnedData,
        base_row: usize,
        tile_len: usize,
        out: &mut [f64],
    ) {
        let out_dim = self.loss.n_outputs();
        debug_assert_eq!(out.len(), tile_len * out_dim);
        if tile_len == 0 {
            return;
        }
        let mut off = 0usize;
        while off < tile_len {
            let len = (tile_len - off).min(PRED_TILE);
            let chunk = &mut out[off * out_dim..(off + len) * out_dim];
            if out_dim == 1 {
                chunk.fill(self.base[0]);
            } else {
                for slot in chunk.chunks_exact_mut(out_dim) {
                    slot.copy_from_slice(&self.base);
                }
            }
            for t in &self.trees {
                t.add_tile(d, base_row + off, out_dim, chunk);
            }
            off += len;
        }
    }

    pub fn predict(&self, d: &BinnedData) -> Vec<f64> {
        let raw = self.predict_raw(d);
        self.loss.expected_values(&raw)
    }

    /// Predict class or bin probabilities (`[n * n_classes]`, row-major) for classification or
    /// distributional models. Returns `None` for scalar regression losses.
    pub fn predict_proba(&self, d: &BinnedData) -> Option<(Vec<f64>, usize)> {
        let raw = self.predict_raw(d);
        self.loss.bin_probs(&raw)
    }
}

/// Exact ROC-AUC via rank-averaged Mann-Whitney U (`y_true > 0.5` is positive).
pub fn roc_auc(y_true: &[f64], scores: &[f64]) -> f64 {
    assert_eq!(y_true.len(), scores.len());
    let n = y_true.len();
    let mut pairs: Vec<(f64, bool)> = scores
        .iter()
        .zip(y_true.iter())
        .map(|(&s, &y)| (if s.is_finite() { s } else { f64::NEG_INFINITY }, y > 0.5))
        .collect();
    let n_pos = pairs.iter().filter(|p| p.1).count();
    let n_neg = n - n_pos;
    if n_pos == 0 || n_neg == 0 {
        return 0.5;
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut rank_sum_pos = 0.0f64;
    let mut i = 0usize;
    while i < n {
        let v = pairs[i].0;
        let mut j = i + 1;
        while j < n && pairs[j].0 == v {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + 1) as f64 + j as f64);
        for item in &pairs[i..j] {
            if item.1 {
                rank_sum_pos += avg_rank;
            }
        }
        i = j;
    }
    let np = n_pos as f64;
    let nn = n_neg as f64;
    (rank_sum_pos - 0.5 * np * (np + 1.0)) / (np * nn)
}

/// Binary cross-entropy log-loss given positive-class probabilities `probs`.
pub fn binary_log_loss(y_true: &[f64], probs: &[f64]) -> f64 {
    assert_eq!(y_true.len(), probs.len());
    let n = y_true.len().max(1) as f64;
    let mut sum = 0.0;
    for (&y, &p) in y_true.iter().zip(probs.iter()) {
        let pc = p.clamp(1e-15, 1.0 - 1e-15);
        sum -= if y > 0.5 { pc.ln() } else { (1.0 - pc).ln() };
    }
    sum / n
}

/// Multiclass cross-entropy log-loss given row-major class probabilities `[n * n_classes]`.
pub fn multiclass_log_loss(y_true: &[f64], probs: &[f64], n_classes: usize) -> f64 {
    assert_eq!(probs.len(), y_true.len() * n_classes);
    let n = y_true.len().max(1) as f64;
    let mut sum = 0.0;
    for (i, &y) in y_true.iter().enumerate() {
        let cls = (y.round() as isize).clamp(0, (n_classes - 1) as isize) as usize;
        let p = probs[i * n_classes + cls].clamp(1e-15, 1.0);
        sum -= p.ln();
    }
    sum / n
}

/// 16-byte aligned scalar histogram bin (`[Bin1; 256]` = 4 KB per feature, slot 255 = `MISSING_BIN`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
struct Bin1 {
    g: f32,
    h: f32,
    cnt: u32,
    _pad: u32,
}

/// 8-byte aligned constant-Hessian scalar bin (`[Bin1Const; 256]` = 2 KB per feature, `h == cnt as f32`).
#[repr(C, align(8))]
#[derive(Clone, Copy, Default)]
struct Bin1Const {
    g: f32,
    cnt: u32,
}

enum HistBins {
    /// `out_dim == 1` with unit constant Hessian (`L2`, unweighted): `[n_feats_cap][256]` (2 KB/feat).
    ScalarConst(Vec<[Bin1Const; 256]>),
    /// `out_dim == 1` with general per-row Hessian: `[n_feats_cap][256]` (4 KB/feat).
    Scalar(Vec<[Bin1; 256]>),
    /// `out_dim > 1`: bin-major interleaved `[feat][bin][g_0..g_dim, h_0..h_dim]` + separate `cnt`.
    Vector {
        gh: Vec<f32>,
        cnt: Vec<[u32; 256]>,
        dim: usize,
    },
}

/// Reusable fixed-256-slot histogram for one node across all active features.
struct NodeHist {
    bins: HistBins,
    tot_g: Vec<f64>,
    tot_h: Vec<f64>,
    tot_cnt: usize,
}

impl NodeHist {
    fn new(n_feats_cap: usize, out_dim: usize, dim: usize, const_hess: bool) -> Self {
        let bins = if out_dim == 1 && const_hess {
            HistBins::ScalarConst(vec![[Bin1Const::default(); 256]; n_feats_cap])
        } else if out_dim == 1 {
            HistBins::Scalar(vec![[Bin1::default(); 256]; n_feats_cap])
        } else {
            let stride = 2 * dim;
            HistBins::Vector {
                gh: vec![0.0f32; n_feats_cap * 256 * stride],
                cnt: vec![[0u32; 256]; n_feats_cap],
                dim,
            }
        };
        Self { bins, tot_g: vec![0.0; out_dim], tot_h: vec![0.0; out_dim], tot_cnt: 0 }
    }

    /// In-place histogram subtraction (`self -= child`), reusing the parent slot for the larger child.
    /// Touches only each active feature's populated bins `0..n_bins[j]` plus `MISSING_BIN` (255).
    fn sub_assign(&mut self, child: &NodeHist, active_feats: &[usize], n_bins: &[usize]) {
        let n_active = active_feats.len();
        match (&mut self.bins, &child.bins) {
            (HistBins::ScalarConst(pb), HistBins::ScalarConst(cb)) => {
                for (fi, &j) in active_feats.iter().enumerate() {
                    let nb = n_bins[j];
                    if nb <= 1 {
                        continue;
                    }
                    let nb_c = nb.min(255);
                    let pf = &mut pb[fi];
                    let cf = &cb[fi];
                    for b in 0..nb_c {
                        pf[b].g -= cf[b].g;
                        pf[b].cnt -= cf[b].cnt;
                    }
                    pf[255].g -= cf[255].g;
                    pf[255].cnt -= cf[255].cnt;
                }
            }
            (HistBins::Scalar(pb), HistBins::Scalar(cb)) => {
                for (fi, &j) in active_feats.iter().enumerate() {
                    let nb = n_bins[j];
                    if nb <= 1 {
                        continue;
                    }
                    let nb_c = nb.min(255);
                    let pf = &mut pb[fi];
                    let cf = &cb[fi];
                    for b in 0..nb_c {
                        pf[b].g -= cf[b].g;
                        pf[b].h -= cf[b].h;
                        pf[b].cnt -= cf[b].cnt;
                    }
                    pf[255].g -= cf[255].g;
                    pf[255].h -= cf[255].h;
                    pf[255].cnt -= cf[255].cnt;
                }
            }
            (
                HistBins::Vector { gh: pgh, cnt: pc, dim },
                HistBins::Vector { gh: cgh, cnt: cc, .. },
            ) => {
                let stride = 2 * *dim;
                let feat_floats = 256 * stride;
                let total_floats = n_active * feat_floats;
                let miss_off = 255 * stride;
                let sub_feat = |fi: usize, pf: &mut [f32], cf: &[f32], pcnt: &mut [u32; 256], ccnt: &[u32; 256]| {
                    let nb = n_bins[active_feats[fi]];
                    if nb <= 1 {
                        return;
                    }
                    let nb_c = nb.min(255);
                    let n_fl = nb_c * stride;
                    for (p, &c) in pf[..n_fl].iter_mut().zip(&cf[..n_fl]) {
                        *p -= c;
                    }
                    for (p, &c) in pf[miss_off..miss_off + stride].iter_mut().zip(&cf[miss_off..miss_off + stride]) {
                        *p -= c;
                    }
                    for b in 0..nb_c {
                        pcnt[b] -= ccnt[b];
                    }
                    pcnt[255] -= ccnt[255];
                };
                if !inner_seq() && total_floats >= 65_536 && n_active >= 4 {
                    pgh[..total_floats]
                        .par_chunks_mut(feat_floats)
                        .zip(cgh[..total_floats].par_chunks(feat_floats))
                        .zip(pc[..n_active].par_iter_mut().zip(cc[..n_active].par_iter()))
                        .enumerate()
                        .for_each(|(fi, ((pf, cf), (pcnt, ccnt)))| sub_feat(fi, pf, cf, pcnt, ccnt));
                } else {
                    for fi in 0..n_active {
                        let off = fi * feat_floats;
                        sub_feat(
                            fi,
                            &mut pgh[off..off + feat_floats],
                            &cgh[off..off + feat_floats],
                            &mut pc[fi],
                            &cc[fi],
                        );
                    }
                }
            }
            _ => unreachable!("mismatched HistBins variants"),
        }
        for (pg, &cg) in self.tot_g.iter_mut().zip(&child.tot_g) {
            *pg -= cg;
        }
        for (ph, &ch) in self.tot_h.iter_mut().zip(&child.tot_h) {
            *ph -= ch;
        }
        self.tot_cnt -= child.tot_cnt;
    }
}

#[inline(always)]
fn accum_scalar_tile(col: &[u8], tile_rows: &[u32], gh_tile: &[[f32; 2]], hist: &mut [Bin1; 256]) {
    let mut r_chunks = tile_rows.chunks_exact(4);
    let mut g_chunks = gh_tile.chunks_exact(4);
    for (rc, gc) in r_chunks.by_ref().zip(g_chunks.by_ref()) {
        let b0 = col[rc[0] as usize] as usize;
        let b1 = col[rc[1] as usize] as usize;
        let b2 = col[rc[2] as usize] as usize;
        let b3 = col[rc[3] as usize] as usize;

        let e0 = &mut hist[b0];
        e0.g += gc[0][0];
        e0.h += gc[0][1];
        e0.cnt += 1;

        let e1 = &mut hist[b1];
        e1.g += gc[1][0];
        e1.h += gc[1][1];
        e1.cnt += 1;

        let e2 = &mut hist[b2];
        e2.g += gc[2][0];
        e2.h += gc[2][1];
        e2.cnt += 1;

        let e3 = &mut hist[b3];
        e3.g += gc[3][0];
        e3.h += gc[3][1];
        e3.cnt += 1;
    }
    for (&idx, &[g, h]) in r_chunks.remainder().iter().zip(g_chunks.remainder().iter()) {
        let e = &mut hist[col[idx as usize] as usize];
        e.g += g;
        e.h += h;
        e.cnt += 1;
    }
}

#[inline(always)]
fn accum_scalar_const_h_tile(
    col: &[u8],
    tile_rows: &[u32],
    g_tile: &[f32],
    hist: &mut [Bin1Const; 256],
) {
    let mut r_chunks = tile_rows.chunks_exact(4);
    let mut g_chunks = g_tile.chunks_exact(4);
    for (rc, gc) in r_chunks.by_ref().zip(g_chunks.by_ref()) {
        let b0 = col[rc[0] as usize] as usize;
        let b1 = col[rc[1] as usize] as usize;
        let b2 = col[rc[2] as usize] as usize;
        let b3 = col[rc[3] as usize] as usize;

        let e0 = &mut hist[b0];
        e0.g += gc[0];
        e0.cnt += 1;

        let e1 = &mut hist[b1];
        e1.g += gc[1];
        e1.cnt += 1;

        let e2 = &mut hist[b2];
        e2.g += gc[2];
        e2.cnt += 1;

        let e3 = &mut hist[b3];
        e3.g += gc[3];
        e3.cnt += 1;
    }
    for (&idx, &g) in r_chunks.remainder().iter().zip(g_chunks.remainder().iter()) {
        let e = &mut hist[col[idx as usize] as usize];
        e.g += g;
        e.cnt += 1;
    }
}

#[inline(never)]
fn accum_vec_tile<const D2: usize>(
    col: &[u8],
    tile_rows: &[u32],
    gh_tile: &[f32],
    cnt: &mut [u32; 256],
    gh_hist: &mut [f32],
) {
    let (src_rows, _) = gh_tile.as_chunks::<D2>();
    let (dst_bins, _) = gh_hist.as_chunks_mut::<D2>();
    let dst_bins: &mut [[f32; D2]; 256] = dst_bins.try_into().unwrap();
    for (&idx, src) in tile_rows.iter().zip(src_rows.iter()) {
        let slot = col[idx as usize] as usize;
        cnt[slot] += 1;
        let dst = &mut dst_bins[slot];
        for k in 0..D2 {
            dst[k] += src[k];
        }
    }
}

fn accum_vec_tile_generic(
    col: &[u8],
    tile_rows: &[u32],
    gh_tile: &[f32],
    stride: usize,
    cnt: &mut [u32; 256],
    gh_hist: &mut [f32],
) {
    for (r, &idx) in tile_rows.iter().enumerate() {
        let slot = col[idx as usize] as usize;
        cnt[slot] += 1;
        let src = &gh_tile[r * stride..(r + 1) * stride];
        let dst = &mut gh_hist[slot * stride..(slot + 1) * stride];
        for k in 0..stride {
            dst[k] += src[k];
        }
    }
}

#[inline]
fn dispatch_accum_vec_tile(
    col: &[u8],
    tile_rows: &[u32],
    gh_tile: &[f32],
    stride: usize,
    cnt: &mut [u32; 256],
    gh_hist: &mut [f32],
) {
    match stride {
        8 => accum_vec_tile::<8>(col, tile_rows, gh_tile, cnt, gh_hist),
        16 => accum_vec_tile::<16>(col, tile_rows, gh_tile, cnt, gh_hist),
        24 => accum_vec_tile::<24>(col, tile_rows, gh_tile, cnt, gh_hist),
        32 => accum_vec_tile::<32>(col, tile_rows, gh_tile, cnt, gh_hist),
        40 => accum_vec_tile::<40>(col, tile_rows, gh_tile, cnt, gh_hist),
        48 => accum_vec_tile::<48>(col, tile_rows, gh_tile, cnt, gh_hist),
        64 => accum_vec_tile::<64>(col, tile_rows, gh_tile, cnt, gh_hist),
        128 => accum_vec_tile::<128>(col, tile_rows, gh_tile, cnt, gh_hist),
        _ => accum_vec_tile_generic(col, tile_rows, gh_tile, stride, cnt, gh_hist),
    }
}

/// Reusable per-fit workspace eliminating per-round and per-node allocations across boosting rounds.
struct TrainWorkspace {
    row_idx: Vec<u32>,
    row_scratch: Vec<u32>,
    row_scratch2: Vec<u32>,
    g_tile_const: Vec<f32>,
    gh_tile_scalar: Vec<[f32; 2]>,
    gh_tile_vec: Vec<f32>,
    hist_pool: Vec<NodeHist>,
    free_hists: Vec<usize>,
    n_feats_cap: usize,
    out_dim: usize,
    dim: usize,
    const_hess: bool,
}

impl TrainWorkspace {
    const TILE_BYTES: usize = 2 * 1024 * 1024;
    const SCALAR_TILE_ROWS: usize = 262_144;

    fn new(
        n_rows_cap: usize,
        n_feats_cap: usize,
        pool_cap: usize,
        out_dim: usize,
        dim: usize,
        const_hess: bool,
    ) -> Self {
        let (g_tile_const, gh_tile_scalar, gh_tile_vec) = if out_dim == 1 && const_hess {
            let max_tile = Self::SCALAR_TILE_ROWS.min(n_rows_cap.max(1));
            (vec![0.0f32; max_tile], Vec::new(), Vec::new())
        } else if out_dim == 1 {
            let max_tile = Self::SCALAR_TILE_ROWS.min(n_rows_cap.max(1));
            (Vec::new(), vec![[0.0f32; 2]; max_tile], Vec::new())
        } else {
            let stride = 2 * dim;
            let max_tile = (Self::TILE_BYTES / (stride * 4)).clamp(1024, 32_768).min(n_rows_cap.max(1));
            (Vec::new(), Vec::new(), vec![0.0f32; max_tile * stride])
        };
        let mut hist_pool = Vec::with_capacity(pool_cap);
        let mut free_hists = Vec::with_capacity(pool_cap);
        for s in 0..pool_cap {
            hist_pool.push(NodeHist::new(n_feats_cap, out_dim, dim, const_hess));
            free_hists.push(pool_cap - 1 - s);
        }
        Self {
            row_idx: Vec::with_capacity(n_rows_cap),
            row_scratch: vec![0u32; n_rows_cap],
            row_scratch2: vec![0u32; n_rows_cap],
            g_tile_const,
            gh_tile_scalar,
            gh_tile_vec,
            hist_pool,
            free_hists,
            n_feats_cap,
            out_dim,
            dim,
            const_hess,
        }
    }

    #[inline]
    fn alloc_hist(&mut self) -> usize {
        if let Some(slot) = self.free_hists.pop() {
            slot
        } else {
            let slot = self.hist_pool.len();
            self.hist_pool.push(NodeHist::new(self.n_feats_cap, self.out_dim, self.dim, self.const_hess));
            slot
        }
    }

    #[inline]
    fn free_hist(&mut self, slot: usize) {
        self.free_hists.push(slot);
    }

    #[inline]
    fn reset_hists(&mut self) {
        self.free_hists.clear();
        let n = self.hist_pool.len();
        for s in (0..n).rev() {
            self.free_hists.push(s);
        }
    }

    /// Branchless order-preserving partition of `row_idx[start..end)` into left `[start..mid)` and
    /// right `[mid..end)`, preserving strictly ascending row order in both halves. Uses a single
    /// parallel chunk split + sequential contiguous `memcpy` scatter when `end - start >= 32_768`.
    fn partition_rows(
        &mut self,
        col: &[u8],
        start: usize,
        end: usize,
        split_bin: u8,
        missing_left: bool,
        pool: Option<&SpinPool>,
    ) -> usize {
        let len = end - start;
        let n_threads = pool.map_or_else(rayon::current_num_threads, SpinPool::n_threads);
        let par_thresh = if pool.is_some() { 32_768 } else { 65_536 };
        if len < par_thresh || n_threads < 2 {
            let rows = &mut self.row_idx[start..end];
            let scratch = &mut self.row_scratch[..len];
            let mut l = 0usize;
            let mut r = 0usize;
            for pos in 0..len {
                let idx = rows[pos];
                let b = col[idx as usize];
                let go_left = if b == MISSING_BIN { missing_left } else { b <= split_bin };
                let gl = usize::from(go_left);
                rows[l] = idx;
                scratch[r] = idx;
                l += gl;
                r += 1 - gl;
            }
            rows[l..len].copy_from_slice(&scratch[..r]);
            return start + l;
        }

        let n_chunks = n_threads.clamp(2, 16);
        let chunk_sz = len.div_ceil(n_chunks);
        let src_rows = &self.row_idx[start..end];
        let l_counts: Vec<usize> = if let Some(p) = pool {
            p.par_map_zip_chunks_mut(
                &mut self.row_scratch[..len],
                &mut self.row_scratch2[..len],
                chunk_sz,
                chunk_sz,
                |ci, dst_l, dst_r| {
                    let c0 = ci * chunk_sz;
                    let src = &src_rows[c0..c0 + dst_l.len()];
                    let mut l = 0usize;
                    let mut r = 0usize;
                    for &idx in src {
                        let b = col[idx as usize];
                        let go_left = if b == MISSING_BIN { missing_left } else { b <= split_bin };
                        let gl = usize::from(go_left);
                        dst_l[l] = idx;
                        dst_r[r] = idx;
                        l += gl;
                        r += 1 - gl;
                    }
                    l
                },
            )
        } else {
            src_rows
                .par_chunks(chunk_sz)
                .zip(self.row_scratch[..len].par_chunks_mut(chunk_sz))
                .zip(self.row_scratch2[..len].par_chunks_mut(chunk_sz))
                .map(|((src, dst_l), dst_r)| {
                    let mut l = 0usize;
                    let mut r = 0usize;
                    for &idx in src {
                        let b = col[idx as usize];
                        let go_left = if b == MISSING_BIN { missing_left } else { b <= split_bin };
                        let gl = usize::from(go_left);
                        dst_l[l] = idx;
                        dst_r[r] = idx;
                        l += gl;
                        r += 1 - gl;
                    }
                    l
                })
                .collect()
        };

        let total_l: usize = l_counts.iter().sum();
        let (mut l_rem, mut r_rem) = self.row_idx[start..end].split_at_mut(total_l);
        for (c, &lc) in l_counts.iter().enumerate() {
            let c0 = c * chunk_sz;
            let c1 = (c0 + chunk_sz).min(len);
            let rc = (c1 - c0) - lc;
            let (ld, lr) = l_rem.split_at_mut(lc);
            l_rem = lr;
            let (rd, rr) = r_rem.split_at_mut(rc);
            r_rem = rr;
            if lc > 0 {
                ld.copy_from_slice(&self.row_scratch[c0..c0 + lc]);
            }
            if rc > 0 {
                rd.copy_from_slice(&self.row_scratch2[c0..c0 + rc]);
            }
        }
        start + total_l
    }

    /// Partition rows for either a numeric split or a categorical bitmask split.
    fn partition_rows_split(
        &mut self,
        col: &[u8],
        start: usize,
        end: usize,
        split: &BestSplit,
        pool: Option<&SpinPool>,
    ) -> usize {
        let Some(mask) = split.cat_mask else {
            return self.partition_rows(col, start, end, split.bin, split.missing_left, pool);
        };
        let len = end - start;
        let n_threads = pool.map_or_else(rayon::current_num_threads, SpinPool::n_threads);
        let par_thresh = if pool.is_some() { 32_768 } else { 65_536 };
        if len < par_thresh || n_threads < 2 {
            let rows = &mut self.row_idx[start..end];
            let scratch = &mut self.row_scratch[..len];
            let mut l = 0usize;
            let mut r = 0usize;
            for pos in 0..len {
                let idx = rows[pos];
                let go_left = cat_mask_bit(&mask, col[idx as usize]);
                let gl = usize::from(go_left);
                rows[l] = idx;
                scratch[r] = idx;
                l += gl;
                r += 1 - gl;
            }
            rows[l..len].copy_from_slice(&scratch[..r]);
            return start + l;
        }
        let n_chunks = n_threads.clamp(2, 16);
        let chunk_sz = len.div_ceil(n_chunks);
        let src_rows = &self.row_idx[start..end];
        let l_counts: Vec<usize> = if let Some(p) = pool {
            p.par_map_zip_chunks_mut(
                &mut self.row_scratch[..len],
                &mut self.row_scratch2[..len],
                chunk_sz,
                chunk_sz,
                |ci, dst_l, dst_r| {
                    let c0 = ci * chunk_sz;
                    let src = &src_rows[c0..c0 + dst_l.len()];
                    let mut l = 0usize;
                    let mut r = 0usize;
                    for &idx in src {
                        let gl = usize::from(cat_mask_bit(&mask, col[idx as usize]));
                        dst_l[l] = idx;
                        dst_r[r] = idx;
                        l += gl;
                        r += 1 - gl;
                    }
                    l
                },
            )
        } else {
            src_rows
                .par_chunks(chunk_sz)
                .zip(self.row_scratch[..len].par_chunks_mut(chunk_sz))
                .zip(self.row_scratch2[..len].par_chunks_mut(chunk_sz))
                .map(|((src, dst_l), dst_r)| {
                    let mut l = 0usize;
                    let mut r = 0usize;
                    for &idx in src {
                        let gl = usize::from(cat_mask_bit(&mask, col[idx as usize]));
                        dst_l[l] = idx;
                        dst_r[r] = idx;
                        l += gl;
                        r += 1 - gl;
                    }
                    l
                })
                .collect()
        };
        let total_l: usize = l_counts.iter().sum();
        let (mut l_rem, mut r_rem) = self.row_idx[start..end].split_at_mut(total_l);
        for (c, &lc) in l_counts.iter().enumerate() {
            let c0 = c * chunk_sz;
            let c1 = (c0 + chunk_sz).min(len);
            let rc = (c1 - c0) - lc;
            let (ld, lr) = l_rem.split_at_mut(lc);
            l_rem = lr;
            let (rd, rr) = r_rem.split_at_mut(rc);
            r_rem = rr;
            if lc > 0 {
                ld.copy_from_slice(&self.row_scratch[c0..c0 + lc]);
            }
            if rc > 0 {
                rd.copy_from_slice(&self.row_scratch2[c0..c0 + rc]);
            }
        }
        start + total_l
    }

    /// In-place histogram subtraction `hist_pool[parent_slot] -= hist_pool[child_slot]`.
    fn sub_hist(&mut self, parent_slot: usize, child_slot: usize, active_feats: &[usize], n_bins: &[usize]) {
        debug_assert_ne!(parent_slot, child_slot);
        if parent_slot < child_slot {
            let (lo, hi) = self.hist_pool.split_at_mut(child_slot);
            lo[parent_slot].sub_assign(&hi[0], active_feats, n_bins);
        } else {
            let (lo, hi) = self.hist_pool.split_at_mut(parent_slot);
            hi[0].sub_assign(&lo[child_slot], active_feats, n_bins);
        }
    }

    /// L2/L3-tiled histogram build into `hist_pool[hist_slot]` for `row_idx[start..end)`.
    fn build_hist(
        &mut self,
        hist_slot: usize,
        d: &BinnedData,
        start: usize,
        end: usize,
        active_feats: &[usize],
        gh_all: &[f32],
    ) {
        let rows = &self.row_idx[start..end];
        let n_rows = rows.len();
        let n_active = active_feats.len();
        let out_dim = self.out_dim;
        let dim = self.dim;
        let hist = &mut self.hist_pool[hist_slot];
        hist.tot_g.fill(0.0);
        hist.tot_h.fill(0.0);
        hist.tot_cnt = n_rows;
        if n_rows == 0 {
            match &mut hist.bins {
                HistBins::ScalarConst(fb) => {
                    for (fi, &j) in active_feats.iter().enumerate() {
                        let nb = d.n_bins[j];
                        if nb <= 1 {
                            continue;
                        }
                        let nb_c = nb.min(255);
                        fb[fi][..nb_c].fill(Bin1Const::default());
                        fb[fi][255] = Bin1Const::default();
                    }
                }
                HistBins::Scalar(fb) => {
                    for (fi, &j) in active_feats.iter().enumerate() {
                        let nb = d.n_bins[j];
                        if nb <= 1 {
                            continue;
                        }
                        let nb_c = nb.min(255);
                        fb[fi][..nb_c].fill(Bin1::default());
                        fb[fi][255] = Bin1::default();
                    }
                }
                HistBins::Vector { gh, cnt, dim: hdim } => {
                    let stride = 2 * *hdim;
                    let feat_floats = 256 * stride;
                    let miss_off = 255 * stride;
                    for (fi, &j) in active_feats.iter().enumerate() {
                        let nb = d.n_bins[j];
                        if nb <= 1 {
                            continue;
                        }
                        let nb_c = nb.min(255);
                        let off = fi * feat_floats;
                        gh[off..off + nb_c * stride].fill(0.0);
                        gh[off + miss_off..off + miss_off + stride].fill(0.0);
                        cnt[fi][..nb_c].fill(0);
                        cnt[fi][255] = 0;
                    }
                }
            }
            return;
        }

        let n_threads = rayon::current_num_threads().max(1);
        let allow_feat_par = !inner_seq() && n_rows.saturating_mul(n_active) >= 200_000;

        match &mut hist.bins {
            HistBins::ScalarConst(feats_bins) => {
                hist.tot_h[0] = n_rows as f64;
                let tile_cap = self.g_tile_const.len().max(1);
                let use_row_par = n_active < 2 * n_threads && n_rows >= 16_384;
                let use_feat_par = !use_row_par && allow_feat_par && n_rows >= 2048 && n_active >= 2;
                let mut t0 = 0usize;
                let mut tile_idx = 0usize;
                while t0 < n_rows {
                    let t1 = (t0 + tile_cap).min(n_rows);
                    let m = t1 - t0;
                    let tile_rows = &rows[t0..t1];
                    let g_tile = &mut self.g_tile_const[..m];

                    // Sequential scalar gather (~25 us for 187k rows) avoids a second Rayon barrier.
                    let mut sg = 0.0f64;
                    for (d_slot, &idx) in g_tile.iter_mut().zip(tile_rows.iter()) {
                        let g = gh_all[idx as usize * 2];
                        *d_slot = g;
                        sg += f64::from(g);
                    }
                    hist.tot_g[0] += sg;

                    let g_tile_ro: &[f32] = g_tile;
                    if use_row_par {
                        if tile_idx == 0 {
                            for f in &mut feats_bins[..n_active] {
                                f.fill(Bin1Const::default());
                            }
                        }
                        let block_sz = m.div_ceil(n_threads).max(1024);
                        let locals: Vec<Vec<[Bin1Const; 256]>> = tile_rows
                            .par_chunks(block_sz)
                            .zip(g_tile_ro.par_chunks(block_sz))
                            .map(|(rc, gc)| {
                                let mut loc = vec![[Bin1Const::default(); 256]; n_active];
                                for (fi, &j) in active_feats.iter().enumerate() {
                                    if d.n_bins[j] <= 1 {
                                        continue;
                                    }
                                    let col = &d.bins[j * d.n..(j + 1) * d.n];
                                    accum_scalar_const_h_tile(col, rc, gc, &mut loc[fi]);
                                }
                                loc
                            })
                            .collect();
                        for loc in locals {
                            for fi in 0..n_active {
                                let dst = &mut feats_bins[fi];
                                let src = &loc[fi];
                                for b in 0..256 {
                                    dst[b].g += src[b].g;
                                    dst[b].cnt += src[b].cnt;
                                }
                            }
                        }
                    } else if use_feat_par {
                        feats_bins[..n_active]
                            .par_iter_mut()
                            .enumerate()
                            .for_each(|(fi, feat_hist)| {
                                let j = active_feats[fi];
                                let nb = d.n_bins[j];
                                if nb <= 1 {
                                    return;
                                }
                                if tile_idx == 0 {
                                    let nb_c = nb.min(255);
                                    feat_hist[..nb_c].fill(Bin1Const::default());
                                    feat_hist[255] = Bin1Const::default();
                                }
                                let col = &d.bins[j * d.n..(j + 1) * d.n];
                                accum_scalar_const_h_tile(col, tile_rows, g_tile_ro, feat_hist);
                            });
                    } else {
                        for (fi, feat_hist) in feats_bins[..n_active].iter_mut().enumerate() {
                            let j = active_feats[fi];
                            let nb = d.n_bins[j];
                            if nb <= 1 {
                                continue;
                            }
                            if tile_idx == 0 {
                                let nb_c = nb.min(255);
                                feat_hist[..nb_c].fill(Bin1Const::default());
                                feat_hist[255] = Bin1Const::default();
                            }
                            let col = &d.bins[j * d.n..(j + 1) * d.n];
                            accum_scalar_const_h_tile(col, tile_rows, g_tile_ro, feat_hist);
                        }
                    }

                    t0 = t1;
                    tile_idx += 1;
                }
            }
            HistBins::Scalar(feats_bins) => {
                let tile_cap = self.gh_tile_scalar.len().max(1);
                let use_row_par = n_active < 2 * n_threads && n_rows >= 16_384;
                let use_feat_par = !use_row_par && allow_feat_par && n_rows >= 2048 && n_active >= 2;
                let mut t0 = 0usize;
                let mut tile_idx = 0usize;
                while t0 < n_rows {
                    let t1 = (t0 + tile_cap).min(n_rows);
                    let m = t1 - t0;
                    let tile_rows = &rows[t0..t1];
                    let gh_tile = &mut self.gh_tile_scalar[..m];

                    let (mut sg, mut sh) = (0.0f64, 0.0f64);
                    for (d_slot, &idx) in gh_tile.iter_mut().zip(tile_rows.iter()) {
                        let off = idx as usize * 2;
                        let g = gh_all[off];
                        let h = gh_all[off + 1];
                        *d_slot = [g, h];
                        sg += f64::from(g);
                        sh += f64::from(h);
                    }
                    hist.tot_g[0] += sg;
                    hist.tot_h[0] += sh;

                    let gh_tile_ro: &[[f32; 2]] = gh_tile;
                    if use_row_par {
                        if tile_idx == 0 {
                            for f in &mut feats_bins[..n_active] {
                                f.fill(Bin1::default());
                            }
                        }
                        let block_sz = m.div_ceil(n_threads).max(1024);
                        let locals: Vec<Vec<[Bin1; 256]>> = tile_rows
                            .par_chunks(block_sz)
                            .zip(gh_tile_ro.par_chunks(block_sz))
                            .map(|(rc, gc)| {
                                let mut loc = vec![[Bin1::default(); 256]; n_active];
                                for (fi, &j) in active_feats.iter().enumerate() {
                                    if d.n_bins[j] <= 1 {
                                        continue;
                                    }
                                    let col = &d.bins[j * d.n..(j + 1) * d.n];
                                    accum_scalar_tile(col, rc, gc, &mut loc[fi]);
                                }
                                loc
                            })
                            .collect();
                        for loc in locals {
                            for fi in 0..n_active {
                                let dst = &mut feats_bins[fi];
                                let src = &loc[fi];
                                for b in 0..256 {
                                    dst[b].g += src[b].g;
                                    dst[b].h += src[b].h;
                                    dst[b].cnt += src[b].cnt;
                                }
                            }
                        }
                    } else if use_feat_par {
                        feats_bins[..n_active]
                            .par_iter_mut()
                            .enumerate()
                            .for_each(|(fi, feat_hist)| {
                                let j = active_feats[fi];
                                let nb = d.n_bins[j];
                                if nb <= 1 {
                                    return;
                                }
                                if tile_idx == 0 {
                                    let nb_c = nb.min(255);
                                    feat_hist[..nb_c].fill(Bin1::default());
                                    feat_hist[255] = Bin1::default();
                                }
                                let col = &d.bins[j * d.n..(j + 1) * d.n];
                                accum_scalar_tile(col, tile_rows, gh_tile_ro, feat_hist);
                            });
                    } else {
                        for (fi, feat_hist) in feats_bins[..n_active].iter_mut().enumerate() {
                            let j = active_feats[fi];
                            let nb = d.n_bins[j];
                            if nb <= 1 {
                                continue;
                            }
                            if tile_idx == 0 {
                                let nb_c = nb.min(255);
                                feat_hist[..nb_c].fill(Bin1::default());
                                feat_hist[255] = Bin1::default();
                            }
                            let col = &d.bins[j * d.n..(j + 1) * d.n];
                            accum_scalar_tile(col, tile_rows, gh_tile_ro, feat_hist);
                        }
                    }

                    t0 = t1;
                    tile_idx += 1;
                }
            }
            HistBins::Vector { gh, cnt, dim: hdim } => {
                debug_assert_eq!(*hdim, dim);
                let stride = 2 * dim;
                let feat_floats = 256 * stride;
                let tile_cap = (self.gh_tile_vec.len() / stride).max(1);
                let use_row_par = n_active < 2 * n_threads
                    && n_rows >= 16_384
                    && n_active * feat_floats * 4 <= 512 * 1024;
                let use_feat_par = !use_row_par && allow_feat_par && n_rows >= 1024 && n_active >= 2;
                let mut t0 = 0usize;
                let mut tile_idx = 0usize;
                while t0 < n_rows {
                    let t1 = (t0 + tile_cap).min(n_rows);
                    let m = t1 - t0;
                    let tile_rows = &rows[t0..t1];
                    let gh_tile = &mut self.gh_tile_vec[..m * stride];

                    // Parallel gather into ~2 MB L3-resident gh_tile + f64 tot_g/tot_h.
                    if m >= 4096 {
                        const GATHER_CHUNK: usize = 2048;
                        let partials: Vec<(Vec<f64>, Vec<f64>)> = gh_tile
                            .par_chunks_mut(GATHER_CHUNK * stride)
                            .enumerate()
                            .map(|(ci, dst)| {
                                let n_c = dst.len() / stride;
                                let src_rows = &tile_rows[ci * GATHER_CHUNK..ci * GATHER_CHUNK + n_c];
                                let mut sg = vec![0.0f64; out_dim];
                                let mut sh = vec![0.0f64; out_dim];
                                for (r, &idx) in src_rows.iter().enumerate() {
                                    let soff = idx as usize * stride;
                                    let src = &gh_all[soff..soff + stride];
                                    dst[r * stride..(r + 1) * stride].copy_from_slice(src);
                                    for b in 0..out_dim {
                                        sg[b] += f64::from(src[b]);
                                        sh[b] += f64::from(src[dim + b]);
                                    }
                                }
                                (sg, sh)
                            })
                            .collect();
                        for (sg, sh) in partials {
                            for b in 0..out_dim {
                                hist.tot_g[b] += sg[b];
                                hist.tot_h[b] += sh[b];
                            }
                        }
                    } else {
                        for (r, &idx) in tile_rows.iter().enumerate() {
                            let soff = idx as usize * stride;
                            let src = &gh_all[soff..soff + stride];
                            gh_tile[r * stride..(r + 1) * stride].copy_from_slice(src);
                            for b in 0..out_dim {
                                hist.tot_g[b] += f64::from(src[b]);
                                hist.tot_h[b] += f64::from(src[dim + b]);
                            }
                        }
                    }

                    let gh_tile_ro: &[f32] = gh_tile;
                    let total_floats = n_active * feat_floats;
                    if use_row_par {
                        if tile_idx == 0 {
                            gh[..total_floats].fill(0.0);
                            for c in &mut cnt[..n_active] {
                                c.fill(0);
                            }
                        }
                        let block_sz = m.div_ceil(n_threads).max(1024);
                        let locals: Vec<(Vec<f32>, Vec<[u32; 256]>)> = tile_rows
                            .par_chunks(block_sz)
                            .zip(gh_tile_ro.par_chunks(block_sz * stride))
                            .map(|(rc, gc)| {
                                let mut l_gh = vec![0.0f32; total_floats];
                                let mut l_cnt = vec![[0u32; 256]; n_active];
                                for (fi, &j) in active_feats.iter().enumerate() {
                                    if d.n_bins[j] <= 1 {
                                        continue;
                                    }
                                    let col = &d.bins[j * d.n..(j + 1) * d.n];
                                    let f_gh = &mut l_gh[fi * feat_floats..(fi + 1) * feat_floats];
                                    dispatch_accum_vec_tile(col, rc, gc, stride, &mut l_cnt[fi], f_gh);
                                }
                                (l_gh, l_cnt)
                            })
                            .collect();
                        for (l_gh, l_cnt) in locals {
                            for (dst, &src) in gh[..total_floats].iter_mut().zip(&l_gh) {
                                *dst += src;
                            }
                            for fi in 0..n_active {
                                for b in 0..256 {
                                    cnt[fi][b] += l_cnt[fi][b];
                                }
                            }
                        }
                    } else if use_feat_par {
                        let miss_off = 255 * stride;
                        gh[..total_floats]
                            .par_chunks_mut(feat_floats)
                            .zip(cnt[..n_active].par_iter_mut())
                            .enumerate()
                            .for_each(|(fi, (feat_gh, feat_cnt))| {
                                let j = active_feats[fi];
                                let nb = d.n_bins[j];
                                if nb <= 1 {
                                    return;
                                }
                                if tile_idx == 0 {
                                    let nb_c = nb.min(255);
                                    feat_gh[..nb_c * stride].fill(0.0);
                                    feat_gh[miss_off..miss_off + stride].fill(0.0);
                                    feat_cnt[..nb_c].fill(0);
                                    feat_cnt[255] = 0;
                                }
                                let col = &d.bins[j * d.n..(j + 1) * d.n];
                                dispatch_accum_vec_tile(col, tile_rows, gh_tile_ro, stride, feat_cnt, feat_gh);
                            });
                    } else {
                        let miss_off = 255 * stride;
                        for fi in 0..n_active {
                            let j = active_feats[fi];
                            let nb = d.n_bins[j];
                            if nb <= 1 {
                                continue;
                            }
                            let feat_gh = &mut gh[fi * feat_floats..(fi + 1) * feat_floats];
                            let feat_cnt = &mut cnt[fi];
                            if tile_idx == 0 {
                                let nb_c = nb.min(255);
                                feat_gh[..nb_c * stride].fill(0.0);
                                feat_gh[miss_off..miss_off + stride].fill(0.0);
                                feat_cnt[..nb_c].fill(0);
                                feat_cnt[255] = 0;
                            }
                            let col = &d.bins[j * d.n..(j + 1) * d.n];
                            dispatch_accum_vec_tile(col, tile_rows, gh_tile_ro, stride, feat_cnt, feat_gh);
                        }
                    }

                    t0 = t1;
                    tile_idx += 1;
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct BestSplit {
    gain: f64,
    feature: usize,
    bin: u8,
    missing_left: bool,
    cat_mask: Option<[u64; 4]>,
}

const CAT_SMOOTH: f64 = 20.0;
const CAT_L2_EXTRA: f64 = 10.0;
const CAT_L2_PER_LEVEL: f64 = 1.5;
const MAX_CAT_SCAN: usize = 32;

#[inline]
fn better_split(a: Option<BestSplit>, b: Option<BestSplit>) -> Option<BestSplit> {
    match (a, b) {
        (None, x) | (x, None) => x,
        (Some(x), Some(y)) => {
            if y.gain > x.gain
                || (y.gain == x.gain
                    && (y.feature < x.feature
                        || (y.feature == x.feature
                            && ((y.missing_left && !x.missing_left)
                                || (y.missing_left == x.missing_left && y.bin < x.bin)))))
            {
                Some(y)
            } else {
                Some(x)
            }
        }
    }
}

#[inline]
fn pair_mut<T>(slice: &mut [T], a: usize, b: usize) -> (&mut T, &mut T) {
    debug_assert_ne!(a, b);
    if a < b {
        let (lo, hi) = slice.split_at_mut(b);
        (&mut lo[a], &mut hi[0])
    } else {
        let (lo, hi) = slice.split_at_mut(a);
        (&mut hi[0], &mut lo[b])
    }
}

#[inline]
fn eval_piecewise_or_hinge_split(
    mode: SplitGainMode,
    s0_l_nm: f64,
    s1_l_nm: f64,
    s2_l_nm: f64,
    t0_l_nm: f64,
    t1_l_nm: f64,
    s0_r_nm: f64,
    s1_r_nm: f64,
    s2_r_nm: f64,
    t0_r_nm: f64,
    t1_r_nm: f64,
    gl_all: f64,
    hl_all: f64,
    gr_all: f64,
    hr_all: f64,
    g_miss: f64,
    h_miss: f64,
    knot_c: f64,
    lb: f64,
) -> f64 {
    let const_sc = gl_all * gl_all / (hl_all + lb) + gr_all * gr_all / (hr_all + lb);
    match mode {
        SplitGainMode::Constant => const_sc,
        SplitGainMode::PiecewiseLinear { lin_lambda, pen } => {
            let lin_l = if s0_l_nm > 1.0 {
                let mu = s1_l_nm / s0_l_nm;
                let var = (s2_l_nm - s1_l_nm * mu).max(0.0);
                if var > 1e-8 {
                    let cov = t1_l_nm - t0_l_nm * mu;
                    cov * cov / (var + lin_lambda)
                } else {
                    0.0
                }
            } else {
                0.0
            };
            let lin_r = if s0_r_nm > 1.0 {
                let mu = s1_r_nm / s0_r_nm;
                let var = (s2_r_nm - s1_r_nm * mu).max(0.0);
                if var > 1e-8 {
                    let cov = t1_r_nm - t0_r_nm * mu;
                    cov * cov / (var + lin_lambda)
                } else {
                    0.0
                }
            } else {
                0.0
            };
            (const_sc + lin_l + lin_r - pen).max(const_sc)
        }
        SplitGainMode::ContinuousHinge { lin_lambda, pen } => {
            let c = knot_c;
            let a0 = s0_l_nm + s0_r_nm + h_miss + lb;
            let u1 = s1_l_nm - c * s0_l_nm;
            let u2 = s1_r_nm - c * s0_r_nm;
            let d1 = (s2_l_nm - 2.0 * c * s1_l_nm + c * c * s0_l_nm).max(0.0) + lin_lambda;
            let d2 = (s2_r_nm - 2.0 * c * s1_r_nm + c * c * s0_r_nm).max(0.0) + lin_lambda;
            let r0 = -(t0_l_nm + t0_r_nm + g_miss);
            let r1 = -(t1_l_nm - c * t0_l_nm);
            let r2 = -(t1_r_nm - c * t0_r_nm);
            let denom = a0 - u1 * u1 / d1 - u2 * u2 / d2;
            let hinge_sc = if denom > 1e-9 {
                let num0 = r0 - u1 * r1 / d1 - u2 * r2 / d2;
                r1 * r1 / d1 + r2 * r2 / d2 + num0 * num0 / denom
            } else {
                r0 * r0 / a0
            };
            (hinge_sc - pen).max(const_sc)
        }
    }
}

#[inline]
fn scan_feat_scalar_const(
    bf: &[Bin1Const; 256],
    bin_mid: &[f32; 256],
    tot_g: f64,
    tot_cnt: usize,
    j: usize,
    nb: usize,
    is_cat: bool,
    w0: f64,
    lb: f64,
    parent_score: f64,
    cfg: &Config,
) -> Option<BestSplit> {
    if nb <= 1 {
        return None;
    }
    let miss = bf[MISSING_BIN as usize];
    let miss_cnt = miss.cnt as usize;
    let miss_dirs: &[bool] = if miss_cnt > 0 { &[true, false] } else { &[true] };
    let min_cnt = cfg.min_data_in_leaf.max(cfg.min_child_weight.ceil() as usize);
    let mut best = BestSplit { gain: 1e-9, feature: j, bin: 0, missing_left: true, cat_mask: None };
    let mut found = false;
    let mut best_raw = (best.gain + parent_score) / w0;

    if is_cat {
        let mut active = [(0u8, 0u32, 0.0f64); 255];
        let mut m = 0usize;
        for bin in 0..nb {
            let e = bf[bin];
            if e.cnt > 0 {
                active[m] = (bin as u8, e.cnt, f64::from(e.g) / (e.cnt as f64 + cfg.cat_smooth));
                m += 1;
            }
        }
        if m <= 1 {
            return None;
        }
        if m > MAX_CAT_SCAN {
            active[..m].sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            m = MAX_CAT_SCAN;
        }
        active[..m].sort_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0)));
        let lb_cat = if nb > 2 { lb + cfg.cat_l2 + cfg.cat_l2_per_level * (m as f64) } else { lb };
        let parent_cat = w0 * tot_g * tot_g / (tot_cnt as f64 + lb_cat);
        let mut best_cat_raw = (best.gain + parent_cat) / w0;
        for &miss_left in miss_dirs {
            let mut mask = [0u64; 4];
            let (mut gl, mut cl) = if miss_left && miss_cnt > 0 {
                cat_mask_set(&mut mask, MISSING_BIN);
                (f64::from(miss.g), miss_cnt)
            } else {
                (0.0, 0)
            };
            for k in 0..(m - 1) {
                let bin = active[k].0;
                cat_mask_set(&mut mask, bin);
                let e = bf[bin as usize];
                cl += e.cnt as usize;
                gl += f64::from(e.g);
                let cr = tot_cnt - cl;
                if cl < min_cnt || cr < min_cnt {
                    continue;
                }
                let gr = tot_g - gl;
                let raw_sc = gl * gl / (cl as f64 + lb_cat) + gr * gr / (cr as f64 + lb_cat);
                if raw_sc > best_cat_raw {
                    best_cat_raw = raw_sc;
                    best = BestSplit {
                        gain: w0 * raw_sc - parent_cat,
                        feature: j,
                        bin: k as u8,
                        missing_left: miss_left,
                        cat_mask: Some(mask),
                    };
                    found = true;
                }
            }
        }
        return if found { Some(best) } else { None };
    }

    if cfg.split_gain != SplitGainMode::Constant {
        let (mut tot_s0, mut tot_s1, mut tot_s2, mut tot_t0, mut tot_t1) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for bin in 0..nb {
            let e = bf[bin];
            if e.cnt > 0 {
                let h = e.cnt as f64;
                let g = f64::from(e.g);
                let c = f64::from(bin_mid[bin]);
                tot_s0 += h;
                tot_s1 += h * c;
                tot_s2 += h * c * c;
                tot_t0 += g;
                tot_t1 += g * c;
            }
        }
        let g_miss = f64::from(miss.g);
        let h_miss = miss_cnt as f64;
        for &miss_left in miss_dirs {
            let (mut gl, mut cl) = if miss_left && miss_cnt > 0 {
                (g_miss, miss_cnt)
            } else {
                (0.0, 0)
            };
            let (mut s0_l, mut s1_l, mut s2_l, mut t0_l, mut t1_l) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for bin in 0..(nb - 1) {
                let e = bf[bin];
                if e.cnt == 0 {
                    continue;
                }
                let h = e.cnt as f64;
                let g = f64::from(e.g);
                let c = f64::from(bin_mid[bin]);
                cl += e.cnt as usize;
                gl += g;
                s0_l += h;
                s1_l += h * c;
                s2_l += h * c * c;
                t0_l += g;
                t1_l += g * c;
                let cr = tot_cnt - cl;
                if cl < min_cnt || cr < min_cnt {
                    continue;
                }
                let gr = tot_g - gl;
                let knot_c = 0.5 * (c + f64::from(bin_mid[bin + 1]));
                let raw_sc = eval_piecewise_or_hinge_split(
                    cfg.split_gain,
                    s0_l,
                    s1_l,
                    s2_l,
                    t0_l,
                    t1_l,
                    (tot_s0 - s0_l).max(0.0),
                    tot_s1 - s1_l,
                    (tot_s2 - s2_l).max(0.0),
                    tot_t0 - t0_l,
                    tot_t1 - t1_l,
                    gl,
                    cl as f64,
                    gr,
                    cr as f64,
                    g_miss,
                    h_miss,
                    knot_c,
                    lb,
                );
                if raw_sc > best_raw {
                    best_raw = raw_sc;
                    best = BestSplit {
                        gain: w0 * raw_sc - parent_score,
                        feature: j,
                        bin: bin as u8,
                        missing_left: miss_left,
                        cat_mask: None,
                    };
                    found = true;
                }
            }
        }
        return if found { Some(best) } else { None };
    }

    for &miss_left in miss_dirs {
        let (mut gl, mut cl) = if miss_left && miss_cnt > 0 {
            (f64::from(miss.g), miss_cnt)
        } else {
            (0.0, 0)
        };
        for bin in 0..(nb - 1) {
            let e = bf[bin];
            if e.cnt == 0 {
                continue;
            }
            cl += e.cnt as usize;
            gl += f64::from(e.g);
            let cr = tot_cnt - cl;
            if cl < min_cnt || cr < min_cnt {
                continue;
            }
            let gr = tot_g - gl;
            let raw_sc = gl * gl / (cl as f64 + lb) + gr * gr / (cr as f64 + lb);
            if raw_sc > best_raw {
                best_raw = raw_sc;
                best = BestSplit {
                    gain: w0 * raw_sc - parent_score,
                    feature: j,
                    bin: bin as u8,
                    missing_left: miss_left,
                    cat_mask: None,
                };
                found = true;
            }
        }
    }
    if found { Some(best) } else { None }
}

#[inline]
fn scan_feat_scalar(
    bf: &[Bin1; 256],
    bin_mid: &[f32; 256],
    tot_g: f64,
    tot_h: f64,
    tot_cnt: usize,
    j: usize,
    nb: usize,
    is_cat: bool,
    w0: f64,
    lb: f64,
    parent_score: f64,
    cfg: &Config,
) -> Option<BestSplit> {
    if nb <= 1 {
        return None;
    }
    let miss = bf[MISSING_BIN as usize];
    let miss_cnt = miss.cnt as usize;
    let miss_dirs: &[bool] = if miss_cnt > 0 { &[true, false] } else { &[true] };
    let mut best = BestSplit { gain: 1e-9, feature: j, bin: 0, missing_left: true, cat_mask: None };
    let mut found = false;
    let mut best_raw = (best.gain + parent_score) / w0;

    if is_cat {
        let mut active = [(0u8, 0u32, 0.0f64); 255];
        let mut m = 0usize;
        for bin in 0..nb {
            let e = bf[bin];
            if e.cnt > 0 {
                active[m] = (bin as u8, e.cnt, f64::from(e.g) / (f64::from(e.h) + cfg.cat_smooth));
                m += 1;
            }
        }
        if m <= 1 {
            return None;
        }
        if m > MAX_CAT_SCAN {
            active[..m].sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            m = MAX_CAT_SCAN;
        }
        active[..m].sort_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0)));
        let lb_cat = if nb > 2 { lb + cfg.cat_l2 + cfg.cat_l2_per_level * (m as f64) } else { lb };
        let parent_cat = w0 * tot_g * tot_g / (tot_h + lb_cat);
        let mut best_cat_raw = (best.gain + parent_cat) / w0;
        for &miss_left in miss_dirs {
            let mut mask = [0u64; 4];
            let (mut gl, mut hl, mut cl) = if miss_left && miss_cnt > 0 {
                cat_mask_set(&mut mask, MISSING_BIN);
                (f64::from(miss.g), f64::from(miss.h), miss_cnt)
            } else {
                (0.0, 0.0, 0)
            };
            for k in 0..(m - 1) {
                let bin = active[k].0;
                cat_mask_set(&mut mask, bin);
                let e = bf[bin as usize];
                cl += e.cnt as usize;
                gl += f64::from(e.g);
                hl += f64::from(e.h);
                let cr = tot_cnt - cl;
                if cl < cfg.min_data_in_leaf || cr < cfg.min_data_in_leaf {
                    continue;
                }
                let hr = (tot_h - hl).max(0.0);
                if hl < cfg.min_child_weight || hr < cfg.min_child_weight {
                    continue;
                }
                let gr = tot_g - gl;
                let raw_sc = gl * gl / (hl + lb_cat) + gr * gr / (hr + lb_cat);
                if raw_sc > best_cat_raw {
                    best_cat_raw = raw_sc;
                    best = BestSplit {
                        gain: w0 * raw_sc - parent_cat,
                        feature: j,
                        bin: k as u8,
                        missing_left: miss_left,
                        cat_mask: Some(mask),
                    };
                    found = true;
                }
            }
        }
        return if found { Some(best) } else { None };
    }

    if cfg.split_gain != SplitGainMode::Constant {
        let (mut tot_s0, mut tot_s1, mut tot_s2, mut tot_t0, mut tot_t1) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for bin in 0..nb {
            let e = bf[bin];
            if e.cnt > 0 {
                let h = f64::from(e.h);
                let g = f64::from(e.g);
                let c = f64::from(bin_mid[bin]);
                tot_s0 += h;
                tot_s1 += h * c;
                tot_s2 += h * c * c;
                tot_t0 += g;
                tot_t1 += g * c;
            }
        }
        let g_miss = f64::from(miss.g);
        let h_miss = f64::from(miss.h);
        for &miss_left in miss_dirs {
            let (mut gl, mut hl, mut cl) = if miss_left && miss_cnt > 0 {
                (g_miss, h_miss, miss_cnt)
            } else {
                (0.0, 0.0, 0)
            };
            let (mut s0_l, mut s1_l, mut s2_l, mut t0_l, mut t1_l) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for bin in 0..(nb - 1) {
                let e = bf[bin];
                if e.cnt == 0 {
                    continue;
                }
                let h = f64::from(e.h);
                let g = f64::from(e.g);
                let c = f64::from(bin_mid[bin]);
                cl += e.cnt as usize;
                gl += g;
                hl += h;
                s0_l += h;
                s1_l += h * c;
                s2_l += h * c * c;
                t0_l += g;
                t1_l += g * c;
                let cr = tot_cnt - cl;
                if cl < cfg.min_data_in_leaf || cr < cfg.min_data_in_leaf {
                    continue;
                }
                let hr = (tot_h - hl).max(0.0);
                if hl < cfg.min_child_weight || hr < cfg.min_child_weight {
                    continue;
                }
                let gr = tot_g - gl;
                let knot_c = 0.5 * (c + f64::from(bin_mid[bin + 1]));
                let raw_sc = eval_piecewise_or_hinge_split(
                    cfg.split_gain,
                    s0_l,
                    s1_l,
                    s2_l,
                    t0_l,
                    t1_l,
                    (tot_s0 - s0_l).max(0.0),
                    tot_s1 - s1_l,
                    (tot_s2 - s2_l).max(0.0),
                    tot_t0 - t0_l,
                    tot_t1 - t1_l,
                    gl,
                    hl,
                    gr,
                    hr,
                    g_miss,
                    h_miss,
                    knot_c,
                    lb,
                );
                if raw_sc > best_raw {
                    best_raw = raw_sc;
                    best = BestSplit {
                        gain: w0 * raw_sc - parent_score,
                        feature: j,
                        bin: bin as u8,
                        missing_left: miss_left,
                        cat_mask: None,
                    };
                    found = true;
                }
            }
        }
        return if found { Some(best) } else { None };
    }

    for &miss_left in miss_dirs {
        let (mut gl, mut hl, mut cl) = if miss_left && miss_cnt > 0 {
            (f64::from(miss.g), f64::from(miss.h), miss_cnt)
        } else {
            (0.0, 0.0, 0)
        };
        for bin in 0..(nb - 1) {
            let e = bf[bin];
            if e.cnt == 0 {
                continue;
            }
            cl += e.cnt as usize;
            gl += f64::from(e.g);
            hl += f64::from(e.h);
            let cr = tot_cnt - cl;
            if cl < cfg.min_data_in_leaf || cr < cfg.min_data_in_leaf {
                continue;
            }
            let hr = (tot_h - hl).max(0.0);
            if hl < cfg.min_child_weight || hr < cfg.min_child_weight {
                continue;
            }
            let gr = tot_g - gl;
            let raw_sc = gl * gl / (hl + lb) + gr * gr / (hr + lb);
            if raw_sc > best_raw {
                best_raw = raw_sc;
                best = BestSplit {
                    gain: w0 * raw_sc - parent_score,
                    feature: j,
                    bin: bin as u8,
                    missing_left: miss_left,
                    cat_mask: None,
                };
                found = true;
            }
        }
    }
    if found { Some(best) } else { None }
}

#[inline]
fn scan_feat_vector(
    feat_gh: &[f32],
    c_f: &[u32; 256],
    dim: usize,
    tot_g: &[f64],
    tot_h: &[f64],
    tot_cnt: usize,
    j: usize,
    nb: usize,
    is_cat: bool,
    out_dim: usize,
    weights: &[f64],
    lam_eff: &[f64],
    parent_score: f64,
    cfg: &Config,
) -> Option<BestSplit> {
    if nb <= 1 {
        return None;
    }
    let stride = 2 * dim;
    let miss_cnt = c_f[MISSING_BIN as usize] as usize;
    let miss_off = (MISSING_BIN as usize) * stride;
    let miss_dirs: &[bool] = if miss_cnt > 0 { &[true, false] } else { &[true] };
    let mut best = BestSplit { gain: 1e-9, feature: j, bin: 0, missing_left: true, cat_mask: None };
    let mut found = false;

    let mut gl_stack = [0.0f64; 64];
    let mut hl_stack = [0.0f64; 64];
    let mut gl_heap = if out_dim > 64 { vec![0.0f64; out_dim] } else { Vec::new() };
    let mut hl_heap = if out_dim > 64 { vec![0.0f64; out_dim] } else { Vec::new() };
    let gl: &mut [f64] = if out_dim <= 64 { &mut gl_stack[..out_dim] } else { &mut gl_heap };
    let hl: &mut [f64] = if out_dim <= 64 { &mut hl_stack[..out_dim] } else { &mut hl_heap };

    if is_cat {
        // Order top MAX_CAT_SCAN active categories along principal weighted gradient direction.
        let mut active = [(0usize, 0u32); 255];
        let mut m = 0usize;
        for bin in 0..nb {
            if c_f[bin] > 0 {
                active[m] = (bin, c_f[bin]);
                m += 1;
            }
        }
        if m <= 1 {
            return None;
        }
        if m > MAX_CAT_SCAN {
            active[..m].sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            m = MAX_CAT_SCAN;
        }
        let mut pivot_bin = active[0].0;
        let mut pivot_norm = -1.0f64;
        for idx in 0..m {
            let bin = active[idx].0;
            let boff = bin * stride;
            let mut nrm = 0.0;
            for b in 0..out_dim {
                let gb = f64::from(feat_gh[boff + b]);
                let hb = f64::from(feat_gh[boff + dim + b]);
                nrm += weights[b] * gb * gb / (hb + cfg.cat_smooth);
            }
            if nrm > pivot_norm {
                pivot_norm = nrm;
                pivot_bin = bin;
            }
        }
        let mut dir = vec![0.0f64; out_dim];
        let poff = pivot_bin * stride;
        for b in 0..out_dim {
            let gb = f64::from(feat_gh[poff + b]);
            let hb = f64::from(feat_gh[poff + dim + b]);
            dir[b] = weights[b] * gb / (hb + cfg.cat_smooth);
        }
        let mut order = [(0u8, 0.0f64); 255];
        for idx in 0..m {
            let bin = active[idx].0;
            let boff = bin * stride;
            let mut sc = 0.0;
            for b in 0..out_dim {
                let gb = f64::from(feat_gh[boff + b]);
                let hb = f64::from(feat_gh[boff + dim + b]);
                sc += dir[b] * gb / (hb + cfg.cat_smooth);
            }
            order[idx] = (bin as u8, sc);
        }
        order[..m].sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

        let extra = if nb > 2 { cfg.cat_l2 + cfg.cat_l2_per_level * (m as f64) } else { 0.0 };
        let parent_cat: f64 = (0..out_dim)
            .map(|b| weights[b] * tot_g[b] * tot_g[b] / (tot_h[b] + lam_eff[b] + extra))
            .sum();
        for &miss_left in miss_dirs {
            gl.fill(0.0);
            hl.fill(0.0);
            let mut mask = [0u64; 4];
            let mut cl = 0usize;
            if miss_left && miss_cnt > 0 {
                cat_mask_set(&mut mask, MISSING_BIN);
                cl = miss_cnt;
                for b in 0..out_dim {
                    gl[b] = f64::from(feat_gh[miss_off + b]);
                    hl[b] = f64::from(feat_gh[miss_off + dim + b]);
                }
            }
            for k in 0..(m - 1) {
                let bin = order[k].0;
                cat_mask_set(&mut mask, bin);
                let boff = (bin as usize) * stride;
                cl += c_f[bin as usize] as usize;
                for b in 0..out_dim {
                    gl[b] += f64::from(feat_gh[boff + b]);
                    hl[b] += f64::from(feat_gh[boff + dim + b]);
                }
                let cr = tot_cnt - cl;
                if cl < cfg.min_data_in_leaf || cr < cfg.min_data_in_leaf {
                    continue;
                }
                let mut sum_hl = 0.0;
                let mut sum_hr = 0.0;
                let mut score = -parent_cat;
                for b in 0..out_dim {
                    let gr = tot_g[b] - gl[b];
                    let hr = (tot_h[b] - hl[b]).max(0.0);
                    sum_hl += hl[b];
                    sum_hr += hr;
                    let lb = lam_eff[b] + extra;
                    score += weights[b] * (gl[b] * gl[b] / (hl[b] + lb) + gr * gr / (hr + lb));
                }
                if sum_hl < cfg.min_child_weight || sum_hr < cfg.min_child_weight {
                    continue;
                }
                if score > best.gain {
                    best = BestSplit {
                        gain: score,
                        feature: j,
                        bin: k as u8,
                        missing_left: miss_left,
                        cat_mask: Some(mask),
                    };
                    found = true;
                }
            }
        }
        return if found { Some(best) } else { None };
    }

    for &miss_left in miss_dirs {
        gl.fill(0.0);
        hl.fill(0.0);
        let mut cl = 0usize;
        if miss_left && miss_cnt > 0 {
            cl = miss_cnt;
            for b in 0..out_dim {
                gl[b] = f64::from(feat_gh[miss_off + b]);
                hl[b] = f64::from(feat_gh[miss_off + dim + b]);
            }
        }
        for bin in 0..(nb - 1) {
            let bc = c_f[bin] as usize;
            if bc == 0 {
                continue;
            }
            cl += bc;
            let boff = bin * stride;
            for b in 0..out_dim {
                gl[b] += f64::from(feat_gh[boff + b]);
                hl[b] += f64::from(feat_gh[boff + dim + b]);
            }
            let cr = tot_cnt - cl;
            if cl < cfg.min_data_in_leaf || cr < cfg.min_data_in_leaf {
                continue;
            }
            let mut sum_hl = 0.0;
            let mut sum_hr = 0.0;
            let mut score = -parent_score;
            for b in 0..out_dim {
                let gr = tot_g[b] - gl[b];
                let hr = (tot_h[b] - hl[b]).max(0.0);
                sum_hl += hl[b];
                sum_hr += hr;
                let lb = lam_eff[b];
                score += weights[b] * (gl[b] * gl[b] / (hl[b] + lb) + gr * gr / (hr + lb));
            }
            if sum_hl < cfg.min_child_weight || sum_hr < cfg.min_child_weight {
                continue;
            }
            if score > best.gain {
                best = BestSplit { gain: score, feature: j, bin: bin as u8, missing_left: miss_left, cat_mask: None };
                found = true;
            }
        }
    }
    if found { Some(best) } else { None }
}

fn find_best_split(
    hist: &NodeHist,
    d: &BinnedData,
    active_feats: &[usize],
    out_dim: usize,
    weights: &[f64],
    lam_scales: &[f64],
    cfg: &Config,
) -> Option<BestSplit> {
    let lam = cfg.lambda_l2;
    let lam_eff: Vec<f64> = lam_scales.iter().map(|&sc| lam * sc).collect();
    let parent_score: f64 = (0..out_dim)
        .map(|b| weights[b] * hist.tot_g[b] * hist.tot_g[b] / (hist.tot_h[b] + lam_eff[b]))
        .sum();

    let scan_feat = |fi: usize, j: usize| -> Option<BestSplit> {
        let nb = d.n_bins[j];
        let is_cat = d.is_categorical[j];
        match &hist.bins {
            HistBins::ScalarConst(feats_bins) => scan_feat_scalar_const(
                &feats_bins[fi], &d.bin_mid_norm[j], hist.tot_g[0], hist.tot_cnt, j, nb, is_cat, weights[0], lam_eff[0], parent_score, cfg,
            ),
            HistBins::Scalar(feats_bins) => scan_feat_scalar(
                &feats_bins[fi], &d.bin_mid_norm[j], hist.tot_g[0], hist.tot_h[0], hist.tot_cnt, j, nb, is_cat, weights[0], lam_eff[0], parent_score, cfg,
            ),
            HistBins::Vector { gh, cnt, dim } => {
                let stride = 2 * *dim;
                let feat_gh = &gh[fi * 256 * stride..(fi + 1) * 256 * stride];
                scan_feat_vector(
                    feat_gh, &cnt[fi], *dim, &hist.tot_g, &hist.tot_h, hist.tot_cnt,
                    j, nb, is_cat, out_dim, weights, &lam_eff, parent_score, cfg,
                )
            }
        }
    };

    if !inner_seq() && active_feats.len() >= 8 && out_dim >= 2 {
        active_feats
            .par_iter()
            .enumerate()
            .map(|(fi, &j)| scan_feat(fi, j))
            .reduce(|| None, better_split)
    } else {
        let mut best: Option<BestSplit> = None;
        for (fi, &j) in active_feats.iter().enumerate() {
            best = better_split(best, scan_feat(fi, j));
        }
        best
    }
}

impl TrainWorkspace {
    /// Fused root histogram build + best split search in one parallel feature pass (when feature-parallel).
    fn build_and_split_root(
        &mut self,
        root_slot: usize,
        d: &BinnedData,
        n_rows: usize,
        active_feats: &[usize],
        gh_all: &[f32],
        weights: &[f64],
        lam_scales: &[f64],
        cfg: &Config,
        pool: Option<&SpinPool>,
    ) -> Option<BestSplit> {
        let n_active = active_feats.len();
        let n_threads = pool.map_or_else(|| rayon::current_num_threads().max(1), SpinPool::n_threads);
        let out_dim = self.out_dim;
        let lam_eff: Vec<f64> = lam_scales.iter().map(|&sc| cfg.lambda_l2 * sc).collect();

        if !inner_seq()
            && out_dim == 1
            && n_rows >= 2048
            && n_rows.saturating_mul(n_active) >= 200_000
            && n_rows <= self.g_tile_const.len().max(self.gh_tile_scalar.len())
            && n_active >= 2 * n_threads
        {
            let rows = &self.row_idx[..n_rows];
            let hist = &mut self.hist_pool[root_slot];
            hist.tot_cnt = n_rows;
            match &mut hist.bins {
                HistBins::ScalarConst(feats_bins) => {
                    let g_tile = &mut self.g_tile_const[..n_rows];
                    let mut sg = 0.0f64;
                    for (d_slot, &idx) in g_tile.iter_mut().zip(rows.iter()) {
                        let g = gh_all[idx as usize * 2];
                        *d_slot = g;
                        sg += f64::from(g);
                    }
                    hist.tot_g[0] = sg;
                    hist.tot_h[0] = n_rows as f64;
                    let w0 = weights[0];
                    let lb = lam_eff[0];
                    let ps = w0 * sg * sg / (n_rows as f64 + lb);
                    let g_ro: &[f32] = g_tile;
                    let work = |fi: usize, feat_hist: &mut [Bin1Const; 256]| {
                        feat_hist.fill(Bin1Const::default());
                        let j = active_feats[fi];
                        let nb = d.n_bins[j];
                        if nb <= 1 {
                            return None;
                        }
                        let col = &d.bins[j * d.n..(j + 1) * d.n];
                        accum_scalar_const_h_tile(col, rows, g_ro, feat_hist);
                        scan_feat_scalar_const(feat_hist, &d.bin_mid_norm[j], sg, n_rows, j, nb, d.is_categorical[j], w0, lb, ps, cfg)
                    };
                    return if let Some(p) = pool {
                        p.par_map_chunks_mut(&mut feats_bins[..n_active], 1, |fi, sl| work(fi, &mut sl[0]))
                            .into_iter()
                            .fold(None, better_split)
                    } else {
                        feats_bins[..n_active]
                            .par_iter_mut()
                            .enumerate()
                            .map(|(fi, fh)| work(fi, fh))
                            .reduce(|| None, better_split)
                    };
                }
                HistBins::Scalar(feats_bins) => {
                    let gh_tile = &mut self.gh_tile_scalar[..n_rows];
                    let (mut sg, mut sh) = (0.0f64, 0.0f64);
                    for (d_slot, &idx) in gh_tile.iter_mut().zip(rows.iter()) {
                        let off = idx as usize * 2;
                        let g = gh_all[off];
                        let h = gh_all[off + 1];
                        *d_slot = [g, h];
                        sg += f64::from(g);
                        sh += f64::from(h);
                    }
                    hist.tot_g[0] = sg;
                    hist.tot_h[0] = sh;
                    let w0 = weights[0];
                    let lb = lam_eff[0];
                    let ps = w0 * sg * sg / (sh + lb);
                    let gh_ro: &[[f32; 2]] = gh_tile;
                    let work = |fi: usize, feat_hist: &mut [Bin1; 256]| {
                        feat_hist.fill(Bin1::default());
                        let j = active_feats[fi];
                        let nb = d.n_bins[j];
                        if nb <= 1 {
                            return None;
                        }
                        let col = &d.bins[j * d.n..(j + 1) * d.n];
                        accum_scalar_tile(col, rows, gh_ro, feat_hist);
                        scan_feat_scalar(feat_hist, &d.bin_mid_norm[j], sg, sh, n_rows, j, nb, d.is_categorical[j], w0, lb, ps, cfg)
                    };
                    return if let Some(p) = pool {
                        p.par_map_chunks_mut(&mut feats_bins[..n_active], 1, |fi, sl| work(fi, &mut sl[0]))
                            .into_iter()
                            .fold(None, better_split)
                    } else {
                        feats_bins[..n_active]
                            .par_iter_mut()
                            .enumerate()
                            .map(|(fi, fh)| work(fi, fh))
                            .reduce(|| None, better_split)
                    };
                }
                HistBins::Vector { .. } => unreachable!(),
            }
        }

        self.build_hist(root_slot, d, 0, n_rows, active_feats, gh_all);
        find_best_split(&self.hist_pool[root_slot], d, active_feats, out_dim, weights, lam_scales, cfg)
    }

    /// Fused smaller-child histogram build + in-place parent subtraction + split search for BOTH
    /// children in a single parallel feature pass (keeps both histograms L1/L2-hot and cuts
    /// barriers from 4 to 1). Returns `(small_best, large_best)`.
    #[allow(clippy::too_many_arguments)]
    fn build_sub_and_split(
        &mut self,
        parent_slot: usize,
        small_slot: usize,
        d: &BinnedData,
        start: usize,
        end: usize,
        active_feats: &[usize],
        gh_all: &[f32],
        weights: &[f64],
        lam_scales: &[f64],
        cfg: &Config,
        pool: Option<&SpinPool>,
    ) -> (Option<BestSplit>, Option<BestSplit>) {
        let n_rows = end - start;
        let n_active = active_feats.len();
        let n_threads = pool.map_or_else(|| rayon::current_num_threads().max(1), SpinPool::n_threads);
        let out_dim = self.out_dim;
        let dim = self.dim;
        let lam_eff: Vec<f64> = lam_scales.iter().map(|&sc| cfg.lambda_l2 * sc).collect();

        let can_fuse_scalar = !inner_seq()
            && out_dim == 1
            && n_rows >= 2048
            && n_rows.saturating_mul(n_active) >= 200_000
            && n_rows <= self.g_tile_const.len().max(self.gh_tile_scalar.len())
            && n_active >= 2 * n_threads;

        if can_fuse_scalar {
            let rows = &self.row_idx[start..end];
            let (parent_hist, small_hist) = pair_mut(&mut self.hist_pool, parent_slot, small_slot);
            small_hist.tot_cnt = n_rows;
            let large_cnt = parent_hist.tot_cnt - n_rows;
            parent_hist.tot_cnt = large_cnt;
            let w0 = weights[0];
            let lb = lam_eff[0];

            match (&mut parent_hist.bins, &mut small_hist.bins) {
                (HistBins::ScalarConst(p_bins), HistBins::ScalarConst(s_bins)) => {
                    let g_tile = &mut self.g_tile_const[..n_rows];
                    let mut s_g = 0.0f64;
                    for (d_slot, &idx) in g_tile.iter_mut().zip(rows.iter()) {
                        let g = gh_all[idx as usize * 2];
                        *d_slot = g;
                        s_g += f64::from(g);
                    }
                    let l_g = parent_hist.tot_g[0] - s_g;
                    small_hist.tot_g[0] = s_g;
                    small_hist.tot_h[0] = n_rows as f64;
                    parent_hist.tot_g[0] = l_g;
                    parent_hist.tot_h[0] = large_cnt as f64;
                    let s_ps = w0 * s_g * s_g / (n_rows as f64 + lb);
                    let l_ps = w0 * l_g * l_g / (large_cnt as f64 + lb);
                    let g_ro: &[f32] = g_tile;

                    let work = |fi: usize, pf: &mut [Bin1Const; 256], sf: &mut [Bin1Const; 256]| {
                        sf.fill(Bin1Const::default());
                        let j = active_feats[fi];
                        let nb = d.n_bins[j];
                        if nb <= 1 {
                            return (None, None);
                        }
                        let col = &d.bins[j * d.n..(j + 1) * d.n];
                        accum_scalar_const_h_tile(col, rows, g_ro, sf);
                        for b in 0..256 {
                            pf[b].g -= sf[b].g;
                            pf[b].cnt -= sf[b].cnt;
                        }
                        let is_cat = d.is_categorical[j];
                        let sp_s = scan_feat_scalar_const(sf, &d.bin_mid_norm[j], s_g, n_rows, j, nb, is_cat, w0, lb, s_ps, cfg);
                        let sp_l = scan_feat_scalar_const(pf, &d.bin_mid_norm[j], l_g, large_cnt, j, nb, is_cat, w0, lb, l_ps, cfg);
                        (sp_s, sp_l)
                    };
                    return if let Some(p) = pool {
                        p.par_map_zip_chunks_mut(&mut p_bins[..n_active], &mut s_bins[..n_active], 1, 1, |fi, pf, sf| {
                            work(fi, &mut pf[0], &mut sf[0])
                        })
                        .into_iter()
                        .fold((None, None), |a, b| (better_split(a.0, b.0), better_split(a.1, b.1)))
                    } else {
                        p_bins[..n_active]
                            .par_iter_mut()
                            .zip(s_bins[..n_active].par_iter_mut())
                            .enumerate()
                            .map(|(fi, (pf, sf))| work(fi, pf, sf))
                            .reduce(|| (None, None), |a, b| (better_split(a.0, b.0), better_split(a.1, b.1)))
                    };
                }
                (HistBins::Scalar(p_bins), HistBins::Scalar(s_bins)) => {
                    let gh_tile = &mut self.gh_tile_scalar[..n_rows];
                    let (mut s_g, mut s_h) = (0.0f64, 0.0f64);
                    for (d_slot, &idx) in gh_tile.iter_mut().zip(rows.iter()) {
                        let off = idx as usize * 2;
                        let g = gh_all[off];
                        let h = gh_all[off + 1];
                        *d_slot = [g, h];
                        s_g += f64::from(g);
                        s_h += f64::from(h);
                    }
                    let l_g = parent_hist.tot_g[0] - s_g;
                    let l_h = parent_hist.tot_h[0] - s_h;
                    small_hist.tot_g[0] = s_g;
                    small_hist.tot_h[0] = s_h;
                    parent_hist.tot_g[0] = l_g;
                    parent_hist.tot_h[0] = l_h;
                    let s_ps = w0 * s_g * s_g / (s_h + lb);
                    let l_ps = w0 * l_g * l_g / (l_h + lb);
                    let gh_ro: &[[f32; 2]] = gh_tile;

                    let work = |fi: usize, pf: &mut [Bin1; 256], sf: &mut [Bin1; 256]| {
                        sf.fill(Bin1::default());
                        let j = active_feats[fi];
                        let nb = d.n_bins[j];
                        if nb <= 1 {
                            return (None, None);
                        }
                        let col = &d.bins[j * d.n..(j + 1) * d.n];
                        accum_scalar_tile(col, rows, gh_ro, sf);
                        for b in 0..256 {
                            pf[b].g -= sf[b].g;
                            pf[b].h -= sf[b].h;
                            pf[b].cnt -= sf[b].cnt;
                        }
                        let is_cat = d.is_categorical[j];
                        let sp_s = scan_feat_scalar(sf, &d.bin_mid_norm[j], s_g, s_h, n_rows, j, nb, is_cat, w0, lb, s_ps, cfg);
                        let sp_l = scan_feat_scalar(pf, &d.bin_mid_norm[j], l_g, l_h, large_cnt, j, nb, is_cat, w0, lb, l_ps, cfg);
                        (sp_s, sp_l)
                    };
                    return if let Some(p) = pool {
                        p.par_map_zip_chunks_mut(&mut p_bins[..n_active], &mut s_bins[..n_active], 1, 1, |fi, pf, sf| {
                            work(fi, &mut pf[0], &mut sf[0])
                        })
                        .into_iter()
                        .fold((None, None), |a, b| (better_split(a.0, b.0), better_split(a.1, b.1)))
                    } else {
                        p_bins[..n_active]
                            .par_iter_mut()
                            .zip(s_bins[..n_active].par_iter_mut())
                            .enumerate()
                            .map(|(fi, (pf, sf))| work(fi, pf, sf))
                            .reduce(|| (None, None), |a, b| (better_split(a.0, b.0), better_split(a.1, b.1)))
                    };
                }
                _ => unreachable!(),
            }
        }

        // Vector fused path: fuse subtraction + both split scans directly into the last tile's feature pass.
        let stride = 2 * dim;
        let feat_floats = 256 * stride;
        let use_row_par_vec = n_active < 2 * n_threads
            && n_rows >= 16_384
            && n_active * feat_floats * 4 <= 512 * 1024;
        if !inner_seq()
            && out_dim > 1
            && !use_row_par_vec
            && n_rows >= 1024
            && n_rows.saturating_mul(n_active) >= 200_000
            && n_active >= 2
        {
            let rows = &self.row_idx[start..end];
            let tile_cap = (self.gh_tile_vec.len() / stride).max(1);
            let total_floats = n_active * feat_floats;
            let (parent_hist, small_hist) = pair_mut(&mut self.hist_pool, parent_slot, small_slot);
            small_hist.tot_g.fill(0.0);
            small_hist.tot_h.fill(0.0);
            small_hist.tot_cnt = n_rows;
            let large_cnt = parent_hist.tot_cnt - n_rows;

            if let (
                HistBins::Vector { gh: p_gh, cnt: p_cnt, .. },
                HistBins::Vector { gh: s_gh, cnt: s_cnt, .. },
            ) = (&mut parent_hist.bins, &mut small_hist.bins)
            {
                let mut t0 = 0usize;
                let mut tile_idx = 0usize;
                while t0 < n_rows {
                    let t1 = (t0 + tile_cap).min(n_rows);
                    let m = t1 - t0;
                    let is_last = t1 == n_rows;
                    let tile_rows = &rows[t0..t1];
                    let gh_tile = &mut self.gh_tile_vec[..m * stride];

                    if m >= 4096 {
                        const GATHER_CHUNK: usize = 2048;
                        let gather_work = |ci: usize, dst: &mut [f32]| {
                            let n_c = dst.len() / stride;
                            let src_rows = &tile_rows[ci * GATHER_CHUNK..ci * GATHER_CHUNK + n_c];
                            let mut sg = vec![0.0f64; out_dim];
                            let mut sh = vec![0.0f64; out_dim];
                            for (r, &idx) in src_rows.iter().enumerate() {
                                let soff = idx as usize * stride;
                                let src = &gh_all[soff..soff + stride];
                                dst[r * stride..(r + 1) * stride].copy_from_slice(src);
                                for b in 0..out_dim {
                                    sg[b] += f64::from(src[b]);
                                    sh[b] += f64::from(src[dim + b]);
                                }
                            }
                            (sg, sh)
                        };
                        let partials: Vec<(Vec<f64>, Vec<f64>)> = if let Some(p) = pool {
                            p.par_map_chunks_mut(gh_tile, GATHER_CHUNK * stride, gather_work)
                        } else {
                            gh_tile
                                .par_chunks_mut(GATHER_CHUNK * stride)
                                .enumerate()
                                .map(|(ci, dst)| gather_work(ci, dst))
                                .collect()
                        };
                        for (sg, sh) in partials {
                            for b in 0..out_dim {
                                small_hist.tot_g[b] += sg[b];
                                small_hist.tot_h[b] += sh[b];
                            }
                        }
                    } else {
                        for (r, &idx) in tile_rows.iter().enumerate() {
                            let soff = idx as usize * stride;
                            let src = &gh_all[soff..soff + stride];
                            gh_tile[r * stride..(r + 1) * stride].copy_from_slice(src);
                            for b in 0..out_dim {
                                small_hist.tot_g[b] += f64::from(src[b]);
                                small_hist.tot_h[b] += f64::from(src[dim + b]);
                            }
                        }
                    }

                    let gh_tile_ro: &[f32] = gh_tile;
                    if !is_last {
                        let miss_off = 255 * stride;
                        let work = |fi: usize, feat_gh: &mut [f32], feat_cnt: &mut [u32; 256]| {
                            let j = active_feats[fi];
                            let nb = d.n_bins[j];
                            if nb <= 1 {
                                return;
                            }
                            if tile_idx == 0 {
                                let nb_c = nb.min(255);
                                feat_gh[..nb_c * stride].fill(0.0);
                                feat_gh[miss_off..miss_off + stride].fill(0.0);
                                feat_cnt[..nb_c].fill(0);
                                feat_cnt[255] = 0;
                            }
                            let col = &d.bins[j * d.n..(j + 1) * d.n];
                            dispatch_accum_vec_tile(col, tile_rows, gh_tile_ro, stride, feat_cnt, feat_gh);
                        };
                        if let Some(p) = pool {
                            p.par_map_zip_chunks_mut(
                                &mut s_gh[..total_floats],
                                &mut s_cnt[..n_active],
                                feat_floats,
                                1,
                                |fi, fg, fc| work(fi, fg, &mut fc[0]),
                            );
                        } else {
                            s_gh[..total_floats]
                                .par_chunks_mut(feat_floats)
                                .zip(s_cnt[..n_active].par_iter_mut())
                                .enumerate()
                                .for_each(|(fi, (fg, fc))| work(fi, fg, fc));
                        }
                    } else {
                        parent_hist.tot_cnt = large_cnt;
                        for b in 0..out_dim {
                            parent_hist.tot_g[b] -= small_hist.tot_g[b];
                            parent_hist.tot_h[b] -= small_hist.tot_h[b];
                        }
                        let s_tg = small_hist.tot_g.as_slice();
                        let s_th = small_hist.tot_h.as_slice();
                        let l_tg = parent_hist.tot_g.as_slice();
                        let l_th = parent_hist.tot_h.as_slice();
                        let s_ps: f64 = (0..out_dim)
                            .map(|b| weights[b] * s_tg[b] * s_tg[b] / (s_th[b] + lam_eff[b]))
                            .sum();
                        let l_ps: f64 = (0..out_dim)
                            .map(|b| weights[b] * l_tg[b] * l_tg[b] / (l_th[b] + lam_eff[b]))
                            .sum();

                        let miss_off = 255 * stride;
                        let work = |fi: usize,
                                    pf_gh: &mut [f32],
                                    pf_cnt: &mut [u32; 256],
                                    sf_gh: &mut [f32],
                                    sf_cnt: &mut [u32; 256]| {
                            let j = active_feats[fi];
                            let nb = d.n_bins[j];
                            if nb <= 1 {
                                return (None, None);
                            }
                            let nb_c = nb.min(255);
                            let n_fl = nb_c * stride;
                            if tile_idx == 0 {
                                sf_gh[..n_fl].fill(0.0);
                                sf_gh[miss_off..miss_off + stride].fill(0.0);
                                sf_cnt[..nb_c].fill(0);
                                sf_cnt[255] = 0;
                            }
                            let col = &d.bins[j * d.n..(j + 1) * d.n];
                            dispatch_accum_vec_tile(col, tile_rows, gh_tile_ro, stride, sf_cnt, sf_gh);
                            for (p, &s) in pf_gh[..n_fl].iter_mut().zip(&sf_gh[..n_fl]) {
                                *p -= s;
                            }
                            for (p, &s) in pf_gh[miss_off..miss_off + stride].iter_mut().zip(&sf_gh[miss_off..miss_off + stride]) {
                                *p -= s;
                            }
                            for b in 0..nb_c {
                                pf_cnt[b] -= sf_cnt[b];
                            }
                            pf_cnt[255] -= sf_cnt[255];
                            let is_cat = d.is_categorical[j];
                            let sp_s = scan_feat_vector(
                                sf_gh, sf_cnt, dim, s_tg, s_th, n_rows, j, nb, is_cat, out_dim, weights, &lam_eff, s_ps, cfg,
                            );
                            let sp_l = scan_feat_vector(
                                pf_gh, pf_cnt, dim, l_tg, l_th, large_cnt, j, nb, is_cat, out_dim, weights, &lam_eff, l_ps, cfg,
                            );
                            (sp_s, sp_l)
                        };
                        return if let Some(p) = pool {
                            p.par_map_zip4_chunks_mut(
                                &mut p_gh[..total_floats],
                                &mut p_cnt[..n_active],
                                &mut s_gh[..total_floats],
                                &mut s_cnt[..n_active],
                                feat_floats,
                                1,
                                feat_floats,
                                1,
                                |fi, pg, pc, sg, sc| work(fi, pg, &mut pc[0], sg, &mut sc[0]),
                            )
                            .into_iter()
                            .fold((None, None), |a, b| (better_split(a.0, b.0), better_split(a.1, b.1)))
                        } else {
                            p_gh[..total_floats]
                                .par_chunks_mut(feat_floats)
                                .zip(p_cnt[..n_active].par_iter_mut())
                                .zip(
                                    s_gh[..total_floats]
                                        .par_chunks_mut(feat_floats)
                                        .zip(s_cnt[..n_active].par_iter_mut()),
                                )
                                .enumerate()
                                .map(|(fi, ((pg, pc), (sg, sc)))| work(fi, pg, pc, sg, sc))
                                .reduce(|| (None, None), |a, b| (better_split(a.0, b.0), better_split(a.1, b.1)))
                        };
                    }
                    t0 = t1;
                    tile_idx += 1;
                }
            }
        }

        // General fallback (small child nodes or row-parallel narrow feature sets).
        self.build_hist(small_slot, d, start, end, active_feats, gh_all);
        self.sub_hist(parent_slot, small_slot, active_feats, &d.n_bins);
        let sp_s = find_best_split(&self.hist_pool[small_slot], d, active_feats, out_dim, weights, lam_scales, cfg);
        let sp_l = find_best_split(&self.hist_pool[parent_slot], d, active_feats, out_dim, weights, lam_scales, cfg);
        (sp_s, sp_l)
    }
}

/// Sum gradients and Hessians in `f64` over `rows` from interleaved `gh_all`.
fn sum_gh_f64(rows: &[u32], gh_all: &[f32], out_dim: usize, dim: usize) -> (Vec<f64>, Vec<f64>) {
    const CHUNK: usize = 4096;
    let stride = 2 * dim;
    let sum_slice = |slice: &[u32]| -> (Vec<f64>, Vec<f64>) {
        let mut sg = vec![0.0f64; out_dim];
        let mut sh = vec![0.0f64; out_dim];
        for &idx in slice {
            let off = idx as usize * stride;
            let gs = &gh_all[off..off + out_dim];
            let hs = &gh_all[off + dim..off + dim + out_dim];
            for b in 0..out_dim {
                sg[b] += f64::from(gs[b]);
                sh[b] += f64::from(hs[b]);
            }
        }
        (sg, sh)
    };
    if rows.len() < CHUNK * 2 {
        sum_slice(rows)
    } else {
        let partials: Vec<(Vec<f64>, Vec<f64>)> = rows.par_chunks(CHUNK).map(sum_slice).collect();
        let mut sg = vec![0.0f64; out_dim];
        let mut sh = vec![0.0f64; out_dim];
        for (pg, ph) in partials {
            for b in 0..out_dim {
                sg[b] += pg[b];
                sh[b] += ph[b];
            }
        }
        (sg, sh)
    }
}

#[derive(Clone, Copy)]
struct LossFlags {
    is_logloss: bool,
    is_multiclass: bool,
    is_ordinal: bool,
}

impl LossFlags {
    fn from_loss(loss: &Loss) -> Self {
        Self {
            is_logloss: matches!(
                loss,
                Loss::BinaryLogLoss
                    | Loss::Tweedie { .. }
                    | Loss::Multiclass { .. }
                    | Loss::Softmax(_)
                    | Loss::HlGauss { .. }
                    | Loss::Ordinal(_)
                    | Loss::OrdinalWeighted { .. }
            ),
            is_multiclass: matches!(loss, Loss::Multiclass { .. }),
            is_ordinal: matches!(loss, Loss::Ordinal(_) | Loss::OrdinalWeighted { .. }),
        }
    }
}

fn scalar_row_loss(loss: &Loss, pred: f64, target: f64) -> f64 {
    match loss {
        Loss::L2 => {
            let e = pred - target;
            0.5 * e * e
        }
        Loss::PseudoHuber { delta } => {
            let e = pred - target;
            delta * delta * ((1.0 + (e / delta).powi(2)).sqrt() - 1.0)
        }
        Loss::Tweedie { power } => {
            let p = power.clamp(1.01, 1.99);
            let f = pred.clamp(-25.0, 25.0);
            let a = 2.0 - p;
            let b = 1.0 - p;
            (a * f).exp() / a + target.max(0.0) * (b * f).exp() / (p - 1.0)
        }
        Loss::BinaryLogLoss => {
            let softplus = if pred >= 0.0 {
                pred + (-pred).exp().ln_1p()
            } else {
                pred.exp().ln_1p()
            };
            softplus - target * pred
        }
        _ => 0.0,
    }
}

fn cholesky_quad_inv(l_mat: &[f64], p: usize, v: &[f64]) -> f64 {
    let mut z = [0.0f64; 16];
    let mut q = 0.0;
    for r in 0..p {
        let mut s = v[r];
        for t in 0..r {
            s -= l_mat[r * p + t] * z[t];
        }
        let zr = s / l_mat[r * p + r];
        z[r] = zr;
        q += zr * zr;
    }
    q
}

fn compute_slope_q_over_df(a_full: &[f64], rhs_full: &[f64], p: usize, lin_lam_sc: f64) -> f64 {
    let nf = p - 1;
    if nf == 0 {
        return 0.0;
    }
    let a00 = a_full[0];
    if a00 <= 1e-12 {
        return 0.0;
    }
    let mut a_s = vec![0.0; nf * nf];
    let mut r_s = vec![0.0; nf];
    for r in 0..nf {
        r_s[r] = rhs_full[1 + r] - a_full[(1 + r) * p] * rhs_full[0] / a00;
        for c in 0..nf {
            a_s[r * nf + c] =
                a_full[(1 + r) * p + (1 + c)] - a_full[(1 + r) * p] * a_full[1 + c] / a00;
        }
    }
    let mut w_s = r_s.clone();
    if cholesky_solve(&mut a_s, &mut w_s, nf).is_none() {
        return 0.0;
    }
    let q: f64 = r_s.iter().zip(&w_s).map(|(a, b)| a * b).sum();
    let mut tr_inv = 0.0;
    let mut e = [0.0f64; 16];
    for t in 0..nf {
        e[t] = 1.0;
        tr_inv += cholesky_quad_inv(&a_s, nf, &e[..nf]);
        e[t] = 0.0;
    }
    let df = (nf as f64 - lin_lam_sc * tr_inv).max(1e-6);
    (q / df).max(0.0)
}

/// Fit one leaf's output vector (constant or branch-feature linear model per output bin).
#[allow(clippy::too_many_arguments)]
fn fit_leaf(
    d: &BinnedData,
    rows: &[u32],
    branch_feats: &[usize],
    gh_all: &[f32],
    out_dim: usize,
    dim: usize,
    opt_tot_gh: Option<(&[f64], &[f64])>,
    opt_parent_val: Option<&[f64]>,
    lam_scales: &[f64],
    cfg: &Config,
    loss_flags: LossFlags,
    allow_linear: bool,
    need_gate_score: bool,
    inner_par: bool,
) -> LeafModel {
    let lam = cfg.lambda_l2;
    let ps = cfg.path_smooth.max(0.0);
    let (sum_g, sum_h) = match opt_tot_gh {
        Some((tg, th)) => (tg.to_vec(), th.to_vec()),
        None => sum_gh_f64(rows, gh_all, out_dim, dim),
    };
    let const_fallback: Vec<f64> = match opt_parent_val {
        Some(pv) if ps > 0.0 => (0..out_dim)
            .map(|b| cfg.lr * (-sum_g[b] + ps * pv[b]) / (sum_h[b] + lam * lam_scales[b] + ps))
            .collect(),
        _ => (0..out_dim)
            .map(|b| -cfg.lr * sum_g[b] / (sum_h[b] + lam * lam_scales[b]))
            .collect(),
    };
    let mut intercept = const_fallback.clone();

    let Some(lin_lam) = cfg.linear_lambda else {
        return LeafModel::constant(intercept);
    };
    if !allow_linear || branch_feats.is_empty() || rows.len() < cfg.min_data_in_leaf {
        return LeafModel::constant(intercept);
    }
    let mut feats: Vec<usize> = branch_feats.iter().copied().filter(|&f| !d.is_categorical[f]).collect();
    if feats.is_empty() {
        return LeafModel::constant(intercept);
    }
    feats.sort_unstable();
    feats.dedup();
    if feats.len() > 12 {
        feats.truncate(12);
    }
    let h_min_eff = if cfg.linear_safe && loss_flags.is_logloss {
        cfg.min_linear_hessian.max(8.0)
    } else {
        cfg.min_linear_hessian
    };
    let active_bins: Vec<usize> = (0..out_dim)
        .filter(|&b| sum_h[b] >= h_min_eff * lam_scales[b])
        .collect();
    if active_bins.is_empty() {
        return LeafModel::constant(intercept);
    }

    let stride = 2 * dim;
    let use_bin_mid = cfg.linear_bin_midpoints && !cfg.linear_raw_scale;

    // Hardened linear leaf path (Idea 1): non-missing leaf centering, degenerate feature drop,
    // Mallows leverage damping, non-L2 guards, and predict-time support clamping [s_lo, s_hi].
    if cfg.linear_safe && !cfg.linear_raw_scale {
        let mut kept: Vec<(usize, f64, f64)> = Vec::with_capacity(feats.len());
        for &f in &feats {
            let mut h_sum = 0.0;
            let mut hx_sum = 0.0;
            let mut min_x = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            for &idx_u32 in rows {
                let i = idx_u32 as usize;
                let bin = d.bins[f * d.n + i];
                if bin == MISSING_BIN {
                    continue;
                }
                let xv = if use_bin_mid {
                    f64::from(d.bin_mid_norm[f][bin as usize])
                } else {
                    f64::from(d.x_norm[f * d.n + i])
                };
                let off = i * stride;
                let hi = if active_bins.len() == 1 {
                    f64::from(gh_all[off + dim + active_bins[0]])
                } else {
                    let mut hs = 0.0;
                    for &b in &active_bins {
                        hs += f64::from(gh_all[off + dim + b]);
                    }
                    hs / active_bins.len() as f64
                };
                h_sum += hi;
                hx_sum += hi * xv;
                if xv < min_x {
                    min_x = xv;
                }
                if xv > max_x {
                    max_x = xv;
                }
            }
            if h_sum <= 1e-9 || (max_x - min_x) < 1e-6 {
                continue;
            }
            let x_bar = hx_sum / h_sum;
            let mut var_num = 0.0;
            for &idx_u32 in rows {
                let i = idx_u32 as usize;
                let bin = d.bins[f * d.n + i];
                if bin == MISSING_BIN {
                    continue;
                }
                let xv = if use_bin_mid {
                    f64::from(d.bin_mid_norm[f][bin as usize])
                } else {
                    f64::from(d.x_norm[f * d.n + i])
                };
                let off = i * stride;
                let hi = if active_bins.len() == 1 {
                    f64::from(gh_all[off + dim + active_bins[0]])
                } else {
                    let mut hs = 0.0;
                    for &b in &active_bins {
                        hs += f64::from(gh_all[off + dim + b]);
                    }
                    hs / active_bins.len() as f64
                };
                let dx = xv - x_bar;
                var_num += hi * dx * dx;
            }
            let var = var_num / h_sum;
            if var.sqrt() >= 1e-4 {
                kept.push((f, x_bar, var));
            }
        }
        if kept.is_empty() {
            return LeafModel::constant(intercept);
        }
        if kept.len() > 6 {
            kept.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
            kept.truncate(6);
            kept.sort_by_key(|&(f, _, _)| f);
        }
        let feats_s: Vec<usize> = kept.iter().map(|&(f, _, _)| f).collect();
        let x_bar_s: Vec<f64> = kept.iter().map(|&(_, xb, _)| xb).collect();
        let nf = feats_s.len();
        let p = nf + 1;
        let tri_len = p * (p + 1) / 2;
        let n_ab = active_bins.len();
        if rows.len() < p {
            return LeafModel::constant(intercept);
        }

        let mut a_tri_tot = vec![0.0f64; n_ab * tri_len];
        let mut rhs_tot = vec![0.0f64; n_ab * p];
        let mut phi = [0.0f64; 13];
        let mut phi_outer = [0.0f64; 91];
        phi[0] = 1.0;

        for &idx_u32 in rows {
            let i = idx_u32 as usize;
            for (t, &f) in feats_s.iter().enumerate() {
                let bin = d.bins[f * d.n + i];
                phi[1 + t] = if bin == MISSING_BIN {
                    0.0
                } else {
                    let xv = if use_bin_mid {
                        f64::from(d.bin_mid_norm[f][bin as usize])
                    } else {
                        f64::from(d.x_norm[f * d.n + i])
                    };
                    xv - x_bar_s[t]
                };
            }
            let mut ti = 0usize;
            for r in 0..p {
                let pr = phi[r];
                for c in r..p {
                    phi_outer[ti] = pr * phi[c];
                    ti += 1;
                }
            }
            let off = i * stride;
            for (ab, &b) in active_bins.iter().enumerate() {
                let gi = f64::from(gh_all[off + b]);
                let hi = f64::from(gh_all[off + dim + b]);
                let rb = &mut rhs_tot[ab * p..(ab + 1) * p];
                for r in 0..p {
                    rb[r] -= gi * phi[r];
                }
                let ab_tri = &mut a_tri_tot[ab * tri_len..(ab + 1) * tri_len];
                for t in 0..tri_len {
                    ab_tri[t] += hi * phi_outer[t];
                }
            }
        }

        let mut slopes = vec![0.0; out_dim * nf];
        let mut any_linear = false;
        let mut leaf_score = 0.0;

        if loss_flags.is_ordinal && out_dim > 1 {
            // Proportional-odds shared slope vector across all ordinal cutoffs.
            let mut a_s = vec![0.0; nf * nf];
            let mut r_s = vec![0.0; nf];
            let mut sc_sum = 0.0;
            for (ab, &b) in active_bins.iter().enumerate() {
                sc_sum += lam_scales[b];
                let src_tri = &a_tri_tot[ab * tri_len..(ab + 1) * tri_len];
                let mut ti = 0usize;
                for r in 0..p {
                    for c in r..p {
                        let v = src_tri[ti];
                        if r >= 1 && c >= 1 {
                            a_s[(r - 1) * nf + (c - 1)] += v;
                            if r != c {
                                a_s[(c - 1) * nf + (r - 1)] += v;
                            }
                        }
                        ti += 1;
                    }
                }
                let rb = &rhs_tot[ab * p..(ab + 1) * p];
                for t in 0..nf {
                    r_s[t] += rb[1 + t];
                }
            }
            for t in 0..nf {
                a_s[t * nf + t] += lin_lam * sc_sum;
            }
            if cholesky_solve(&mut a_s, &mut r_s, nf).is_some() {
                for t in 0..nf {
                    let s_shared = cfg.lr * r_s[t];
                    for b in 0..out_dim {
                        slopes[t * out_dim + b] = s_shared;
                    }
                }
                any_linear = true;
            }
        } else {
            let mut a = vec![0.0; p * p];
            let mut rhs_b = vec![0.0; p];
            for (ab, &b) in active_bins.iter().enumerate() {
                let sc = lam_scales[b];
                let src_tri = &a_tri_tot[ab * tri_len..(ab + 1) * tri_len];
                let mut ti = 0usize;
                for r in 0..p {
                    for c in r..p {
                        let v = src_tri[ti];
                        a[r * p + c] = v;
                        a[c * p + r] = v;
                        ti += 1;
                    }
                }
                a[0] += lam * sc;
                for t in 1..p {
                    a[t * p + t] += lin_lam * sc;
                }
                rhs_b.copy_from_slice(&rhs_tot[ab * p..(ab + 1) * p]);
                if need_gate_score && ab == 0 {
                    leaf_score = compute_slope_q_over_df(&a, &rhs_b, p, lin_lam * sc);
                }
                let mut a_chol = a.clone();
                if cholesky_solve(&mut a_chol, &mut rhs_b, p).is_some() {
                    // Exact weighted leverage check: l_i = h_i * phi_i^T A^{-1} phi_i.
                    let mut max_lev = 0.0f64;
                    for &idx_u32 in rows {
                        let i = idx_u32 as usize;
                        for (t, &f) in feats_s.iter().enumerate() {
                            let bin = d.bins[f * d.n + i];
                            phi[1 + t] = if bin == MISSING_BIN {
                                0.0
                            } else {
                                let xv = if use_bin_mid {
                                    f64::from(d.bin_mid_norm[f][bin as usize])
                                } else {
                                    f64::from(d.x_norm[f * d.n + i])
                                };
                                xv - x_bar_s[t]
                            };
                        }
                        let hi = f64::from(gh_all[i * stride + dim + b]);
                        let lev = hi * cholesky_quad_inv(&a_chol, p, &phi[..p]);
                        if lev > max_lev {
                            max_lev = lev;
                        }
                    }
                    if max_lev > 0.5 {
                        // One Mallows re-weighting step on slope normal equations only;
                        // keep intercept = const_fallback weighted by unclipped h_i.
                        let mut a_s = vec![0.0; nf * nf];
                        let mut r_s = vec![0.0; nf];
                        for &idx_u32 in rows {
                            let i = idx_u32 as usize;
                            for (t, &f) in feats_s.iter().enumerate() {
                                let bin = d.bins[f * d.n + i];
                                phi[1 + t] = if bin == MISSING_BIN {
                                    0.0
                                } else {
                                    let xv = if use_bin_mid {
                                        f64::from(d.bin_mid_norm[f][bin as usize])
                                    } else {
                                        f64::from(d.x_norm[f * d.n + i])
                                    };
                                    xv - x_bar_s[t]
                                };
                            }
                            let off = i * stride;
                            let gi = f64::from(gh_all[off + b]);
                            let hi = f64::from(gh_all[off + dim + b]);
                            let lev = hi * cholesky_quad_inv(&a_chol, p, &phi[..p]);
                            let u = if lev > 0.5 { 0.5 / lev } else { 1.0 };
                            let hw = u * hi;
                            let gw = u * gi;
                            for r in 0..nf {
                                r_s[r] -= gw * phi[1 + r];
                                for c in r..nf {
                                    a_s[r * nf + c] += hw * phi[1 + r] * phi[1 + c];
                                }
                            }
                        }
                        for r in 0..nf {
                            for c in (r + 1)..nf {
                                a_s[c * nf + r] = a_s[r * nf + c];
                            }
                            a_s[r * nf + r] += lin_lam * sc;
                        }
                        if cholesky_solve(&mut a_s, &mut r_s, nf).is_some() {
                            intercept[b] = const_fallback[b];
                            for t in 0..nf {
                                slopes[t * out_dim + b] = cfg.lr * r_s[t];
                            }
                            any_linear = true;
                        } else {
                            intercept[b] = cfg.lr * rhs_b[0];
                            for t in 0..nf {
                                slopes[t * out_dim + b] = cfg.lr * rhs_b[1 + t];
                            }
                            any_linear = true;
                        }
                    } else {
                        intercept[b] = cfg.lr * rhs_b[0];
                        for t in 0..nf {
                            slopes[t * out_dim + b] = cfg.lr * rhs_b[1 + t];
                        }
                        any_linear = true;
                    }
                }
            }
            if any_linear && loss_flags.is_multiclass && out_dim > 1 {
                for t in 0..nf {
                    let row_sl = &mut slopes[t * out_dim..(t + 1) * out_dim];
                    let mean_s: f64 = row_sl.iter().sum::<f64>() / out_dim as f64;
                    for v in row_sl.iter_mut() {
                        *v -= mean_s;
                    }
                }
            }
        }

        if !any_linear {
            return LeafModel::constant(intercept);
        }

        // Compute exact training-support clamp bounds [s_lo, s_hi] per output bin (no interior quantile clipping).
        let mut s_lo = vec![0.0; out_dim];
        let mut s_hi = vec![0.0; out_dim];
        for &b in &active_bins {
            let mut mn = f64::INFINITY;
            let mut mx = f64::NEG_INFINITY;
            for &idx_u32 in rows {
                let i = idx_u32 as usize;
                let mut s = 0.0;
                for (t, &f) in feats_s.iter().enumerate() {
                    let bin = d.bins[f * d.n + i];
                    if bin != MISSING_BIN {
                        let xv = if use_bin_mid {
                            f64::from(d.bin_mid_norm[f][bin as usize])
                        } else {
                            f64::from(d.x_norm[f * d.n + i])
                        };
                        s += slopes[t * out_dim + b] * (xv - x_bar_s[t]);
                    }
                }
                if s < mn {
                    mn = s;
                }
                if s > mx {
                    mx = s;
                }
            }
            let (mut lo, mut hi) = if mn.is_finite() && mx.is_finite() { (mn, mx) } else { (0.0, 0.0) };
            if loss_flags.is_logloss {
                lo = lo.max(-cfg.lr);
                hi = hi.min(cfg.lr);
                if lo > hi {
                    lo = 0.0;
                    hi = 0.0;
                }
            }
            s_lo[b] = lo;
            s_hi[b] = hi;
        }

        return LeafModel {
            intercept,
            const_fallback,
            features: feats_s,
            slopes,
            raw_scale: false,
            x_bar: x_bar_s,
            s_lo,
            s_hi,
            use_bin_mid,
            in_sample_score: leaf_score,
        };
    }

    let nf = feats.len();
    let p = nf + 1;
    let tri_len = p * (p + 1) / 2;
    let n_ab = active_bins.len();

    // Accumulate upper-triangle normal equations with outer row loop (gather phi and upper-triangle
    // products once per row across all active bins), chunk-parallelized deterministically on large leaves.
    const CHUNK: usize = 4096;
    let accum_chunk = |slice: &[u32]| -> (Vec<f64>, Vec<f64>, usize) {
        let mut a_tri = vec![0.0f64; n_ab * tri_len];
        let mut rhs = vec![0.0f64; n_ab * p];
        let mut n_valid = 0usize;
        let mut phi = [0.0f64; 13];
        let mut phi_outer = [0.0f64; 91];
        phi[0] = 1.0;

        for &idx_u32 in slice {
            let i = idx_u32 as usize;
            if cfg.linear_raw_scale {
                let mut nan_found = false;
                for (t, &f) in feats.iter().enumerate() {
                    let v = d.x_raw[f * d.n + i];
                    if !v.is_finite() {
                        nan_found = true;
                        break;
                    }
                    phi[1 + t] = f64::from(v);
                }
                if nan_found {
                    continue;
                }
            } else if use_bin_mid {
                for (t, &f) in feats.iter().enumerate() {
                    let bin = d.bins[f * d.n + i];
                    phi[1 + t] = f64::from(d.bin_mid_norm[f][bin as usize]);
                }
            } else {
                for (t, &f) in feats.iter().enumerate() {
                    phi[1 + t] = f64::from(d.x_norm[f * d.n + i]);
                }
            }
            n_valid += 1;
            let mut ti = 0usize;
            for r in 0..p {
                let pr = phi[r];
                for c in r..p {
                    phi_outer[ti] = pr * phi[c];
                    ti += 1;
                }
            }
            let off = i * stride;
            if n_ab == 1 {
                let b = active_bins[0];
                let gi = f64::from(gh_all[off + b]);
                let hi = f64::from(gh_all[off + dim + b]);
                for r in 0..p {
                    rhs[r] -= gi * phi[r];
                }
                for t in 0..tri_len {
                    a_tri[t] += hi * phi_outer[t];
                }
            } else {
                for (ab, &b) in active_bins.iter().enumerate() {
                    let gi = f64::from(gh_all[off + b]);
                    let hi = f64::from(gh_all[off + dim + b]);
                    let rb = &mut rhs[ab * p..(ab + 1) * p];
                    for r in 0..p {
                        rb[r] -= gi * phi[r];
                    }
                    let ab_tri = &mut a_tri[ab * tri_len..(ab + 1) * tri_len];
                    for t in 0..tri_len {
                        ab_tri[t] += hi * phi_outer[t];
                    }
                }
            }
        }
        (a_tri, rhs, n_valid)
    };

    let (a_tri_tot, rhs_tot, n_valid) = if !inner_par || rows.len() < CHUNK * 2 {
        accum_chunk(rows)
    } else {
        let partials: Vec<(Vec<f64>, Vec<f64>, usize)> =
            rows.par_chunks(CHUNK).map(accum_chunk).collect();
        let mut a_tri = vec![0.0f64; n_ab * tri_len];
        let mut rhs = vec![0.0f64; n_ab * p];
        let mut nv = 0usize;
        for (pa, pr, pnv) in partials {
            nv += pnv;
            for (dst, src) in a_tri.iter_mut().zip(&pa) {
                *dst += *src;
            }
            for (dst, src) in rhs.iter_mut().zip(&pr) {
                *dst += *src;
            }
        }
        (a_tri, rhs, nv)
    };

    if n_valid < p {
        return LeafModel::constant(intercept);
    }

    let mut slopes = vec![0.0; out_dim * nf];
    let mut a = vec![0.0; p * p];
    let mut rhs_b = vec![0.0; p];
    let mut any_linear = false;
    let mut leaf_score = 0.0;

    for (ab, &b) in active_bins.iter().enumerate() {
        let sc = lam_scales[b];
        let src_tri = &a_tri_tot[ab * tri_len..(ab + 1) * tri_len];
        let mut ti = 0usize;
        for r in 0..p {
            for c in r..p {
                let v = src_tri[ti];
                a[r * p + c] = v;
                a[c * p + r] = v;
                ti += 1;
            }
        }
        if cfg.linear_raw_scale {
            a[0] += 1e-9;
        } else {
            a[0] += lam * sc;
        }
        for t in 1..p {
            a[t * p + t] += lin_lam * sc;
        }
        rhs_b.copy_from_slice(&rhs_tot[ab * p..(ab + 1) * p]);
        if need_gate_score && ab == 0 {
            leaf_score = compute_slope_q_over_df(&a, &rhs_b, p, lin_lam * sc);
        }
        if cholesky_solve(&mut a, &mut rhs_b, p).is_some() {
            intercept[b] = cfg.lr * rhs_b[0];
            for t in 0..nf {
                slopes[t * out_dim + b] = cfg.lr * rhs_b[1 + t];
            }
            any_linear = true;
        }
    }
    if any_linear {
        LeafModel {
            intercept,
            const_fallback,
            features: feats,
            slopes,
            raw_scale: cfg.linear_raw_scale,
            x_bar: Vec::new(),
            s_lo: Vec::new(),
            s_hi: Vec::new(),
            use_bin_mid,
            in_sample_score: leaf_score,
        }
    } else {
        LeafModel::constant(intercept)
    }
}

struct PendingSplit {
    node_idx: usize,
    split: BestSplit,
}

impl PartialEq for PendingSplit {
    fn eq(&self, other: &Self) -> bool {
        self.split.gain == other.split.gain
    }
}
impl Eq for PendingSplit {}
impl PartialOrd for PendingSplit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for PendingSplit {
    fn cmp(&self, other: &Self) -> Ordering {
        self.split.gain.total_cmp(&other.split.gain)
    }
}

/// Per-phase wall-clock breakdown accumulated by [`Model::fit_with`] when `FitOptions::profile` is set.
#[derive(Clone, Copy, Debug, Default)]
pub struct FitProfile {
    pub grad_hess_s: f64,
    pub subsample_s: f64,
    pub hist_build_s: f64,
    pub hist_sub_s: f64,
    pub split_search_s: f64,
    pub row_partition_s: f64,
    pub fit_leaf_s: f64,
    pub tree_add_train_s: f64,
    pub valid_s: f64,
}

#[allow(clippy::too_many_arguments)]
fn grow_leafwise(
    d: &BinnedData,
    ws: &mut TrainWorkspace,
    n_rows: usize,
    active_feats: &[usize],
    gh_all: &[f32],
    out_dim: usize,
    dim: usize,
    weights: &[f64],
    lam_scales: &[f64],
    cfg: &Config,
    loss_flags: LossFlags,
    max_leaves: usize,
    max_depth: usize,
    allow_linear: bool,
    need_gate_score: bool,
    pool: Option<&SpinPool>,
    mut prof: Option<&mut FitProfile>,
) -> VectorTree {
    debug_assert!(d.k <= u16::MAX as usize && max_leaves * 2 < LEAF_SENTINEL as usize);
    let mut nodes = vec![SplitNode::placeholder()];
    let mut cat_masks: Vec<[u64; 4]> = Vec::new();
    let mut node_ranges: Vec<(usize, usize)> = vec![(0, n_rows)];
    let mut node_depth: Vec<usize> = vec![0];
    let mut node_branch: Vec<Vec<usize>> = vec![Vec::new()];

    let root_slot = ws.alloc_hist();
    let mut heap = BinaryHeap::new();
    let t0 = prof.is_some().then(Instant::now);
    if max_depth > 0 && max_leaves > 1 {
        if let Some(sp) = ws.build_and_split_root(root_slot, d, n_rows, active_feats, gh_all, weights, lam_scales, cfg, pool) {
            heap.push(PendingSplit { node_idx: 0, split: sp });
        }
    } else {
        ws.build_hist(root_slot, d, 0, n_rows, active_feats, gh_all);
    }
    if let (Some(p), Some(t)) = (prof.as_deref_mut(), t0) {
        p.hist_build_s += t.elapsed().as_secs_f64();
    }
    let mut node_hists: Vec<Option<usize>> = vec![Some(root_slot)];
    let mut node_totals: Vec<Option<(Vec<f64>, Vec<f64>)>> = vec![None];
    let ps = cfg.path_smooth.max(0.0);
    let mut node_val: Vec<Vec<f64>> = if ps > 0.0 {
        let rh = &ws.hist_pool[root_slot];
        vec![(0..out_dim)
            .map(|b| -rh.tot_g[b] / (rh.tot_h[b] + cfg.lambda_l2 * lam_scales[b]))
            .collect()]
    } else {
        Vec::new()
    };
    let mut node_parent_val: Vec<Option<Vec<f64>>> = if ps > 0.0 { vec![None] } else { Vec::new() };

    let mut cur_leaves = 1usize;
    while cur_leaves < max_leaves {
        let Some(PendingSplit { node_idx, split }) = heap.pop() else {
            break;
        };
        let parent_slot = node_hists[node_idx].take().unwrap();
        let (start, end) = node_ranges[node_idx];
        let t_part = prof.is_some().then(Instant::now);
        let col = &d.bins[split.feature * d.n..(split.feature + 1) * d.n];
        let mid = ws.partition_rows_split(col, start, end, &split, pool);
        if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_part) {
            p.row_partition_s += t.elapsed().as_secs_f64();
        }

        let depth = node_depth[node_idx] + 1;
        let need_child_hists = depth < max_depth && cur_leaves + 1 < max_leaves;
        // Fused build (smaller child) + in-place subtract (larger child) + split search for both;
        // on terminal splits, sum only the smaller child's totals and subtract from parent so
        // constant leaves need zero row scans in fit_leaf.
        let (l_slot, r_slot, l_tot, r_tot, l_split, r_split) = if need_child_hists {
            let l_len = mid - start;
            let r_len = end - mid;
            let small_slot = ws.alloc_hist();
            let t_hb = prof.is_some().then(Instant::now);
            let res = if l_len <= r_len {
                let (sp_s, sp_l) = ws.build_sub_and_split(
                    parent_slot, small_slot, d, start, mid, active_feats, gh_all, weights, lam_scales, cfg, pool,
                );
                (Some(small_slot), Some(parent_slot), None, None, sp_s, sp_l)
            } else {
                let (sp_s, sp_l) = ws.build_sub_and_split(
                    parent_slot, small_slot, d, mid, end, active_feats, gh_all, weights, lam_scales, cfg, pool,
                );
                (Some(parent_slot), Some(small_slot), None, None, sp_l, sp_s)
            };
            if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_hb) {
                p.hist_build_s += t.elapsed().as_secs_f64();
            }
            res
        } else {
            let t_fl = prof.is_some().then(Instant::now);
            let l_len = mid - start;
            let r_len = end - mid;
            let (l_tot, r_tot) = {
                let ph = &ws.hist_pool[parent_slot];
                if l_len <= r_len {
                    let (sg, sh) = sum_gh_f64(&ws.row_idx[start..mid], gh_all, out_dim, dim);
                    let lg: Vec<f64> = ph.tot_g.iter().zip(&sg).map(|(a, b)| a - b).collect();
                    let lh: Vec<f64> = ph.tot_h.iter().zip(&sh).map(|(a, b)| a - b).collect();
                    (Some((sg, sh)), Some((lg, lh)))
                } else {
                    let (sg, sh) = sum_gh_f64(&ws.row_idx[mid..end], gh_all, out_dim, dim);
                    let lg: Vec<f64> = ph.tot_g.iter().zip(&sg).map(|(a, b)| a - b).collect();
                    let lh: Vec<f64> = ph.tot_h.iter().zip(&sh).map(|(a, b)| a - b).collect();
                    (Some((lg, lh)), Some((sg, sh)))
                }
            };
            ws.free_hist(parent_slot);
            if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_fl) {
                p.fit_leaf_s += t.elapsed().as_secs_f64();
            }
            (None, None, l_tot, r_tot, None, None)
        };

        let mut child_branch = node_branch[node_idx].clone();
        child_branch.push(split.feature);

        let left_idx = nodes.len();
        let right_idx = left_idx + 1;
        nodes[node_idx] = if let Some(mask) = split.cat_mask {
            let mi = cat_masks.len();
            cat_masks.push(mask);
            SplitNode::cat_split(split.feature as u16, left_idx as u16, right_idx as u16, mi)
        } else {
            SplitNode::split(
                split.feature as u16,
                left_idx as u16,
                right_idx as u16,
                split.bin,
                split.missing_left,
            )
        };
        nodes.push(SplitNode::placeholder());
        nodes.push(SplitNode::placeholder());
        node_ranges.push((start, mid));
        node_ranges.push((mid, end));
        node_depth.push(depth);
        node_depth.push(depth);
        node_branch.push(child_branch.clone());
        node_branch.push(child_branch);
        node_hists.push(l_slot);
        node_hists.push(r_slot);
        node_totals.push(l_tot);
        node_totals.push(r_tot);
        if ps > 0.0 {
            let pval = node_val[node_idx].clone();
            let calc_val = |slot: Option<usize>, tot: &Option<(Vec<f64>, Vec<f64>)>| -> Vec<f64> {
                let (tg, th): (&[f64], &[f64]) = match (slot, tot.as_ref()) {
                    (Some(s), _) => (ws.hist_pool[s].tot_g.as_slice(), ws.hist_pool[s].tot_h.as_slice()),
                    (None, Some((g, h))) => (g.as_slice(), h.as_slice()),
                    _ => unreachable!(),
                };
                (0..out_dim)
                    .map(|b| (-tg[b] + ps * pval[b]) / (th[b] + cfg.lambda_l2 * lam_scales[b] + ps))
                    .collect()
            };
            let lv = calc_val(node_hists[left_idx], &node_totals[left_idx]);
            let rv = calc_val(node_hists[right_idx], &node_totals[right_idx]);
            node_val.push(lv);
            node_val.push(rv);
            node_parent_val.push(Some(pval.clone()));
            node_parent_val.push(Some(pval));
        }
        cur_leaves += 1;

        if let Some(sp) = l_split {
            heap.push(PendingSplit { node_idx: left_idx, split: sp });
        }
        if let Some(sp) = r_split {
            heap.push(PendingSplit { node_idx: right_idx, split: sp });
        }
    }

    let t_fl = prof.is_some().then(Instant::now);
    let mut leaf_nodes = Vec::with_capacity(cur_leaves);
    for idx in 0..nodes.len() {
        if nodes[idx].is_leaf() {
            let li = leaf_nodes.len();
            nodes[idx].right = li as u16;
            leaf_nodes.push(idx);
        }
    }
    let fast_const = cfg.linear_lambda.is_none() || !allow_linear;
    let leaves: LeafStore = if fast_const {
        let lam = cfg.lambda_l2;
        if out_dim == 1 {
            let mut vals = Vec::with_capacity(leaf_nodes.len());
            let lam0 = lam * lam_scales[0];
            for &idx in &leaf_nodes {
                let (g, h) = if let Some(slot) = node_hists[idx] {
                    let hs = &ws.hist_pool[slot];
                    (hs.tot_g[0], hs.tot_h[0])
                } else if let Some((tg, th)) = node_totals[idx].as_ref() {
                    (tg[0], th[0])
                } else {
                    let (start, end) = node_ranges[idx];
                    let (sg, sh) = sum_gh_f64(&ws.row_idx[start..end], gh_all, 1, dim);
                    (sg[0], sh[0])
                };
                let v = if ps > 0.0 {
                    if let Some(pv) = node_parent_val[idx].as_deref() {
                        cfg.lr * (-g + ps * pv[0]) / (h + lam0 + ps)
                    } else {
                        -cfg.lr * g / (h + lam0)
                    }
                } else {
                    -cfg.lr * g / (h + lam0)
                };
                vals.push(v);
            }
            LeafStore::ScalarConst(vals)
        } else {
            let mut vals = Vec::with_capacity(leaf_nodes.len() * out_dim);
            for &idx in &leaf_nodes {
                let opt_pv = if ps > 0.0 { node_parent_val[idx].as_deref() } else { None };
                let (sg_own, sh_own);
                let (sg, sh): (&[f64], &[f64]) = if let Some(slot) = node_hists[idx] {
                    let hs = &ws.hist_pool[slot];
                    (&hs.tot_g, &hs.tot_h)
                } else if let Some((tg, th)) = node_totals[idx].as_ref() {
                    (tg, th)
                } else {
                    let (start, end) = node_ranges[idx];
                    let (g, h) = sum_gh_f64(&ws.row_idx[start..end], gh_all, out_dim, dim);
                    sg_own = g;
                    sh_own = h;
                    (&sg_own, &sh_own)
                };
                for b in 0..out_dim {
                    let v = match opt_pv {
                        Some(pv) => cfg.lr * (-sg[b] + ps * pv[b]) / (sh[b] + lam * lam_scales[b] + ps),
                        None => -cfg.lr * sg[b] / (sh[b] + lam * lam_scales[b]),
                    };
                    vals.push(v);
                }
            }
            LeafStore::VecConst { out_dim, vals }
        }
    } else {
        let use_inner_par = pool.is_none();
        let fit_one = |&idx: &usize| {
            let (start, end) = node_ranges[idx];
            let opt_tot = node_hists[idx]
                .map(|slot| {
                    let hs = &ws.hist_pool[slot];
                    (hs.tot_g.as_slice(), hs.tot_h.as_slice())
                })
                .or_else(|| node_totals[idx].as_ref().map(|(g, h)| (g.as_slice(), h.as_slice())));
            let opt_pv = if ps > 0.0 {
                node_parent_val[idx].as_deref()
            } else {
                None
            };
            fit_leaf(
                d,
                &ws.row_idx[start..end],
                &node_branch[idx],
                gh_all,
                out_dim,
                dim,
                opt_tot,
                opt_pv,
                lam_scales,
                cfg,
                loss_flags,
                allow_linear,
                need_gate_score,
                use_inner_par,
            )
        };
        let raw_leaves: Vec<LeafModel> = if pool.is_none() && inner_seq() {
            leaf_nodes.iter().map(fit_one).collect()
        } else if let Some(p) = pool {
            p.par_map(leaf_nodes.len(), |li| fit_one(&leaf_nodes[li]))
        } else {
            leaf_nodes.par_iter().map(fit_one).collect()
        };
        if need_gate_score {
            LeafStore::General(raw_leaves)
        } else {
            LeafStore::from_leaves(raw_leaves, out_dim)
        }
    };
    ws.reset_hists();
    if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_fl) {
        p.fit_leaf_s += t.elapsed().as_secs_f64();
    }
    VectorTree::LeafWise { nodes, cat_masks, leaves }
}

#[allow(clippy::too_many_arguments)]
fn grow_oblivious(
    d: &BinnedData,
    ws: &mut TrainWorkspace,
    n_rows: usize,
    active_feats: &[usize],
    gh_all: &[f32],
    out_dim: usize,
    dim: usize,
    weights: &[f64],
    lam_scales: &[f64],
    cfg: &Config,
    loss_flags: LossFlags,
    depth: usize,
    allow_linear: bool,
    need_gate_score: bool,
) -> VectorTree {
    let lam = cfg.lambda_l2;
    let lam_eff: Vec<f64> = lam_scales.iter().map(|&sc| lam * sc).collect();
    let mut buckets: Vec<(usize, usize)> = vec![(0, n_rows)];
    let root_slot = ws.alloc_hist();
    ws.build_hist(root_slot, d, 0, n_rows, active_feats, gh_all);
    let mut hist_slots: Vec<usize> = vec![root_slot];
    let (mut features, mut bins, mut miss_lefts, mut cat_masks) = (
        Vec::with_capacity(depth),
        Vec::with_capacity(depth),
        Vec::with_capacity(depth),
        Vec::with_capacity(depth),
    );

    for level in 0..depth {
        let parent_scores: Vec<f64> = hist_slots
            .iter()
            .map(|&slot| {
                let hs = &ws.hist_pool[slot];
                (0..out_dim).map(|b| weights[b] * hs.tot_g[b] * hs.tot_g[b] / (hs.tot_h[b] + lam_eff[b])).sum()
            })
            .collect();
        let n_buckets = hist_slots.len();
        let pool_ref = &ws.hist_pool;
        let slots_ref = &hist_slots;

        let scan_feat = |fi: usize, j: usize| -> Option<BestSplit> {
            let nb = d.n_bins[j];
            if nb <= 1 {
                return None;
            }
            let is_cat = d.is_categorical[j];
            let mut best = BestSplit { gain: 1e-9, feature: j, bin: 0, missing_left: true, cat_mask: None };
            let mut found = false;

            // Build bin scan order: 0..nb for numeric; gradient-sorted active bins for categorical.
            let mut bin_order = [0u8; 255];
            let mut n_ord = nb;
            if !is_cat {
                for b in 0..nb {
                    bin_order[b] = b as u8;
                }
            } else {
                let mut ord_sc = [(0u8, 0usize, 0.0f64); 255];
                let mut m = 0usize;
                if out_dim == 1 {
                    for bin in 0..nb {
                        let (mut sg, mut sh, mut sc) = (0.0f64, 0.0f64, 0usize);
                        for &slot in slots_ref {
                            match &pool_ref[slot].bins {
                                HistBins::ScalarConst(fb) => {
                                    let e = fb[fi][bin];
                                    sg += f64::from(e.g);
                                    sh += e.cnt as f64;
                                    sc += e.cnt as usize;
                                }
                                HistBins::Scalar(fb) => {
                                    let e = fb[fi][bin];
                                    sg += f64::from(e.g);
                                    sh += f64::from(e.h);
                                    sc += e.cnt as usize;
                                }
                                _ => unreachable!(),
                            }
                        }
                        if sc > 0 {
                            ord_sc[m] = (bin as u8, sc, sg / (sh + cfg.cat_smooth));
                            m += 1;
                        }
                    }
                } else {
                    let stride = 2 * dim;
                    let feat_base = fi * 256 * stride;
                    let mut pooled_g = vec![0.0f64; nb * out_dim];
                    let mut pooled_h = vec![0.0f64; nb * out_dim];
                    let mut pooled_c = [0usize; 255];
                    for &slot in slots_ref {
                        if let HistBins::Vector { gh, cnt, .. } = &pool_ref[slot].bins {
                            for bin in 0..nb {
                                let c = cnt[fi][bin] as usize;
                                if c == 0 {
                                    continue;
                                }
                                pooled_c[bin] += c;
                                let boff = feat_base + bin * stride;
                                for b in 0..out_dim {
                                    pooled_g[bin * out_dim + b] += f64::from(gh[boff + b]);
                                    pooled_h[bin * out_dim + b] += f64::from(gh[boff + dim + b]);
                                }
                            }
                        }
                    }
                    let mut pivot_bin = 0usize;
                    let mut pivot_norm = -1.0f64;
                    for bin in 0..nb {
                        if pooled_c[bin] == 0 {
                            continue;
                        }
                        let mut nrm = 0.0;
                        for b in 0..out_dim {
                            let gb = pooled_g[bin * out_dim + b];
                            let hb = pooled_h[bin * out_dim + b];
                            nrm += weights[b] * gb * gb / (hb + cfg.cat_smooth);
                        }
                        if nrm > pivot_norm {
                            pivot_norm = nrm;
                            pivot_bin = bin;
                        }
                    }
                    let mut dir = vec![0.0f64; out_dim];
                    for b in 0..out_dim {
                        let gb = pooled_g[pivot_bin * out_dim + b];
                        let hb = pooled_h[pivot_bin * out_dim + b];
                        dir[b] = weights[b] * gb / (hb + cfg.cat_smooth);
                    }
                    for bin in 0..nb {
                        if pooled_c[bin] == 0 {
                            continue;
                        }
                        let mut sc = 0.0;
                        for b in 0..out_dim {
                            let gb = pooled_g[bin * out_dim + b];
                            let hb = pooled_h[bin * out_dim + b];
                            sc += dir[b] * gb / (hb + cfg.cat_smooth);
                        }
                        ord_sc[m] = (bin as u8, pooled_c[bin], sc);
                        m += 1;
                    }
                }
                if m <= 1 {
                    return None;
                }
                if m > MAX_CAT_SCAN {
                    ord_sc[..m].sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    m = MAX_CAT_SCAN;
                }
                ord_sc[..m].sort_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0)));
                for k in 0..m {
                    bin_order[k] = ord_sc[k].0;
                }
                n_ord = m;
            }
            let cat_extra = if is_cat && nb > 2 {
                cfg.cat_l2 + cfg.cat_l2_per_level * (n_ord as f64)
            } else {
                0.0
            };

            if out_dim == 1 {
                let mut gl = vec![0.0f64; n_buckets];
                let mut hl = vec![0.0f64; n_buckets];
                let mut cl = vec![0usize; n_buckets];
                let any_miss = slots_ref.iter().any(|&slot| match &pool_ref[slot].bins {
                    HistBins::ScalarConst(fb) => fb[fi][MISSING_BIN as usize].cnt > 0,
                    HistBins::Scalar(fb) => fb[fi][MISSING_BIN as usize].cnt > 0,
                    _ => unreachable!(),
                });
                let miss_dirs: &[bool] = if any_miss { &[true, false] } else { &[true] };
                let lb = lam_eff[0] + cat_extra;
                let w0 = weights[0];
                for &miss_left in miss_dirs {
                    gl.fill(0.0);
                    hl.fill(0.0);
                    cl.fill(0);
                    let mut mask = [0u64; 4];
                    if miss_left && any_miss {
                        cat_mask_set(&mut mask, MISSING_BIN);
                        for (v, &slot) in slots_ref.iter().enumerate() {
                            match &pool_ref[slot].bins {
                                HistBins::ScalarConst(fb) => {
                                    let m = fb[fi][MISSING_BIN as usize];
                                    cl[v] = m.cnt as usize;
                                    gl[v] = f64::from(m.g);
                                    hl[v] = m.cnt as f64;
                                }
                                HistBins::Scalar(fb) => {
                                    let m = fb[fi][MISSING_BIN as usize];
                                    cl[v] = m.cnt as usize;
                                    gl[v] = f64::from(m.g);
                                    hl[v] = f64::from(m.h);
                                }
                                _ => unreachable!(),
                            }
                        }
                    }
                    for pos in 0..(n_ord - 1) {
                        let bin = bin_order[pos] as usize;
                        if is_cat {
                            cat_mask_set(&mut mask, bin as u8);
                        }
                        let mut gain = 0.0;
                        let mut any_valid = false;
                        for (v, &slot) in slots_ref.iter().enumerate() {
                            let hs = &pool_ref[slot];
                            match &hs.bins {
                                HistBins::ScalarConst(fb) => {
                                    let e = fb[fi][bin];
                                    cl[v] += e.cnt as usize;
                                    gl[v] += f64::from(e.g);
                                    hl[v] += e.cnt as f64;
                                }
                                HistBins::Scalar(fb) => {
                                    let e = fb[fi][bin];
                                    cl[v] += e.cnt as usize;
                                    gl[v] += f64::from(e.g);
                                    hl[v] += f64::from(e.h);
                                }
                                _ => unreachable!(),
                            }
                            let cr = hs.tot_cnt - cl[v];
                            if cl[v] < cfg.min_data_in_leaf || cr < cfg.min_data_in_leaf {
                                continue;
                            }
                            let hr = (hs.tot_h[0] - hl[v]).max(0.0);
                            if hl[v] < cfg.min_child_weight || hr < cfg.min_child_weight {
                                continue;
                            }
                            let gr = hs.tot_g[0] - gl[v];
                            let ps = if cat_extra > 0.0 {
                                w0 * hs.tot_g[0] * hs.tot_g[0] / (hs.tot_h[0] + lb)
                            } else {
                                parent_scores[v]
                            };
                            gain += w0 * (gl[v] * gl[v] / (hl[v] + lb) + gr * gr / (hr + lb)) - ps;
                            any_valid = true;
                        }
                        if any_valid && gain > best.gain {
                            best = BestSplit {
                                gain,
                                feature: j,
                                bin: if is_cat { pos as u8 } else { bin as u8 },
                                missing_left: miss_left,
                                cat_mask: if is_cat { Some(mask) } else { None },
                            };
                            found = true;
                        }
                    }
                    // Exact 1-vs-rest scan for low-cardinality categoricals (3..=10) to avoid
                    // cross-bucket gradient cancellation at depth >= 1 without one-hot expansion.
                    if is_cat && (3..=10).contains(&n_ord) {
                        for pos in 1..n_ord {
                            let bin = bin_order[pos] as usize;
                            let mut ovr_mask = [0u64; 4];
                            if miss_left && any_miss {
                                cat_mask_set(&mut ovr_mask, MISSING_BIN);
                            }
                            cat_mask_set(&mut ovr_mask, bin as u8);
                            let mut gain = 0.0;
                            let mut any_valid = false;
                            for (v, &slot) in slots_ref.iter().enumerate() {
                                let hs = &pool_ref[slot];
                                let (mut cl_v, mut gl_v, mut hl_v) = (0usize, 0.0f64, 0.0f64);
                                match &hs.bins {
                                    HistBins::ScalarConst(fb) => {
                                        if miss_left && any_miss {
                                            let m = fb[fi][MISSING_BIN as usize];
                                            cl_v += m.cnt as usize;
                                            gl_v += f64::from(m.g);
                                            hl_v += m.cnt as f64;
                                        }
                                        let e = fb[fi][bin];
                                        cl_v += e.cnt as usize;
                                        gl_v += f64::from(e.g);
                                        hl_v += e.cnt as f64;
                                    }
                                    HistBins::Scalar(fb) => {
                                        if miss_left && any_miss {
                                            let m = fb[fi][MISSING_BIN as usize];
                                            cl_v += m.cnt as usize;
                                            gl_v += f64::from(m.g);
                                            hl_v += f64::from(m.h);
                                        }
                                        let e = fb[fi][bin];
                                        cl_v += e.cnt as usize;
                                        gl_v += f64::from(e.g);
                                        hl_v += f64::from(e.h);
                                    }
                                    _ => unreachable!(),
                                }
                                let cr = hs.tot_cnt - cl_v;
                                if cl_v < cfg.min_data_in_leaf || cr < cfg.min_data_in_leaf {
                                    continue;
                                }
                                let hr = (hs.tot_h[0] - hl_v).max(0.0);
                                if hl_v < cfg.min_child_weight || hr < cfg.min_child_weight {
                                    continue;
                                }
                                let gr = hs.tot_g[0] - gl_v;
                                let ps = if cat_extra > 0.0 {
                                    w0 * hs.tot_g[0] * hs.tot_g[0] / (hs.tot_h[0] + lb)
                                } else {
                                    parent_scores[v]
                                };
                                gain += w0 * (gl_v * gl_v / (hl_v + lb) + gr * gr / (hr + lb)) - ps;
                                any_valid = true;
                            }
                            if any_valid && gain > best.gain {
                                best = BestSplit {
                                    gain,
                                    feature: j,
                                    bin: pos as u8,
                                    missing_left: miss_left,
                                    cat_mask: Some(ovr_mask),
                                };
                                found = true;
                            }
                        }
                    }
                }
            } else {
                let stride = 2 * dim;
                let feat_base = fi * 256 * stride;
                let miss_off = feat_base + (MISSING_BIN as usize) * stride;
                let mut gl = vec![0.0f64; n_buckets * out_dim];
                let mut hl = vec![0.0f64; n_buckets * out_dim];
                let mut cl = vec![0usize; n_buckets];
                let any_miss = slots_ref.iter().any(|&slot| match &pool_ref[slot].bins {
                    HistBins::Vector { cnt, .. } => cnt[fi][MISSING_BIN as usize] > 0,
                    _ => unreachable!(),
                });
                let miss_dirs: &[bool] = if any_miss { &[true, false] } else { &[true] };
                for &miss_left in miss_dirs {
                    gl.fill(0.0);
                    hl.fill(0.0);
                    cl.fill(0);
                    let mut mask = [0u64; 4];
                    if miss_left && any_miss {
                        cat_mask_set(&mut mask, MISSING_BIN);
                        for (v, &slot) in slots_ref.iter().enumerate() {
                            if let HistBins::Vector { gh, cnt, .. } = &pool_ref[slot].bins {
                                cl[v] = cnt[fi][MISSING_BIN as usize] as usize;
                                for b in 0..out_dim {
                                    gl[v * out_dim + b] = f64::from(gh[miss_off + b]);
                                    hl[v * out_dim + b] = f64::from(gh[miss_off + dim + b]);
                                }
                            }
                        }
                    }
                    for pos in 0..(n_ord - 1) {
                        let bin = bin_order[pos] as usize;
                        if is_cat {
                            cat_mask_set(&mut mask, bin as u8);
                        }
                        let mut gain = 0.0;
                        let mut any_valid = false;
                        let boff = feat_base + bin * stride;
                        for (v, &slot) in slots_ref.iter().enumerate() {
                            let hs = &pool_ref[slot];
                            let voff = v * out_dim;
                            if let HistBins::Vector { gh, cnt, .. } = &hs.bins {
                                cl[v] += cnt[fi][bin] as usize;
                                for b in 0..out_dim {
                                    gl[voff + b] += f64::from(gh[boff + b]);
                                    hl[voff + b] += f64::from(gh[boff + dim + b]);
                                }
                            }
                            let cr = hs.tot_cnt - cl[v];
                            if cl[v] < cfg.min_data_in_leaf || cr < cfg.min_data_in_leaf {
                                continue;
                            }
                            let mut shl = 0.0;
                            let mut shr = 0.0;
                            let ps = if cat_extra > 0.0 {
                                (0..out_dim)
                                    .map(|b| weights[b] * hs.tot_g[b] * hs.tot_g[b] / (hs.tot_h[b] + lam_eff[b] + cat_extra))
                                    .sum()
                            } else {
                                parent_scores[v]
                            };
                            let mut sc = -ps;
                            for b in 0..out_dim {
                                let gr = hs.tot_g[b] - gl[voff + b];
                                let hr = (hs.tot_h[b] - hl[voff + b]).max(0.0);
                                shl += hl[voff + b];
                                shr += hr;
                                let lb = lam_eff[b] + cat_extra;
                                sc += weights[b] * (gl[voff + b] * gl[voff + b] / (hl[voff + b] + lb) + gr * gr / (hr + lb));
                            }
                            if shl >= cfg.min_child_weight && shr >= cfg.min_child_weight {
                                gain += sc;
                                any_valid = true;
                            }
                        }
                        if any_valid && gain > best.gain {
                            best = BestSplit {
                                gain,
                                feature: j,
                                bin: if is_cat { pos as u8 } else { bin as u8 },
                                missing_left: miss_left,
                                cat_mask: if is_cat { Some(mask) } else { None },
                            };
                            found = true;
                        }
                    }
                    // Exact 1-vs-rest scan for low-cardinality categoricals (3..=10) in vector
                    // oblivious trees to prevent cross-bucket gradient cancellation at depth >= 1.
                    if is_cat && (3..=10).contains(&n_ord) {
                        for pos in 1..n_ord {
                            let bin = bin_order[pos] as usize;
                            let mut ovr_mask = [0u64; 4];
                            if miss_left && any_miss {
                                cat_mask_set(&mut ovr_mask, MISSING_BIN);
                            }
                            cat_mask_set(&mut ovr_mask, bin as u8);
                            let mut gain = 0.0;
                            let mut any_valid = false;
                            let boff = feat_base + bin * stride;
                            for (v, &slot) in slots_ref.iter().enumerate() {
                                let hs = &pool_ref[slot];
                                let (mut shl, mut shr) = (0.0f64, 0.0f64);
                                let ps = if cat_extra > 0.0 {
                                    (0..out_dim)
                                        .map(|b| weights[b] * hs.tot_g[b] * hs.tot_g[b] / (hs.tot_h[b] + lam_eff[b] + cat_extra))
                                        .sum()
                                } else {
                                    parent_scores[v]
                                };
                                let mut sc = -ps;
                                if let HistBins::Vector { gh, cnt, .. } = &hs.bins {
                                    let cl_v = cnt[fi][bin] as usize
                                        + if miss_left && any_miss { cnt[fi][MISSING_BIN as usize] as usize } else { 0 };
                                    let cr = hs.tot_cnt - cl_v;
                                    if cl_v < cfg.min_data_in_leaf || cr < cfg.min_data_in_leaf {
                                        continue;
                                    }
                                    for b in 0..out_dim {
                                        let mut gl_b = f64::from(gh[boff + b]);
                                        let mut hl_b = f64::from(gh[boff + dim + b]);
                                        if miss_left && any_miss {
                                            gl_b += f64::from(gh[miss_off + b]);
                                            hl_b += f64::from(gh[miss_off + dim + b]);
                                        }
                                        let gr_b = hs.tot_g[b] - gl_b;
                                        let hr_b = (hs.tot_h[b] - hl_b).max(0.0);
                                        shl += hl_b;
                                        shr += hr_b;
                                        let lb = lam_eff[b] + cat_extra;
                                        sc += weights[b] * (gl_b * gl_b / (hl_b + lb) + gr_b * gr_b / (hr_b + lb));
                                    }
                                }
                                if shl >= cfg.min_child_weight && shr >= cfg.min_child_weight {
                                    gain += sc;
                                    any_valid = true;
                                }
                            }
                            if any_valid && gain > best.gain {
                                best = BestSplit {
                                    gain,
                                    feature: j,
                                    bin: pos as u8,
                                    missing_left: miss_left,
                                    cat_mask: Some(ovr_mask),
                                };
                                found = true;
                            }
                        }
                    }
                }
            }
            if found { Some(best) } else { None }
        };

        let best = if !inner_seq() && active_feats.len() >= 8 {
            active_feats
                .par_iter()
                .enumerate()
                .map(|(fi, &j)| scan_feat(fi, j))
                .reduce(|| None, better_split)
        } else {
            let mut b = None;
            for (fi, &j) in active_feats.iter().enumerate() {
                b = better_split(b, scan_feat(fi, j));
            }
            b
        };
        let Some(best) = best else {
            break;
        };
        features.push(best.feature);
        bins.push(best.bin);
        miss_lefts.push(best.missing_left);
        cat_masks.push(best.cat_mask);
        let col = &d.bins[best.feature * d.n..(best.feature + 1) * d.n];
        let mut next_buckets = Vec::with_capacity(buckets.len() * 2);
        let mut next_hists = Vec::with_capacity(buckets.len() * 2);
        let need_hists = level + 1 < depth;
        for ((start, end), parent_slot) in buckets.into_iter().zip(hist_slots.into_iter()) {
            let mid = ws.partition_rows_split(col, start, end, &best, None);
            if need_hists {
                let small_slot = ws.alloc_hist();
                if mid - start <= end - mid {
                    ws.build_hist(small_slot, d, start, mid, active_feats, gh_all);
                    if mid > start {
                        ws.sub_hist(parent_slot, small_slot, active_feats, &d.n_bins);
                    }
                    next_hists.push(small_slot);
                    next_hists.push(parent_slot);
                } else {
                    ws.build_hist(small_slot, d, mid, end, active_feats, gh_all);
                    if end > mid {
                        ws.sub_hist(parent_slot, small_slot, active_feats, &d.n_bins);
                    }
                    next_hists.push(parent_slot);
                    next_hists.push(small_slot);
                }
            } else {
                ws.free_hist(parent_slot);
            }
            next_buckets.push((start, mid));
            next_buckets.push((mid, end));
        }
        buckets = next_buckets;
        hist_slots = next_hists;
    }

    let fast_const = cfg.linear_lambda.is_none() || !allow_linear;
    let leaves: LeafStore = if fast_const {
        let lam = cfg.lambda_l2;
        if out_dim == 1 {
            let mut vals = Vec::with_capacity(buckets.len());
            let lam0 = lam * lam_scales[0];
            for (v, &(start, end)) in buckets.iter().enumerate() {
                let (g, h) = if let Some(&slot) = hist_slots.get(v) {
                    let hs = &ws.hist_pool[slot];
                    (hs.tot_g[0], hs.tot_h[0])
                } else {
                    let (sg, sh) = sum_gh_f64(&ws.row_idx[start..end], gh_all, 1, dim);
                    (sg[0], sh[0])
                };
                vals.push(-cfg.lr * g / (h + lam0));
            }
            LeafStore::ScalarConst(vals)
        } else {
            let mut vals = Vec::with_capacity(buckets.len() * out_dim);
            for (v, &(start, end)) in buckets.iter().enumerate() {
                let (sg_own, sh_own);
                let (sg, sh): (&[f64], &[f64]) = if let Some(&slot) = hist_slots.get(v) {
                    let hs = &ws.hist_pool[slot];
                    (&hs.tot_g, &hs.tot_h)
                } else {
                    let (g, h) = sum_gh_f64(&ws.row_idx[start..end], gh_all, out_dim, dim);
                    sg_own = g;
                    sh_own = h;
                    (&sg_own, &sh_own)
                };
                for b in 0..out_dim {
                    vals.push(-cfg.lr * sg[b] / (sh[b] + lam * lam_scales[b]));
                }
            }
            LeafStore::VecConst { out_dim, vals }
        }
    } else {
        let raw_leaves: Vec<LeafModel> = if inner_seq() {
            buckets
                .iter()
                .enumerate()
                .map(|(v, &(start, end))| {
                    let opt_tot = hist_slots.get(v).map(|&slot| {
                        let hs = &ws.hist_pool[slot];
                        (hs.tot_g.as_slice(), hs.tot_h.as_slice())
                    });
                    fit_leaf(d, &ws.row_idx[start..end], &features, gh_all, out_dim, dim, opt_tot, None, lam_scales, cfg, loss_flags, allow_linear, need_gate_score, true)
                })
                .collect()
        } else {
            buckets
                .par_iter()
                .enumerate()
                .map(|(v, &(start, end))| {
                    let opt_tot = hist_slots.get(v).map(|&slot| {
                        let hs = &ws.hist_pool[slot];
                        (hs.tot_g.as_slice(), hs.tot_h.as_slice())
                    });
                    fit_leaf(d, &ws.row_idx[start..end], &features, gh_all, out_dim, dim, opt_tot, None, lam_scales, cfg, loss_flags, allow_linear, need_gate_score, true)
                })
                .collect()
        };
        if need_gate_score {
            LeafStore::General(raw_leaves)
        } else {
            LeafStore::from_leaves(raw_leaves, out_dim)
        }
    };
    ws.reset_hists();
    VectorTree::Oblivious { feature: features, bin: bins, missing_left: miss_lefts, cat_masks, leaves }
}

/// Optional per-call data and instrumentation options for [`Model::fit_with`].
#[derive(Default)]
pub struct FitOptions<'a> {
    /// Per-row non-negative training weights (automatically normalized to mean 1.0 so
    /// `lambda_l2` and `min_child_weight` keep their scale).
    pub sample_weight: Option<&'a [f64]>,
    /// Optional validation set `(valid, y_valid)` for early stopping.
    pub valid: Option<(&'a BinnedData, &'a [f64])>,
    /// Optional per-row non-negative validation weights (`valid.n`) for early stopping.
    pub valid_weight: Option<&'a [f64]>,
    /// Caller-supplied initial training raw margins (`train.n * out_dim`). When set, the returned
    /// `Model` has `base = vec![0.0; out_dim]` so `predict_raw` returns the tree residual margin.
    pub init_tr: Option<&'a [f64]>,
    /// Caller-supplied initial validation raw margins (`valid.n * out_dim`).
    pub init_va: Option<&'a [f64]>,
    /// Optional per-phase wall-clock profiler accumulator.
    pub profile: Option<&'a mut FitProfile>,
    /// Optional per-leaf linear-vs-constant gating diagnostics accumulator.
    pub gate_diag: Option<&'a mut GateDiagnostics>,
    /// Optional wall-clock deadline checked at the start of each boosting round (after round 0).
    pub deadline: Option<Instant>,
}

impl Model {
    /// Fit one boosted ensemble, optionally early-stopping on `(valid, yv)`.
    pub fn fit(
        train: &BinnedData,
        y: &[f64],
        valid: Option<(&BinnedData, &[f64])>,
        loss: Loss,
        cfg: &Config,
    ) -> Model {
        Self::fit_with(train, y, FitOptions { valid, ..FitOptions::default() }, loss, cfg)
    }

    /// Fit one boosted ensemble with optional sample weights, validation set, initial raw margins,
    /// wall-clock profiler, or linear-gate diagnostics.
    pub fn fit_with(
        train: &BinnedData,
        y: &[f64],
        opts: FitOptions<'_>,
        loss: Loss,
        cfg: &Config,
    ) -> Model {
        fit_core_internal(
            train,
            y,
            opts.sample_weight,
            opts.init_tr,
            opts.valid,
            opts.valid_weight,
            opts.init_va,
            loss,
            cfg,
            opts.profile,
            opts.gate_diag,
            opts.deadline,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn fit_core_internal(
    train: &BinnedData,
    y: &[f64],
    sample_weight: Option<&[f64]>,
    init_tr: Option<&[f64]>,
    valid: Option<(&BinnedData, &[f64])>,
    valid_weight: Option<&[f64]>,
    init_va: Option<&[f64]>,
    loss: Loss,
    cfg: &Config,
    mut prof: Option<&mut FitProfile>,
    mut gate_diag: Option<&mut GateDiagnostics>,
    deadline: Option<Instant>,
) -> Model {
    let out_dim = loss.n_outputs();
    assert!(out_dim >= 1, "loss must have at least 1 output");
    let expected_y_tr = if matches!(loss, Loss::MultiL2 { .. }) { train.n * out_dim } else { train.n };
    assert_eq!(y.len(), expected_y_tr, "y length ({}) does not match expected length ({})", y.len(), expected_y_tr);
    if let Some((vd, yv)) = valid {
        let expected_y_va = if matches!(loss, Loss::MultiL2 { .. }) { vd.n * out_dim } else { vd.n };
        assert_eq!(yv.len(), expected_y_va, "valid y length ({}) does not match expected length ({})", yv.len(), expected_y_va);
        if let Some(vw) = valid_weight {
            assert_eq!(vw.len(), vd.n, "valid_weight length ({}) must equal valid.n ({})", vw.len(), vd.n);
        }
    }
    let dim = padded_dim(out_dim);
    let loss_flags = LossFlags::from_loss(&loss);
    let need_gate_score = out_dim == 1
        && cfg.linear_lambda.is_some()
        && (cfg.linear_gate != LinearGateMode::Off || gate_diag.is_some());
    let weights = loss.split_weights();
    let lam_scales = loss.lambda_scales();
    let norm_w: Option<Vec<f64>> = sample_weight.map(|sw| {
        assert_eq!(sw.len(), train.n, "sample_weight length must equal train.n");
        let sum: f64 = sw.iter().map(|&w| w.max(0.0)).sum();
        let scale = if sum > 1e-12 { train.n as f64 / sum } else { 1.0 };
        sw.iter().map(|&w| w.max(0.0) * scale).collect()
    });
    let const_hess = matches!(loss, Loss::L2) && norm_w.is_none();
    let base = if init_tr.is_some() {
        vec![0.0; out_dim]
    } else {
        loss.init_base(y)
    };
    let targets = loss.prepare_targets(y);
    let v_targets = valid.map(|(_, yv)| loss.prepare_targets(yv));

    let mut raw = if let Some(im) = init_tr {
        assert_eq!(im.len(), train.n * out_dim, "init_tr length must equal train.n * out_dim");
        im.to_vec()
    } else {
        let mut r = vec![0.0; train.n * out_dim];
        for i in 0..train.n {
            r[i * out_dim..(i + 1) * out_dim].copy_from_slice(&base);
        }
        r
    };
    let mut vraw = valid.map(|(vd, _)| {
        if let Some(im) = init_va {
            assert_eq!(im.len(), vd.n * out_dim, "init_va length must equal valid.n * out_dim");
            im.to_vec()
        } else {
            let mut vr = vec![0.0; vd.n * out_dim];
            for i in 0..vd.n {
                vr[i * out_dim..(i + 1) * out_dim].copy_from_slice(&base);
            }
            vr
        }
    });

    let per_class = cfg.per_class_trees && out_dim > 1;
    let mut gh = vec![0.0f32; train.n * 2 * dim];
    let mut gh_c = if per_class { vec![0.0f32; train.n * 2] } else { Vec::new() };
    let mut row_idx_saved = if per_class { Vec::with_capacity(train.n) } else { Vec::new() };
    let n_active_cap = if cfg.colsample >= 1.0 - 1e-12 {
        train.k
    } else {
        ((train.k as f64) * cfg.colsample).round().clamp(1.0, train.k as f64) as usize
    };
    let pool_cap = match cfg.tree_type {
        TreeType::LeafWise { max_leaves, .. } => max_leaves + 1,
        TreeType::Oblivious { depth } => (1usize << depth.saturating_sub(1)).max(2),
    };
    let mut ws = if per_class {
        TrainWorkspace::new(train.n, n_active_cap.max(1), pool_cap, 1, 1, false)
    } else {
        TrainWorkspace::new(train.n, n_active_cap.max(1), pool_cap, out_dim, dim, const_hess)
    };
    let spin_pool = if cfg.use_spin_pool {
        let nt = rayon::current_num_threads();
        if nt >= 2 { Some(SpinPool::new(nt)) } else { None }
    } else {
        None
    };
    let pool_ref = spin_pool.as_ref();

    let mut rng = Rng::new(cfg.seed);
    let mut trees = Vec::with_capacity(cfg.max_rounds);
    let mut best_loss = if let (Some(vr), Some(vt)) = (vraw.as_ref(), v_targets.as_ref()) {
        loss.eval_loss_prepared_weighted(vr, vt, valid_weight, pool_ref)
    } else {
        f64::INFINITY
    };
    let mut best_round = 0usize;
    let mut val_loss_curve = if valid.is_some() {
        let mut v = Vec::with_capacity(cfg.max_rounds + 1);
        v.push(best_loss);
        v
    } else {
        Vec::new()
    };
    let mut in_bag = if need_gate_score { vec![false; train.n] } else { Vec::new() };
    let mut oob_c_ema = 0.0f64;
    let mut oob_c_inited = false;

    for round in 0..cfg.max_rounds {
        if round > 0 && deadline.is_some_and(|dl| Instant::now() >= dl) {
            break;
        }
        let t_gh = prof.is_some().then(Instant::now);
        loss.grad_hess_into(&raw, &targets, norm_w.as_deref(), &mut gh, dim, pool_ref);
        if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_gh) {
            p.grad_hess_s += t.elapsed().as_secs_f64();
        }
        let t_sub = prof.is_some().then(Instant::now);
        rng.sample_subset_u32_into_pool(train.n, cfg.subsample, &mut ws.row_idx, pool_ref);
        let n_rows = ws.row_idx.len();
        if need_gate_score {
            in_bag.fill(false);
            for &ri in &ws.row_idx[..n_rows] {
                in_bag[ri as usize] = true;
            }
        }
        let allow_linear = round > 0;
        let mut tree = if per_class {
            row_idx_saved.clear();
            row_idx_saved.extend_from_slice(&ws.row_idx[..n_rows]);
            if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_sub) {
                p.subsample_s += t.elapsed().as_secs_f64();
            }
            let stride = 2 * dim;
            let mut class_trees = Vec::with_capacity(out_dim);
            for c in 0..out_dim {
                ws.row_idx.clear();
                ws.row_idx.extend_from_slice(&row_idx_saved);
                let active_feats = rng.sample_subset(train.k, cfg.colsample);
                for i in 0..train.n {
                    let off = i * stride;
                    gh_c[i * 2] = gh[off + c];
                    gh_c[i * 2 + 1] = gh[off + dim + c];
                }
                let wc = [weights[c]];
                let lc = [lam_scales[c]];
                let ct = match cfg.tree_type {
                    TreeType::LeafWise { max_leaves, max_depth } => grow_leafwise(
                        train,
                        &mut ws,
                        n_rows,
                        &active_feats,
                        &gh_c,
                        1,
                        1,
                        &wc,
                        &lc,
                        cfg,
                        loss_flags,
                        max_leaves,
                        max_depth,
                        allow_linear,
                        false,
                        pool_ref,
                        prof.as_deref_mut(),
                    ),
                    TreeType::Oblivious { depth } => grow_oblivious(
                        train,
                        &mut ws,
                        n_rows,
                        &active_feats,
                        &gh_c,
                        1,
                        1,
                        &wc,
                        &lc,
                        cfg,
                        loss_flags,
                        depth,
                        allow_linear,
                        false,
                    ),
                };
                class_trees.push(ct);
            }
            VectorTree::PerOutput(class_trees)
        } else {
            let active_feats = rng.sample_subset(train.k, cfg.colsample);
            if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_sub) {
                p.subsample_s += t.elapsed().as_secs_f64();
            }
            match cfg.tree_type {
                TreeType::LeafWise { max_leaves, max_depth } => grow_leafwise(
                    train,
                    &mut ws,
                    n_rows,
                    &active_feats,
                    &gh,
                    out_dim,
                    dim,
                    &weights,
                    &lam_scales,
                    cfg,
                    loss_flags,
                    max_leaves,
                    max_depth,
                    allow_linear,
                    need_gate_score,
                    pool_ref,
                    prof.as_deref_mut(),
                ),
                TreeType::Oblivious { depth } => grow_oblivious(
                    train,
                    &mut ws,
                    n_rows,
                    &active_feats,
                    &gh,
                    out_dim,
                    dim,
                    &weights,
                    &lam_scales,
                    cfg,
                    loss_flags,
                    depth,
                    allow_linear,
                    need_gate_score,
                ),
            }
        };
        if need_gate_score && allow_linear {
            let n_leaves = tree.leaves_mut().len();
            let mut d_oob = vec![0.0f64; n_leaves];
            let mut d_val = vec![0.0f64; n_leaves];
            if cfg.subsample < 1.0 - 1e-9 {
                for i in 0..train.n {
                    if in_bag[i] {
                        continue;
                    }
                    let li = tree.leaf_of_row(train, i);
                    let lf = &tree.leaves_mut()[li];
                    if lf.features.is_empty() {
                        continue;
                    }
                    let u_c = lf.const_fallback[0];
                    let u_l = lf.eval_scalar(train, i);
                    let lc = scalar_row_loss(&loss, raw[i] + u_c, y[i]);
                    let ll = scalar_row_loss(&loss, raw[i] + u_l, y[i]);
                    d_oob[li] += lc - ll;
                }
            }
            if let (Some((vd, yv)), Some(vr)) = (valid, vraw.as_ref()) {
                for i in 0..vd.n {
                    let li = tree.leaf_of_row(vd, i);
                    let lf = &tree.leaves_mut()[li];
                    if lf.features.is_empty() {
                        continue;
                    }
                    let u_c = lf.const_fallback[0];
                    let u_l = lf.eval_scalar(vd, i);
                    let lc = scalar_row_loss(&loss, vr[i] + u_c, yv[i]);
                    let ll = scalar_row_loss(&loss, vr[i] + u_l, yv[i]);
                    d_val[li] += lc - ll;
                }
            }
            let leaves = tree.leaves_mut();
            if let Some(diag) = gate_diag.as_deref_mut() {
                for li in 0..n_leaves {
                    if !leaves[li].features.is_empty() {
                        diag.n_leaves_eligible += 1;
                        diag.leaf_records.push((
                            round,
                            cfg.max_rounds,
                            leaves[li].in_sample_score,
                            d_oob[li],
                            d_val[li],
                        ));
                    }
                }
            }
            match cfg.linear_gate {
                LinearGateMode::Off => {
                    if let Some(diag) = gate_diag.as_deref_mut() {
                        for lf in leaves.iter() {
                            if !lf.features.is_empty() {
                                diag.n_leaves_kept_linear += 1;
                            }
                        }
                    }
                }
                LinearGateMode::OracleValid => {
                    for li in 0..n_leaves {
                        if !leaves[li].features.is_empty() {
                            if d_val[li] <= 0.0 {
                                leaves[li].make_constant();
                            } else if let Some(diag) = gate_diag.as_deref_mut() {
                                diag.n_leaves_kept_linear += 1;
                            }
                        }
                    }
                }
                LinearGateMode::PooledOob { ema_alpha } => {
                    const GRID: [f64; 6] = [0.0, 0.5, 1.0, 2.0, 4.0, f64::INFINITY];
                    let mut best_c = 0.0f64;
                    let mut best_gain = f64::NEG_INFINITY;
                    for &c in &GRID {
                        let mut g = 0.0;
                        for li in 0..n_leaves {
                            if !leaves[li].features.is_empty() && leaves[li].in_sample_score >= c {
                                g += d_oob[li];
                            }
                        }
                        if g > best_gain {
                            best_gain = g;
                            best_c = c;
                        }
                    }
                    let c_num = if best_c.is_finite() { best_c } else { 8.0 };
                    if !oob_c_inited {
                        oob_c_ema = c_num;
                        oob_c_inited = true;
                    } else {
                        oob_c_ema = (1.0 - ema_alpha) * oob_c_ema + ema_alpha * c_num;
                    }
                    let thresh = if oob_c_ema >= 6.0 { f64::INFINITY } else { oob_c_ema };
                    for li in 0..n_leaves {
                        if !leaves[li].features.is_empty() {
                            if leaves[li].in_sample_score < thresh {
                                leaves[li].make_constant();
                            } else if let Some(diag) = gate_diag.as_deref_mut() {
                                diag.n_leaves_kept_linear += 1;
                            }
                        }
                    }
                }
            }
            tree.compact_leaves(out_dim);
        }
        let t_add = prof.is_some().then(Instant::now);
        tree.add_all_pool(train, out_dim, &mut raw, pool_ref);
        if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_add) {
            p.tree_add_train_s += t.elapsed().as_secs_f64();
        }
        if let (Some((vd, _)), Some(vr), Some(vt)) = (valid, vraw.as_mut(), v_targets.as_ref()) {
            let t_v = prof.is_some().then(Instant::now);
            tree.add_all_pool(vd, out_dim, vr, pool_ref);
            let vl = loss.eval_loss_prepared_weighted(vr, vt, valid_weight, pool_ref);
            if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_v) {
                p.valid_s += t.elapsed().as_secs_f64();
            }
            val_loss_curve.push(vl);
            if vl < best_loss {
                best_loss = vl;
                best_round = round + 1;
            } else if round + 1 - best_round >= cfg.patience {
                trees.push(tree);
                break;
            }
        }
        trees.push(tree);
    }

    if valid.is_some() {
        trees.truncate(best_round);
        val_loss_curve.truncate(best_round + 1);
    }
    let mut m = Model {
        format_version: crate::ARTIFACT_FORMAT_VERSION,
        loss,
        base,
        trees,
        best_val_loss: best_loss,
        val_loss_curve,
        compiled: None,
    };
    m.compile_in_place();
    m
}

/// Offline histogram replay falsifier for `SplitGainMode`: runs `rounds` of standard constant-split
/// L2 boosting and replays each internal node's histogram under `alt_mode`, returning
/// `(row_weighted_feat_change_frac, row_weighted_split_change_frac, nodes_evaluated)`.
pub fn measure_split_change_rate(
    train: &BinnedData,
    y: &[f64],
    cfg: &Config,
    alt_mode: SplitGainMode,
    rounds: usize,
) -> (f64, f64, usize) {
    let mut base_cfg = cfg.clone();
    base_cfg.split_gain = SplitGainMode::Constant;
    let mut alt_cfg = cfg.clone();
    alt_cfg.split_gain = alt_mode;
    let loss = Loss::L2;
    let out_dim = 1usize;
    let dim = padded_dim(out_dim);
    let weights = vec![1.0];
    let lam_scales = vec![1.0];
    let base = loss.init_base(y);
    let targets = loss.prepare_targets(y);
    let mut raw = vec![base[0]; train.n];
    let mut gh = vec![0.0f32; train.n * 2 * dim];
    let (max_leaves, max_depth) = match cfg.tree_type {
        TreeType::LeafWise { max_leaves, max_depth } => (max_leaves, max_depth),
        TreeType::Oblivious { depth } => (1usize << depth, depth),
    };
    let mut ws = TrainWorkspace::new(train.n, train.k.max(1), max_leaves + 2, out_dim, dim, true);
    let mut rng = Rng::new(cfg.seed);
    let loss_flags = LossFlags::from_loss(&loss);

    let mut tot_row_w = 0.0f64;
    let mut feat_chg_w = 0.0f64;
    let mut split_chg_w = 0.0f64;
    let mut n_nodes = 0usize;

    for round in 0..rounds {
        loss.grad_hess_into(&raw, &targets, None, &mut gh, dim, None);
        rng.sample_subset_u32_into_pool(train.n, cfg.subsample, &mut ws.row_idx, None);
        let n_rows = ws.row_idx.len();
        let active_feats = rng.sample_subset(train.k, cfg.colsample);

        // Replay root + level-1..max_depth internal nodes along the constant-split leaf-wise tree.
        let root_slot = ws.alloc_hist();
        ws.build_hist(root_slot, train, 0, n_rows, &active_feats, &gh);
        let sp_c = find_best_split(&ws.hist_pool[root_slot], train, &active_feats, 1, &weights, &lam_scales, &base_cfg);
        let sp_a = find_best_split(&ws.hist_pool[root_slot], train, &active_feats, 1, &weights, &lam_scales, &alt_cfg);
        if let (Some(c), Some(a)) = (sp_c, sp_a) {
            let w = n_rows as f64;
            tot_row_w += w;
            n_nodes += 1;
            if c.feature != a.feature {
                feat_chg_w += w;
                split_chg_w += w;
            } else if c.bin != a.bin {
                split_chg_w += w;
            }
        }
        // Also sample child splits from the first split for deeper-node coverage.
        if let Some(c) = sp_c {
            let col = &train.bins[c.feature * train.n..(c.feature + 1) * train.n];
            let mid = ws.partition_rows_split(col, 0, n_rows, &c, None);
            for &(s, e) in &[(0usize, mid), (mid, n_rows)] {
                if e - s < 2 * cfg.min_data_in_leaf {
                    continue;
                }
                let slot = ws.alloc_hist();
                ws.build_hist(slot, train, s, e, &active_feats, &gh);
                let sc = find_best_split(&ws.hist_pool[slot], train, &active_feats, 1, &weights, &lam_scales, &base_cfg);
                let sa = find_best_split(&ws.hist_pool[slot], train, &active_feats, 1, &weights, &lam_scales, &alt_cfg);
                if let (Some(bc), Some(ba)) = (sc, sa) {
                    let w = (e - s) as f64;
                    tot_row_w += w;
                    n_nodes += 1;
                    if bc.feature != ba.feature {
                        feat_chg_w += w;
                        split_chg_w += w;
                    } else if bc.bin != ba.bin {
                        split_chg_w += w;
                    }
                }
                ws.free_hist(slot);
            }
        }
        ws.reset_hists();

        // Advance boosting trajectory using standard constant-split tree.
        let tree = grow_leafwise(
            train,
            &mut ws,
            n_rows,
            &active_feats,
            &gh,
            1,
            dim,
            &weights,
            &lam_scales,
            &base_cfg,
            loss_flags,
            max_leaves,
            max_depth,
            round > 0,
            false,
            None,
            None,
        );
        tree.add_all_pool(train, 1, &mut raw, None);
    }

    if tot_row_w > 0.0 {
        (feat_chg_w / tot_row_w, split_chg_w / tot_row_w, n_nodes)
    } else {
        (0.0, 0.0, 0)
    }
}

/// Distributional base model paired with an optional bounded-gradient GPD upper-tail excess head
/// for exceedances `y - u > 0` above a high cutoff `u = cuts[cut_idx]`.
///
/// When `E[y - u | y > u, x]` varies smoothly with `x` (predictable convex tails), the GPD head
/// extrapolates cleanly above the empirical top-bin ceiling. When tail excess is unpredictable
/// heavy-tailed noise, GPD's bounded gradient prevents outlier blowups and validation early
/// stopping reverts seamlessly to the base binned expectation.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TailExtrapolatedModel {
    #[cfg_attr(
        feature = "serde",
        serde(
            default = "crate::default_format_version",
            with = "crate::serde_util::format_version"
        )
    )]
    pub format_version: u32,
    pub base: Model,
    pub upper: Option<UpperTailHead>,
}

#[cfg(feature = "serde")]
impl TailExtrapolatedModel {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }

    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        let mut m: Self = serde_json::from_str(json)?;
        m.compile_in_place();
        Ok(m)
    }
}

impl TailExtrapolatedModel {
    pub fn compile_in_place(&mut self) {
        self.base.compile_in_place();
        if let Some(ref mut up) = self.upper {
            for fm in &mut up.fold_models {
                fm.compile_in_place();
            }
        }
    }

    pub(crate) fn collect_feature_masks(&self, used_mask: &mut [bool], lin_mask: &mut [bool]) {
        self.base.collect_feature_masks(used_mask, lin_mask);
        if let Some(ref up) = self.upper {
            for fm in &up.fold_models {
                fm.collect_feature_masks(used_mask, lin_mask);
            }
        }
    }

    pub(crate) fn compiled_predict_cost(&self) -> f64 {
        let mut c = self.base.compiled_predict_cost();
        if let Some(ref up) = self.upper {
            for fm in &up.fold_models {
                c += fm.compiled_predict_cost();
            }
        }
        c
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct UpperTailHead {
    pub cut_idx: usize,
    pub threshold: f64,
    pub fold_models: Vec<Model>,
    pub delta_mean: f64,
    pub tau: f64,
    pub z_norm: f64,
}

/// Compute per-row `(p_tail, tail_exc_base)` where `tail_exc_base = sum_{k > cut_idx} p_k * (mu_k - u)`.
fn base_tail_stats(loss: &Loss, tb: &TargetBins, raw: &[f64], cut_idx: usize, u: f64) -> (Vec<f64>, Vec<f64>) {
    let out_dim = loss.n_outputs();
    let n = raw.len() / out_dim;
    let b = tb.n_bins();
    let means = &tb.bin_means;
    let is_ordinal = matches!(loss, Loss::Ordinal(_) | Loss::OrdinalWeighted { .. });
    let mut p_tail = vec![0.0; n];
    let mut tail_exc = vec![0.0; n];
    for i in 0..n {
        let row = &raw[i * out_dim..(i + 1) * out_dim];
        if !is_ordinal {
            let mut mx = f64::NEG_INFINITY;
            for &v in row {
                if v > mx {
                    mx = v;
                }
            }
            let mut sum_e = 0.0;
            let mut pt = 0.0;
            let mut te = 0.0;
            for k in 0..b {
                let e = (row[k] - mx).exp();
                sum_e += e;
                if k > cut_idx {
                    pt += e;
                    te += e * (means[k] - u).max(0.0);
                }
            }
            let inv = 1.0 / sum_e;
            p_tail[i] = pt * inv;
            tail_exc[i] = te * inv;
        } else {
            let mut surv_buf = [0.0f64; 64];
            let mut surv_vec = if out_dim > 64 { vec![0.0f64; out_dim] } else { Vec::new() };
            let s: &mut [f64] = if out_dim <= 64 { &mut surv_buf[..out_dim] } else { &mut surv_vec };
            for k in 0..out_dim {
                s[k] = 1.0 / (1.0 + (-row[k].clamp(-25.0, 25.0)).exp());
            }
            isotonic_decreasing(s);
            let mut pt = 0.0;
            let mut te = 0.0;
            for k in (cut_idx + 1)..b {
                let pk = if k == 0 {
                    (1.0 - s[0]).max(0.0)
                } else if k < out_dim {
                    (s[k - 1] - s[k]).max(0.0)
                } else {
                    s[out_dim - 1].max(0.0)
                };
                pt += pk;
                te += pk * (means[k] - u).max(0.0);
            }
            p_tail[i] = pt;
            tail_exc[i] = te;
        }
    }
    (p_tail, tail_exc)
}

/// Fit convex 2-parameter GPD log-scale slope `(c, tau)` on centered out-of-fold predictions
/// `delta` against normalized exceedances `e_tilde = e / m0`, returning `(tau_hat, se)` where
/// `se` is the max of Huber-White sandwich SE and Fisher information SE.
fn fit_gpd_slope_and_se(e_tilde: &[f64], delta: &[f64], xi: f64) -> (f64, f64) {
    let n = e_tilde.len();
    let sum_d2: f64 = delta.iter().map(|&d| d * d).sum();
    if n < 10 || sum_d2 <= 1e-12 {
        return (0.0, f64::INFINITY);
    }
    let mut c = 0.0f64;
    let mut tau = 0.0f64;
    for _ in 0..25 {
        let (mut g0, mut g1) = (0.0, 0.0);
        let (mut h00, mut h01, mut h11) = (1e-8, 0.0, 1e-8);
        for i in 0..n {
            let eta = (c + tau * delta[i]).clamp(-20.0, 20.0);
            let r = e_tilde[i].max(1e-12) * (-eta).exp();
            let denom = 1.0 + xi * r;
            let gi = (1.0 - r) / denom;
            let hi = (1.0 + xi) * r / (denom * denom);
            let d = delta[i];
            g0 += gi;
            g1 += gi * d;
            h00 += hi;
            h01 += hi * d;
            h11 += hi * d * d;
        }
        let det = h00 * h11 - h01 * h01;
        if det <= 1e-18 || !det.is_finite() {
            break;
        }
        let dc = ((h11 * g0 - h01 * g1) / det).clamp(-1.0, 1.0);
        let dt = ((-h01 * g0 + h00 * g1) / det).clamp(-1.0, 1.0);
        c -= dc;
        tau -= dt;
        if dc.abs() + dt.abs() < 1e-9 {
            break;
        }
    }
    // Sandwich variance V = H_obs^{-1} B H_obs^{-1}, floored by Fisher variance (1 + 2*xi) / sum_d2.
    let (mut h00, mut h01, mut h11) = (1e-8, 0.0, 1e-8);
    let (mut b00, mut b01, mut b11) = (0.0, 0.0, 0.0);
    for i in 0..n {
        let eta = (c + tau * delta[i]).clamp(-20.0, 20.0);
        let r = e_tilde[i].max(1e-12) * (-eta).exp();
        let denom = 1.0 + xi * r;
        let gi = (1.0 - r) / denom;
        let hi = (1.0 + xi) * r / (denom * denom);
        let d = delta[i];
        h00 += hi;
        h01 += hi * d;
        h11 += hi * d * d;
        let g2 = gi * gi;
        b00 += g2;
        b01 += g2 * d;
        b11 += g2 * d * d;
    }
    let se_fish2 = (1.0 + 2.0 * xi) / sum_d2;
    let det = h00 * h11 - h01 * h01;
    let se_sand2 = if det > 1e-18 && det.is_finite() {
        // Row 1 of H^{-1} is [-h01/det, h00/det].
        let a = -h01 / det;
        let b = h00 / det;
        (a * a * b00 + 2.0 * a * b * b01 + b * b * b11).max(0.0)
    } else {
        f64::INFINITY
    };
    (tau, se_sand2.max(se_fish2).sqrt())
}

impl TailExtrapolatedModel {
    /// Fit a cross-fitted, James-Stein-shrunk GPD upper-tail refinement on top of an already-fitted
    /// distributional `base` model.
    ///
    /// Picks the highest bin cut `u = cuts[cut_idx]` with at least `min_exceed` training rows
    /// strictly above `u`, cross-fits 5 constant-leaf Fisher-Hessian GPD log-scale models on the
    /// base-normalized exceedances `e_i / m0(x_i)`, shrinks the out-of-fold slope via positive-part
    /// James-Stein (`tau* = clamp(tau_hat * (1 - 1/z^2)_+, 0, 1)`), and normalizes without `y` so
    /// aggregate tail mass is preserved. When `tau* == 0`, `upper` is `None` (bit-identical to `base`).
    pub fn fit_on_base(
        base: Model,
        train: &BinnedData,
        y_tr: &[f64],
        valid: Option<(&BinnedData, &[f64])>,
        min_exceed: usize,
        seed: u64,
    ) -> Self {
        Self::fit_on_base_rounds(base, train, y_tr, valid, min_exceed, None, seed)
    }

    /// Same as `fit_on_base`, with an optional fixed boosting-round count per cross-fit fold
    /// (defaults to 100 rounds at lr 0.05).
    pub fn fit_on_base_rounds(
        base: Model,
        train: &BinnedData,
        y_tr: &[f64],
        _valid: Option<(&BinnedData, &[f64])>,
        min_exceed: usize,
        gpd_rounds: Option<usize>,
        seed: u64,
    ) -> Self {
        let Some(tb) = base.loss.target_bins().cloned() else {
            return Self { format_version: crate::ARTIFACT_FORMAT_VERSION, base, upper: None };
        };
        if tb.cuts.is_empty() {
            return Self { format_version: crate::ARTIFACT_FORMAT_VERSION, base, upper: None };
        }
        // Pick the highest cutoff with >= min_exceed positive exceedances in train.
        let mut chosen: Option<(usize, f64, Vec<usize>, Vec<f64>)> = None;
        for cidx in (0..tb.cuts.len()).rev() {
            let u = tb.cuts[cidx];
            let mut rows = Vec::new();
            let mut exc = Vec::new();
            for (i, &v) in y_tr.iter().enumerate() {
                if v > u + 1e-12 {
                    rows.push(i);
                    exc.push(v - u);
                }
            }
            if rows.len() >= min_exceed {
                chosen = Some((cidx, u, rows, exc));
                break;
            }
        }
        let Some((cut_idx, threshold, tr_rows, tr_exc)) = chosen else {
            return Self { format_version: crate::ARTIFACT_FORMAT_VERSION, base, upper: None };
        };
        let n_exc = tr_rows.len();
        if n_exc < 25 {
            return Self { format_version: crate::ARTIFACT_FORMAT_VERSION, base, upper: None };
        }

        // Compute base model's implied conditional excess m0(x) on all training rows so tau = 0 is nested.
        let base_raw_tr = base.predict_raw(train);
        let (p_tail_tr, tail_exc_tr) = base_tail_stats(&base.loss, &tb, &base_raw_tr, cut_idx, threshold);
        let fallback_m0 = (tb.bin_means[tb.n_bins() - 1] - threshold).max(1e-9);
        let e_tilde: Vec<f64> = tr_rows
            .iter()
            .zip(&tr_exc)
            .map(|(&ri, &e)| {
                let m0 = if p_tail_tr[ri] > 1e-12 {
                    (tail_exc_tr[ri] / p_tail_tr[ri]).max(1e-9)
                } else {
                    fallback_m0
                };
                (e / m0).max(1e-12)
            })
            .collect();

        let d_tr_e = train.subset_rows(&tr_rows);
        let xi = estimate_gpd_xi(&tr_exc);
        let gpd_loss = Loss::GpdScale { xi };
        let rounds = gpd_rounds.unwrap_or(100);
        let min_leaf = (n_exc / 20).clamp(20, 50).min((n_exc / 3).max(5));
        let gpd_cfg = Config {
            tree_type: TreeType::LeafWise { max_leaves: 6, max_depth: 3 },
            lr: 0.05,
            max_rounds: rounds,
            patience: rounds,
            lambda_l2: 5.0,
            min_child_weight: 2.0,
            min_data_in_leaf: min_leaf,
            subsample: 0.85,
            colsample: 0.85,
            linear_lambda: None,
            linear_raw_scale: false,
            min_linear_hessian: 10.0,
            use_spin_pool: false,
            seed,
            ..Config::default()
        };

        // 5-fold cross-fit on exceedance rows.
        const K_FOLDS: usize = 5;
        let mut perm: Vec<usize> = (0..n_exc).collect();
        let mut rng = Rng::new(seed ^ 0x9E37_79B9_7F4A_7C15);
        for i in (1..n_exc).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            perm.swap(i, j);
        }
        let mut fold_id = vec![0usize; n_exc];
        for (pos, &idx) in perm.iter().enumerate() {
            fold_id[idx] = pos % K_FOLDS;
        }

        let mut fold_models = Vec::with_capacity(K_FOLDS);
        let mut oof_f = vec![0.0; n_exc];
        for f in 0..K_FOLDS {
            let mut f_tr = Vec::with_capacity(n_exc * 4 / 5 + 1);
            let mut f_va = Vec::with_capacity(n_exc / 5 + 1);
            let mut y_f_tr = Vec::with_capacity(n_exc * 4 / 5 + 1);
            for i in 0..n_exc {
                if fold_id[i] == f {
                    f_va.push(i);
                } else {
                    f_tr.push(i);
                    y_f_tr.push(e_tilde[i]);
                }
            }
            let d_f_tr = d_tr_e.subset_rows(&f_tr);
            let d_f_va = d_tr_e.subset_rows(&f_va);
            let mut cf = gpd_cfg.clone();
            cf.seed = seed.wrapping_add((f as u64 + 1) * 1009);
            let m = Model::fit(&d_f_tr, &y_f_tr, None, gpd_loss.clone(), &cf);
            let p_va = m.predict_raw(&d_f_va);
            for (&idx, &val) in f_va.iter().zip(&p_va) {
                oof_f[idx] = val;
            }
            fold_models.push(m);
        }

        let delta_mean = oof_f.iter().sum::<f64>() / n_exc as f64;
        let delta_oof: Vec<f64> = oof_f.iter().map(|&v| v - delta_mean).collect();
        let (tau_hat, se) = fit_gpd_slope_and_se(&e_tilde, &delta_oof, xi);
        if !tau_hat.is_finite() || tau_hat <= 0.0 || !se.is_finite() || se <= 1e-12 {
            return Self { format_version: crate::ARTIFACT_FORMAT_VERSION, base, upper: None };
        }
        let z = tau_hat / se;
        let shrink = (1.0 - 1.0 / (z * z)).max(0.0);
        let tau = (tau_hat * shrink).clamp(0.0, 1.0);
        if tau <= 1e-6 {
            return Self { format_version: crate::ARTIFACT_FORMAT_VERSION, base, upper: None };
        }

        // Y-free mass-preserving normalizer over all training rows.
        let mut delta_tr = vec![0.0; train.n];
        let inv_k = 1.0 / fold_models.len() as f64;
        for m in &fold_models {
            let pr = m.predict_raw(train);
            for i in 0..train.n {
                delta_tr[i] += pr[i] * inv_k;
            }
        }
        let mut num = 0.0;
        let mut den = 0.0;
        for i in 0..train.n {
            let te = tail_exc_tr[i];
            if te > 0.0 {
                let d = delta_tr[i] - delta_mean;
                num += te * (tau * d).clamp(-20.0, 20.0).exp();
                den += te;
            }
        }
        let z_norm = num / den.max(1e-12);
        if den <= 1e-12 || !z_norm.is_finite() || z_norm <= 1e-12 {
            return Self { format_version: crate::ARTIFACT_FORMAT_VERSION, base, upper: None };
        }

        Self {
            format_version: crate::ARTIFACT_FORMAT_VERSION,
            base,
            upper: Some(UpperTailHead { cut_idx, threshold, fold_models, delta_mean, tau, z_norm }),
        }
    }

    pub fn predict(&self, d: &BinnedData) -> Vec<f64> {
        let Some(up) = &self.upper else {
            return self.base.predict(d);
        };
        let Some(tb) = self.base.loss.target_bins() else {
            return self.base.predict(d);
        };
        let raw = self.base.predict_raw(d);
        let mut delta = vec![0.0; d.n];
        let inv_k = 1.0 / up.fold_models.len() as f64;
        for m in &up.fold_models {
            let pr = m.predict_raw(d);
            for i in 0..d.n {
                delta[i] += pr[i] * inv_k;
            }
        }
        let out_dim = self.base.loss.n_outputs();
        let b = tb.n_bins();
        let means = &tb.bin_means;
        let cut_idx = up.cut_idx;
        let u = up.threshold;
        let tau = up.tau;
        let delta_mean = up.delta_mean;
        let inv_z = 1.0 / up.z_norm;
        let is_ordinal = matches!(
            self.base.loss,
            Loss::Ordinal(_) | Loss::OrdinalWeighted { .. }
        );

        let eval_row = |(row, &dg): (&[f64], &f64)| -> f64 {
            let mult = (tau * (dg - delta_mean)).clamp(-20.0, 20.0).exp() * inv_z;
            if !is_ordinal {
                let mut mx = f64::NEG_INFINITY;
                for &v in row {
                    if v > mx {
                        mx = v;
                    }
                }
                let mut sum_e = 0.0;
                let mut body_num = 0.0;
                let mut tail_p_num = 0.0;
                let mut tail_exc_num = 0.0;
                for k in 0..b {
                    let e = (row[k] - mx).exp();
                    sum_e += e;
                    if k <= cut_idx {
                        body_num += e * means[k];
                    } else {
                        tail_p_num += e;
                        tail_exc_num += e * (means[k] - u).max(0.0);
                    }
                }
                (body_num + tail_p_num * u + tail_exc_num * mult) / sum_e
            } else if out_dim <= 64 {
                let mut surv = [0.0f64; 64];
                let s = &mut surv[..out_dim];
                for k in 0..out_dim {
                    s[k] = 1.0 / (1.0 + (-row[k].clamp(-25.0, 25.0)).exp());
                }
                isotonic_decreasing(s);
                let mut body_acc = (1.0 - s[0]).max(0.0) * means[0];
                let mut p_tail = 0.0;
                let mut tail_exc = 0.0;
                for k in 1..out_dim {
                    let pk = (s[k - 1] - s[k]).max(0.0);
                    if k <= cut_idx {
                        body_acc += pk * means[k];
                    } else {
                        p_tail += pk;
                        tail_exc += pk * (means[k] - u).max(0.0);
                    }
                }
                let pl = s[out_dim - 1].max(0.0);
                if out_dim <= cut_idx {
                    body_acc += pl * means[out_dim];
                } else {
                    p_tail += pl;
                    tail_exc += pl * (means[out_dim] - u).max(0.0);
                }
                body_acc + p_tail * u + tail_exc * mult
            } else {
                let mut surv = vec![0.0f64; out_dim];
                for k in 0..out_dim {
                    surv[k] = 1.0 / (1.0 + (-row[k].clamp(-25.0, 25.0)).exp());
                }
                isotonic_decreasing(&mut surv);
                let mut body_acc = (1.0 - surv[0]).max(0.0) * means[0];
                let mut p_tail = 0.0;
                let mut tail_exc = 0.0;
                for k in 1..out_dim {
                    let pk = (surv[k - 1] - surv[k]).max(0.0);
                    if k <= cut_idx {
                        body_acc += pk * means[k];
                    } else {
                        p_tail += pk;
                        tail_exc += pk * (means[k] - u).max(0.0);
                    }
                }
                let pl = surv[out_dim - 1].max(0.0);
                if out_dim <= cut_idx {
                    body_acc += pl * means[out_dim];
                } else {
                    p_tail += pl;
                    tail_exc += pl * (means[out_dim] - u).max(0.0);
                }
                body_acc + p_tail * u + tail_exc * mult
            }
        };

        if d.n >= 2048 {
            raw.par_chunks_exact(out_dim).zip(delta.par_iter()).map(eval_row).collect()
        } else {
            raw.chunks_exact(out_dim).zip(delta.iter()).map(eval_row).collect()
        }
    }

    /// Sequential scalar expected-value prediction for rows `base_row..base_row + tile_len` into `out`,
    /// never spawning Rayon.
    pub fn predict_tile(&self, d: &BinnedData, base_row: usize, tile_len: usize, out: &mut [f64]) {
        debug_assert_eq!(out.len(), tile_len);
        if tile_len == 0 {
            return;
        }
        let out_dim = self.base.loss.n_outputs();
        let Some(up) = &self.upper else {
            if out_dim == 1 {
                self.base.predict_raw_tile(d, base_row, tile_len, out);
                match self.base.loss {
                    Loss::L2 | Loss::PseudoHuber { .. } => {}
                    Loss::GpdScale { .. } => {
                        for v in out.iter_mut() {
                            *v = v.clamp(-20.0, 20.0).exp();
                        }
                    }
                    Loss::Tweedie { .. } => {
                        for v in out.iter_mut() {
                            *v = v.clamp(-25.0, 25.0).exp();
                        }
                    }
                    Loss::BinaryLogLoss => {
                        for v in out.iter_mut() {
                            *v = 1.0 / (1.0 + (-v.clamp(-30.0, 30.0)).exp());
                        }
                    }
                    _ => {
                        let raw = out.to_vec();
                        self.base.loss.expected_values_seq(&raw, out);
                    }
                }
            } else {
                let mut raw = vec![0.0; tile_len * out_dim];
                self.base.predict_raw_tile(d, base_row, tile_len, &mut raw);
                self.base.loss.expected_values_seq(&raw, out);
            }
            return;
        };
        let Some(tb) = self.base.loss.target_bins() else {
            let mut raw = vec![0.0; tile_len * out_dim];
            self.base.predict_raw_tile(d, base_row, tile_len, &mut raw);
            self.base.loss.expected_values_seq(&raw, out);
            return;
        };
        let mut raw = vec![0.0; tile_len * out_dim];
        self.base.predict_raw_tile(d, base_row, tile_len, &mut raw);
        let mut delta = vec![0.0; tile_len];
        let mut pr = vec![0.0; tile_len];
        let inv_k = 1.0 / up.fold_models.len() as f64;
        for m in &up.fold_models {
            m.predict_raw_tile(d, base_row, tile_len, &mut pr);
            for i in 0..tile_len {
                delta[i] += pr[i] * inv_k;
            }
        }
        let b = tb.n_bins();
        let means = &tb.bin_means;
        let cut_idx = up.cut_idx;
        let u = up.threshold;
        let tau = up.tau;
        let delta_mean = up.delta_mean;
        let inv_z = 1.0 / up.z_norm;
        let is_ordinal = matches!(
            self.base.loss,
            Loss::Ordinal(_) | Loss::OrdinalWeighted { .. }
        );
        for (i, (row, &dg)) in raw.chunks_exact(out_dim).zip(delta.iter()).enumerate() {
            let mult = (tau * (dg - delta_mean)).clamp(-20.0, 20.0).exp() * inv_z;
            out[i] = if !is_ordinal {
                let mut mx = f64::NEG_INFINITY;
                for &v in row {
                    if v > mx {
                        mx = v;
                    }
                }
                let mut sum_e = 0.0;
                let mut body_num = 0.0;
                let mut tail_p_num = 0.0;
                let mut tail_exc_num = 0.0;
                for k in 0..b {
                    let e = (row[k] - mx).exp();
                    sum_e += e;
                    if k <= cut_idx {
                        body_num += e * means[k];
                    } else {
                        tail_p_num += e;
                        tail_exc_num += e * (means[k] - u).max(0.0);
                    }
                }
                (body_num + tail_p_num * u + tail_exc_num * mult) / sum_e
            } else if out_dim <= 64 {
                let mut surv = [0.0f64; 64];
                let s = &mut surv[..out_dim];
                for k in 0..out_dim {
                    s[k] = 1.0 / (1.0 + (-row[k].clamp(-25.0, 25.0)).exp());
                }
                isotonic_decreasing(s);
                let mut body_acc = (1.0 - s[0]).max(0.0) * means[0];
                let mut p_tail = 0.0;
                let mut tail_exc = 0.0;
                for k in 1..out_dim {
                    let pk = (s[k - 1] - s[k]).max(0.0);
                    if k <= cut_idx {
                        body_acc += pk * means[k];
                    } else {
                        p_tail += pk;
                        tail_exc += pk * (means[k] - u).max(0.0);
                    }
                }
                let pl = s[out_dim - 1].max(0.0);
                if out_dim <= cut_idx {
                    body_acc += pl * means[out_dim];
                } else {
                    p_tail += pl;
                    tail_exc += pl * (means[out_dim] - u).max(0.0);
                }
                body_acc + p_tail * u + tail_exc * mult
            } else {
                let mut surv = vec![0.0f64; out_dim];
                for k in 0..out_dim {
                    surv[k] = 1.0 / (1.0 + (-row[k].clamp(-25.0, 25.0)).exp());
                }
                isotonic_decreasing(&mut surv);
                let mut body_acc = (1.0 - surv[0]).max(0.0) * means[0];
                let mut p_tail = 0.0;
                let mut tail_exc = 0.0;
                for k in 1..out_dim {
                    let pk = (surv[k - 1] - surv[k]).max(0.0);
                    if k <= cut_idx {
                        body_acc += pk * means[k];
                    } else {
                        p_tail += pk;
                        tail_exc += pk * (means[k] - u).max(0.0);
                    }
                }
                let pl = surv[out_dim - 1].max(0.0);
                if out_dim <= cut_idx {
                    body_acc += pl * means[out_dim];
                } else {
                    p_tail += pl;
                    tail_exc += pl * (means[out_dim] - u).max(0.0);
                }
                body_acc + p_tail * u + tail_exc * mult
            };
        }
    }
}

/// Fit an ensemble of `seeds.len()` independent models in parallel and return averaged predictions.
pub fn fit_seeds_predict(
    train: &BinnedData,
    y: &[f64],
    test: &BinnedData,
    loss: &Loss,
    cfg: &Config,
    seeds: &[u64],
) -> Vec<f64> {
    let run_one = |&s: &u64| {
        let mut c = cfg.clone();
        c.seed = s;
        let m = Model::fit(train, y, None, loss.clone(), &c);
        m.predict(test)
    };
    let preds: Vec<Vec<f64>> = if cfg.use_spin_pool {
        seeds.iter().map(run_one).collect()
    } else {
        seeds.par_iter().map(run_one).collect()
    };
    let mut out = vec![0.0; test.n];
    let inv = 1.0 / preds.len() as f64;
    for p in preds {
        for i in 0..test.n {
            out[i] += p[i] * inv;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn normal(rng: &mut Rng) -> f64 {
        let a = rng.uniform().max(1e-12);
        let b = rng.uniform();
        (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
    }

    #[test]
    fn binner_handles_nans_and_constants() {
        let cols = vec![
            vec![1.0, f64::NAN, 3.0, 2.0, f64::INFINITY],
            vec![5.0, 5.0, 5.0, 5.0, 5.0],
        ];
        let b = Binner::fit(&cols);
        let d = b.apply(&cols);
        assert_eq!(d.bins[1], MISSING_BIN);
        assert_eq!(d.bins[4], MISSING_BIN);
        assert_ne!(d.bins[0], MISSING_BIN);
        assert!(d.x_norm.iter().all(|v| v.is_finite()));
        assert_eq!(d.n_bins[1], 1);
    }

    #[test]
    fn histogram_subtraction_is_exact() {
        let mut rng = Rng::new(1);
        let n = 200usize;
        let cols: Vec<Vec<f64>> = (0..4).map(|_| (0..n).map(|_| normal(&mut rng)).collect()).collect();
        let d = Binner::fit(&cols).apply(&cols);
        let feats: Vec<usize> = (0..4).collect();
        for &(out_dim, const_hess) in &[(1usize, false), (1, true), (11, false), (32, false)] {
            let dim = padded_dim(out_dim);
            let mut gh = vec![0.0f32; n * 2 * dim];
            for i in 0..n {
                let off = i * 2 * dim;
                for b in 0..out_dim {
                    gh[off + b] = normal(&mut rng) as f32;
                    gh[off + dim + b] = if const_hess { 1.0 } else { (rng.uniform() + 0.1) as f32 };
                }
            }
            let mut ws = TrainWorkspace::new(n, feats.len(), 4, out_dim, dim, const_hess);
            ws.row_idx = (0..n as u32).collect();
            let sp = ws.alloc_hist();
            let sl = ws.alloc_hist();
            let sr_direct = ws.alloc_hist();
            ws.build_hist(sp, &d, 0, n, &feats, &gh);
            ws.build_hist(sl, &d, 0, 73, &feats, &gh);
            ws.build_hist(sr_direct, &d, 73, n, &feats, &gh);
            ws.sub_hist(sp, sl, &feats, &d.n_bins);
            let hr_sub = &ws.hist_pool[sp];
            let hr_dir = &ws.hist_pool[sr_direct];
            assert_eq!(hr_dir.tot_cnt, hr_sub.tot_cnt);
            for b in 0..out_dim {
                assert!((hr_dir.tot_g[b] - hr_sub.tot_g[b]).abs() < 1e-4);
                assert!((hr_dir.tot_h[b] - hr_sub.tot_h[b]).abs() < 1e-4);
            }
            match (&hr_dir.bins, &hr_sub.bins) {
                (HistBins::ScalarConst(a), HistBins::ScalarConst(b)) => {
                    for fi in 0..feats.len() {
                        for k in 0..256 {
                            assert_eq!(a[fi][k].cnt, b[fi][k].cnt);
                            assert!((a[fi][k].g - b[fi][k].g).abs() < 1e-4);
                        }
                    }
                }
                (HistBins::Scalar(a), HistBins::Scalar(b)) => {
                    for fi in 0..feats.len() {
                        for k in 0..256 {
                            assert_eq!(a[fi][k].cnt, b[fi][k].cnt);
                            assert!((a[fi][k].g - b[fi][k].g).abs() < 1e-4);
                            assert!((a[fi][k].h - b[fi][k].h).abs() < 1e-4);
                        }
                    }
                }
                (
                    HistBins::Vector { gh: ga, cnt: ca, .. },
                    HistBins::Vector { gh: gb, cnt: cb, .. },
                ) => {
                    assert_eq!(ca, cb);
                    for (x, y) in ga.iter().zip(gb.iter()) {
                        assert!((x - y).abs() < 1e-4);
                    }
                }
                _ => panic!("mismatched HistBins"),
            }
        }
    }

    #[test]
    fn fast_exp_f32_matches_f64_exp() {
        let mut max_rel = 0.0f64;
        for i in 0..=10_000 {
            let x = -80.0 + 100.0 * (i as f64 / 10_000.0);
            let approx = f64::from(fast_exp_f32(x as f32));
            let exact = (x as f32 as f64).exp();
            assert!(approx.is_finite() && approx > 0.0, "bad fast_exp({x})={approx}");
            let rel = (approx - exact).abs() / exact;
            if rel > max_rel {
                max_rel = rel;
            }
        }
        assert!(max_rel < 1e-6, "fast_exp_f32 max_rel_err={max_rel:.3e} exceeds 1e-6");
    }

    #[test]
    fn partition_rows_preserves_sorted_order() {
        let mut rng = Rng::new(41);
        for &n in &[500usize, 55_001usize, 70_003usize] {
            let col: Vec<u8> = (0..n)
                .map(|_| {
                    let u = rng.uniform();
                    if u < 0.05 { MISSING_BIN } else { (u * 200.0) as u8 }
                })
                .collect();
            let mut ws = TrainWorkspace::new(n, 1, 2, 1, 1, false);
            ws.row_idx = (0..n as u32).collect();
            let mid = ws.partition_rows(&col, 0, n, 100, true, None);
            let left = &ws.row_idx[..mid];
            let right = &ws.row_idx[mid..n];
            for w in left.windows(2) {
                assert!(w[0] < w[1], "left not strictly ascending (n={n})");
            }
            for w in right.windows(2) {
                assert!(w[0] < w[1], "right not strictly ascending (n={n})");
            }
            for &i in left {
                let b = col[i as usize];
                assert!(b == MISSING_BIN || b <= 100);
            }
            for &i in right {
                let b = col[i as usize];
                assert!(b != MISSING_BIN && b > 100);
            }
        }
    }

    #[test]
    fn distributional_heads_recover_heteroskedastic_right_tail() {
        // Synthetic skewed right-tail payoff whose jump probability depends on x0.
        let mut rng = Rng::new(7);
        let make = |n: usize, rng: &mut Rng| {
            let mut cols = vec![vec![0.0; n]; 6];
            let mut y = vec![0.0; n];
            for i in 0..n {
                for j in 0..6 {
                    cols[j][i] = normal(rng);
                }
                let p_jump = 1.0 / (1.0 + (-(1.5 * cols[0][i] - 2.0)).exp());
                let jump = if rng.uniform() < p_jump { 2.0 + (normal(rng) * 0.5).exp() } else { 0.0 };
                y[i] = -0.08 + 0.03 * cols[1][i] + jump + 0.05 * normal(rng);
            }
            (cols, y)
        };
        let (xtr, ytr) = make(4000, &mut rng);
        let (xva, yva) = make(1500, &mut rng);
        let binner = Binner::fit(&xtr);
        let (dtr, dva) = (binner.apply(&xtr), binner.apply(&xva));
        let var = {
            let m = yva.iter().sum::<f64>() / yva.len() as f64;
            yva.iter().map(|v| (v - m).powi(2)).sum::<f64>() / yva.len() as f64
        };

        let tb = TargetBins::uniform(&ytr, 16);
        for (loss, tt, lin) in [
            (Loss::Softmax(tb.clone()), TreeType::LeafWise { max_leaves: 12, max_depth: 5 }, None),
            (Loss::HlGauss { bins: tb.clone(), sigma_bins: 0.75 }, TreeType::LeafWise { max_leaves: 12, max_depth: 5 }, None),
            (Loss::Ordinal(tb.clone()), TreeType::Oblivious { depth: 4 }, None),
            (Loss::Softmax(tb.clone()), TreeType::LeafWise { max_leaves: 12, max_depth: 5 }, Some(20.0)),
        ] {
            let cfg = Config { tree_type: tt, max_rounds: 150, patience: 30, linear_lambda: lin, ..Config::default() };
            let m = Model::fit(&dtr, &ytr, Some((&dva, &yva)), loss, &cfg);
            let pred = m.predict(&dva);
            let mse = pred.iter().zip(&yva).map(|(p, t)| (p - t).powi(2)).sum::<f64>() / yva.len() as f64;
            assert!(mse < 0.85 * var, "distributional mse {mse} should beat variance {var}");
            // Verify top 5% tail selectivity is strongly positive
            let mut idx: Vec<usize> = (0..yva.len()).collect();
            idx.sort_by(|&a, &b| pred[b].total_cmp(&pred[a]));
            let top_mean = idx[..75].iter().map(|&i| yva[i]).sum::<f64>() / 75.0;
            let all_mean = yva.iter().sum::<f64>() / yva.len() as f64;
            assert!(top_mean > all_mean + 0.5, "top 5% mean {top_mean} vs overall {all_mean}");
        }
    }

    #[test]
    fn stops_early_on_pure_noise() {
        let mut rng = Rng::new(11);
        let cols: Vec<Vec<f64>> = (0..8).map(|_| (0..2500).map(|_| normal(&mut rng)).collect()).collect();
        let y: Vec<f64> = (0..2500).map(|_| normal(&mut rng).exp()).collect();
        let vcols: Vec<Vec<f64>> = (0..8).map(|_| (0..1000).map(|_| normal(&mut rng)).collect()).collect();
        let yv: Vec<f64> = (0..1000).map(|_| normal(&mut rng).exp()).collect();
        let binner = Binner::fit(&cols);
        let (dtr, dva) = (binner.apply(&cols), binner.apply(&vcols));
        let loss = Loss::Softmax(TargetBins::uniform(&y, 16));
        let cfg = Config { max_rounds: 200, patience: 25, ..Config::default() };
        let m = Model::fit(&dtr, &y, Some((&dva, &yv)), loss, &cfg);
        assert!(m.trees.len() < 30, "kept {} rounds on pure noise", m.trees.len());
    }

    #[test]
    fn isotonic_decreasing_projects_monotone() {
        let mut v = vec![0.9, 0.4, 0.6, 0.2, 0.3, 0.1];
        isotonic_decreasing(&mut v);
        for w in v.windows(2) {
            assert!(w[0] >= w[1] - 1e-12, "not non-increasing: {:?}", v);
        }
        assert!((v[1] - 0.5).abs() < 1e-12);
        assert!((v[2] - 0.5).abs() < 1e-12);
        assert!((v[3] - 0.25).abs() < 1e-12);
        assert!((v[4] - 0.25).abs() < 1e-12);
    }

    #[test]
    fn gpd_grad_hess_matches_finite_diff_and_bounds_outliers() {
        let xi = 0.5;
        let loss = Loss::GpdScale { xi };
        let y = vec![0.2, 1.5, 10.0, 1e9];
        let raw = vec![0.3, -0.4, 1.2, 0.0];
        let t = loss.prepare_targets(&y);
        let (mut g, mut h) = (vec![0.0; 4], vec![0.0; 4]);
        loss.grad_hess_f64(&raw, &t, &mut g, &mut h);
        // Gradient strictly bounded in [-1/xi, 1] even for y = 1e9
        for &gi in &g {
            assert!(gi >= -1.0 / xi - 1e-9 && gi <= 1.0 + 1e-9, "unbounded g={gi}");
        }
        // Finite-difference check on gradient + exact Fisher information Hessian check
        let eps = 1e-6;
        let expected_h = 1.0 / (1.0 + 2.0 * xi);
        for i in 0..4 {
            assert!((h[i] - expected_h).abs() < 1e-12, "h[{i}]={} vs Fisher {expected_h}", h[i]);
        }
        for i in 0..3 {
            let (mut rp, mut rm) = (raw.clone(), raw.clone());
            rp[i] += eps;
            rm[i] -= eps;
            let (mut gp, mut hp) = (vec![0.0; 4], vec![0.0; 4]);
            let (mut gm, mut hm) = (vec![0.0; 4], vec![0.0; 4]);
            let lp = loss.grad_hess_f64(&rp, &t, &mut gp, &mut hp) * 4.0;
            let lm = loss.grad_hess_f64(&rm, &t, &mut gm, &mut hm) * 4.0;
            let fd_g = (lp - lm) / (2.0 * eps);
            assert!((g[i] - fd_g).abs() < 1e-5, "g[{i}]={} vs fd={fd_g}", g[i]);
        }
    }

    #[test]
    fn ordinal_value_weighted_and_tail_extrapolation_run() {
        let mut rng = Rng::new(19);
        let make = |n: usize, rng: &mut Rng| {
            let mut cols = vec![vec![0.0; n]; 4];
            let mut y = vec![0.0; n];
            for i in 0..n {
                for j in 0..4 {
                    cols[j][i] = normal(rng);
                }
                y[i] = 0.2 * (1.1 * cols[0][i].clamp(-3.0, 3.5)).exp() + 0.1 * normal(rng);
            }
            (cols, y)
        };
        let (xtr, ytr) = make(4000, &mut rng);
        let (xva, yva) = make(1500, &mut rng);
        let binner = Binner::fit(&xtr);
        let (dtr, dva) = (binner.apply(&xtr), binner.apply(&xva));
        let probs = [0.02, 0.08, 0.20, 0.40, 0.60, 0.80, 0.90, 0.95, 0.98];
        let tb = TargetBins::tail_focused(&ytr, &probs, 1.0);
        let loss = Loss::ordinal_value_weighted(tb, &ytr);
        let cfg = Config { max_rounds: 120, patience: 25, linear_lambda: Some(15.0), ..Config::default() };
        let base = Model::fit(&dtr, &ytr, Some((&dva, &yva)), loss, &cfg);
        let p_base = base.predict(&dva);
        let ext = TailExtrapolatedModel::fit_on_base(base, &dtr, &ytr, Some((&dva, &yva)), 100, 42);
        assert!(ext.upper.is_some(), "expected GPD tail head to activate on deterministic convex tail");
        let p_ext = ext.predict(&dva);
        let mse_base: f64 = p_base.iter().zip(&yva).map(|(p, y)| (p - y).powi(2)).sum::<f64>() / yva.len() as f64;
        let mse_ext: f64 = p_ext.iter().zip(&yva).map(|(p, y)| (p - y).powi(2)).sum::<f64>() / yva.len() as f64;
        assert!(mse_ext < mse_base, "tail extrapolation {mse_ext} should beat capped base {mse_base}");
    }

    #[test]
    fn fit_weighted_tracks_recency_regime_flip() {
        // First 2000 rows: y = -x0; last 500 rows: y = +x0. Recency weights should recover +x0.
        let mut rng = Rng::new(23);
        let n = 2500;
        let mut x0 = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        let mut w = Vec::with_capacity(n);
        for i in 0..n {
            let v = normal(&mut rng);
            x0.push(v);
            let sign = if i < 2000 { -1.0 } else { 1.0 };
            y.push(sign * v + 0.1 * normal(&mut rng));
            let age = (n - 1 - i) as f64;
            w.push(0.5f64.powf(age / 150.0));
        }
        let cols = vec![x0.clone()];
        let d = Binner::fit(&cols).apply(&cols);
        let cfg = Config { max_rounds: 60, lr: 0.1, ..Config::default() };
        let m_unw = Model::fit(&d, &y, None, Loss::L2, &cfg);
        let m_rec = Model::fit_with(&d, &y, FitOptions { sample_weight: Some(&w), ..Default::default() }, Loss::L2, &cfg);
        let p_unw = m_unw.predict(&d);
        let p_rec = m_rec.predict(&d);
        let corr = |a: &[f64], b: &[f64]| {
            let ma = a.iter().sum::<f64>() / a.len() as f64;
            let mb = b.iter().sum::<f64>() / b.len() as f64;
            let cov: f64 = a.iter().zip(b).map(|(u, v)| (u - ma) * (v - mb)).sum();
            let va: f64 = a.iter().map(|u| (u - ma).powi(2)).sum();
            let vb: f64 = b.iter().map(|v| (v - mb).powi(2)).sum();
            cov / (va * vb).sqrt()
        };
        assert!(corr(&p_unw, &x0) < -0.5, "unweighted should follow majority old regime");
        assert!(corr(&p_rec, &x0) > 0.8, "recency-weighted should recover flipped regime");
    }

    #[test]
    fn linear_raw_scale_matches_unstandardized_ridge() {
        // Feature 0 has tiny SD (0.01) like premium_over_notional; linear_raw_scale=true
        // penalizes raw slopes by linear_lambda/sd^2 (matching LightGBM linear_tree) and
        // produces much smaller slope variance on round 1 than standardized ridge.
        let mut rng = Rng::new(31);
        let n = 600;
        let x0: Vec<f64> = (0..n).map(|_| 0.01 * normal(&mut rng)).collect();
        let y: Vec<f64> = x0.iter().map(|&v| 50.0 * v + 0.05 * normal(&mut rng)).collect();
        let cols = vec![x0];
        let d = Binner::fit(&cols).apply(&cols);
        let base_cfg = Config {
            tree_type: TreeType::LeafWise { max_leaves: 4, max_depth: 2 },
            lr: 0.5,
            max_rounds: 4,
            lambda_l2: 5.0,
            linear_lambda: Some(15.0),
            min_linear_hessian: 1.0,
            subsample: 1.0,
            colsample: 1.0,
            ..Config::default()
        };
        let m_std = Model::fit(&d, &y, None, Loss::L2, &Config { linear_raw_scale: false, ..base_cfg.clone() });
        let m_raw = Model::fit(&d, &y, None, Loss::L2, &Config { linear_raw_scale: true, ..base_cfg });
        let mse = |p: &[f64]| p.iter().zip(&y).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / n as f64;
        let mse_std = mse(&m_std.predict(&d));
        let mse_raw = mse(&m_raw.predict(&d));
        let max_slope = |m: &Model| -> f64 {
            match &m.trees[1] {
                VectorTree::LeafWise { leaves: LeafStore::ScalarLinear(sl), .. } => {
                    sl.slopes.iter().map(|s| s.abs()).fold(0.0, f64::max)
                }
                VectorTree::LeafWise { leaves: LeafStore::General(gv), .. } => gv
                    .iter()
                    .flat_map(|lf| lf.slopes.iter().map(|s| s.abs()))
                    .fold(0.0, f64::max),
                _ => 0.0,
            }
        };
        let s_std = max_slope(&m_std);
        let s_raw_per_sd = max_slope(&m_raw) * d.sd[0];
        assert!(s_std > 0.05, "standardized linear leaf should fit non-trivial slope (got {s_std})");
        assert!(
            s_raw_per_sd < 0.01 * s_std,
            "raw-scale linear leaf should shrink tiny-SD feature ({s_raw_per_sd} vs {s_std})"
        );
        assert!(mse_raw > mse_std, "raw-scale shrinkage should increase train MSE ({mse_raw} vs {mse_std})");
    }

    #[test]
    fn sample_subset_u32_into_exact_sorted_and_unique() {
        let mut rng = Rng::new(77);
        let mut buf = Vec::new();
        for &(n, frac) in &[(100usize, 0.7), (100, 1.0), (13, 0.3), (10_000, 0.75), (50_003, 0.7)] {
            rng.sample_subset_u32_into(n, frac, &mut buf);
            let expected = if frac >= 1.0 - 1e-12 {
                n
            } else {
                ((n as f64) * frac).round().clamp(1.0, n as f64) as usize
            };
            assert_eq!(buf.len(), expected);
            for w in buf.windows(2) {
                assert!(w[0] < w[1], "not strictly sorted: {} >= {}", w[0], w[1]);
            }
            if let Some(&last) = buf.last() {
                assert!((last as usize) < n);
            }
        }
    }

    #[test]
    fn grad_hess_into_and_eval_loss_match_f64_reference() {
        let mut rng = Rng::new(99);
        let n = 128;
        let y_pos: Vec<f64> = (0..n).map(|_| (normal(&mut rng) * 0.5).exp()).collect();
        let y_signed: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
        let sw: Vec<f64> = (0..n).map(|_| 0.5 + rng.uniform()).collect();
        let tb = TargetBins::uniform(&y_signed, 12);
        let losses: Vec<(Loss, &[f64])> = vec![
            (Loss::L2, &y_signed),
            (Loss::PseudoHuber { delta: 0.8 }, &y_signed),
            (Loss::GpdScale { xi: 0.35 }, &y_pos),
            (Loss::Tweedie { power: 1.5 }, &y_pos),
            (Loss::Tweedie { power: 1.8 }, &y_pos),
            (Loss::Softmax(tb.clone()), &y_signed),
            (Loss::HlGauss { bins: tb.clone(), sigma_bins: 0.75 }, &y_signed),
            (Loss::Ordinal(tb.clone()), &y_signed),
            (Loss::ordinal_value_weighted(tb, &y_signed), &y_signed),
        ];
        for (loss, y) in losses {
            let out_dim = loss.n_outputs();
            let dim = padded_dim(out_dim);
            let raw: Vec<f64> = (0..n * out_dim).map(|_| 0.5 * normal(&mut rng)).collect();
            let targets = loss.prepare_targets(y);
            let mut g_ref = vec![0.0f64; n * out_dim];
            let mut h_ref = vec![0.0f64; n * out_dim];
            let l_ref = loss.grad_hess_f64(&raw, &targets, &mut g_ref, &mut h_ref);
            let l_fast = loss.eval_loss_prepared(&raw, &targets, None);
            assert!((l_ref - l_fast).abs() < 1e-11, "loss mismatch {l_ref} vs {l_fast}");

            let mut gh = vec![99.0f32; n * 2 * dim];
            loss.grad_hess_into(&raw, &targets, Some(&sw), &mut gh, dim, None);
            for i in 0..n {
                let wi = sw[i];
                let off = i * 2 * dim;
                for b in 0..out_dim {
                    let eg = (g_ref[i * out_dim + b] * wi) as f32;
                    let eh = (h_ref[i * out_dim + b] * wi) as f32;
                    assert!((gh[off + b] - eg).abs() < 1e-5, "g mismatch at ({i},{b})");
                    assert!((gh[off + dim + b] - eh).abs() < 1e-5, "h mismatch at ({i},{b})");
                }
                for b in out_dim..dim {
                    assert_eq!(gh[off + b], 0.0);
                    assert_eq!(gh[off + dim + b], 0.0);
                }
            }
        }
    }

    #[test]
    fn tweedie_grad_hess_matches_finite_diff_and_recovers_multiplicative_signal() {
        let mut rng = Rng::new(717);
        let n = 64;
        // Include exact zeros (zero-inflated compound Poisson-Gamma) and large positive draws.
        let y_fd: Vec<f64> = (0..n)
            .map(|i| if i % 4 == 0 { 0.0 } else { (1.5 * normal(&mut rng)).exp() })
            .collect();
        let raw: Vec<f64> = (0..n).map(|_| 0.7 * normal(&mut rng)).collect();
        let eps_g = 1e-6;
        let eps_h = 1e-4;
        for power in [1.3, 1.5, 1.8] {
            let loss = Loss::Tweedie { power };
            let targets = loss.prepare_targets(&y_fd);
            let mut g = vec![0.0; n];
            let mut h = vec![0.0; n];
            loss.grad_hess_f64(&raw, &targets, &mut g, &mut h);
            let l0 = loss.eval_loss_prepared(&raw, &targets, None) * n as f64;
            for i in 0..n {
                let mut rp = raw.clone();
                let mut rm = raw.clone();
                rp[i] += eps_g;
                rm[i] -= eps_g;
                let lp = loss.eval_loss_prepared(&rp, &targets, None) * n as f64;
                let lm = loss.eval_loss_prepared(&rm, &targets, None) * n as f64;
                let g_fd = (lp - lm) / (2.0 * eps_g);
                rp[i] = raw[i] + eps_h;
                rm[i] = raw[i] - eps_h;
                let lph = loss.eval_loss_prepared(&rp, &targets, None) * n as f64;
                let lmh = loss.eval_loss_prepared(&rm, &targets, None) * n as f64;
                let h_fd = (lph - 2.0 * l0 + lmh) / (eps_h * eps_h);
                let scale = g[i].abs().max(1.0);
                assert!((g[i] - g_fd).abs() < 1e-5 * scale, "p={power} i={i} g={} fd={g_fd}", g[i]);
                let hscale = h[i].abs().max(1.0);
                assert!((h[i] - h_fd).abs() < 1e-4 * hscale, "p={power} i={i} h={} fd={h_fd}", h[i]);
                // Per-row Newton step strictly bounded in [-1/(2-p), +1/(p-1)]
                let step = -g[i] / h[i];
                assert!(step >= -1.0 / (2.0 - power) - 1e-6 && step <= 1.0 / (power - 1.0) + 1e-6);
            }
        }

        // Fit multiplicative zero-inflated signal and verify conditional mean calibration.
        let n_tr = 3000;
        let x0: Vec<f64> = (0..n_tr).map(|_| normal(&mut rng)).collect();
        let x1: Vec<f64> = (0..n_tr).map(|_| normal(&mut rng)).collect();
        let mu_true: Vec<f64> = (0..n_tr).map(|i| (0.8 * x0[i] - 0.6 * x1[i]).exp()).collect();
        let y: Vec<f64> = mu_true
            .iter()
            .map(|&m| {
                // Zero-inflated multiplicative noise with exact conditional mean m
                if rng.uniform() < 0.25 {
                    0.0
                } else {
                    let g_noise = (-0.5 * 0.25 + 0.5 * normal(&mut rng)).exp(); // E = 1
                    (m / 0.75) * g_noise
                }
            })
            .collect();
        let cols = vec![x0, x1];
        let d = Binner::fit(&cols).apply(&cols);
        let cfg = Config {
            tree_type: TreeType::LeafWise { max_leaves: 15, max_depth: 5 },
            lr: 0.05,
            max_rounds: 250,
            patience: 40,
            lambda_l2: 5.0,
            min_data_in_leaf: 20,
            subsample: 0.85,
            colsample: 1.0,
            seed: 42,
            ..Config::default()
        };
        let m = Model::fit(&d, &y, None, Loss::Tweedie { power: 1.5 }, &cfg);
        let p = m.predict(&d);
        let mean_y = y.iter().sum::<f64>() / n_tr as f64;
        let mean_p = p.iter().sum::<f64>() / n_tr as f64;
        assert!((mean_p / mean_y - 1.0).abs() < 0.05, "mean calibration off: {mean_p} vs {mean_y}");
        let mse_m: f64 = mu_true.iter().zip(&p).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / n_tr as f64;
        let var_mu: f64 = {
            let mm = mu_true.iter().sum::<f64>() / n_tr as f64;
            mu_true.iter().map(|a| (a - mm).powi(2)).sum::<f64>() / n_tr as f64
        };
        let r2_oracle = 1.0 - mse_m / var_mu;
        assert!(r2_oracle > 0.75, "Tweedie oracle R2 too low: {r2_oracle}");
    }

    #[test]
    fn churn_matches_rayon_bit_for_bit() {
        let mut rng = Rng::new(123);
        let n = 4000;
        let k = 16;
        let cols: Vec<Vec<f64>> = (0..k).map(|_| (0..n).map(|_| normal(&mut rng)).collect()).collect();
        let y: Vec<f64> = (0..n).map(|i| 0.5 * cols[0][i] - 0.3 * cols[1][i] + 0.2 * normal(&mut rng)).collect();
        let d = Binner::fit(&cols).apply(&cols);
        let tb = TargetBins::uniform(&y, 12);
        for (loss, lin) in [
            (Loss::L2, None),
            (Loss::L2, Some(15.0)),
            (Loss::Softmax(tb), None),
        ] {
            let base_cfg = Config {
                tree_type: TreeType::LeafWise { max_leaves: 12, max_depth: 5 },
                max_rounds: 25,
                subsample: 0.7,
                colsample: 0.75,
                linear_lambda: lin,
                ..Config::default()
            };
            let m_rayon = Model::fit(&d, &y, None, loss.clone(), &Config { use_spin_pool: false, ..base_cfg.clone() });
            let m_churn = Model::fit(&d, &y, None, loss, &Config { use_spin_pool: true, ..base_cfg });
            let p_r = m_rayon.predict(&d);
            let p_c = m_churn.predict(&d);
            for (i, (a, b)) in p_r.iter().zip(&p_c).enumerate() {
                assert!((a - b).abs() < 1e-12, "churn mismatch at row {i}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn tiled_predict_matches_add_row_reference() {
        let mut rng = Rng::new(777);
        let n = 1500;
        let k = 12;
        let mut cols: Vec<Vec<f64>> = (0..k).map(|_| (0..n).map(|_| normal(&mut rng)).collect()).collect();
        // Inject NaNs to exercise missing-value shift-compare and raw_scale fallback paths.
        for j in 0..k {
            for i in (j..n).step_by(29) {
                cols[j][i] = f64::NAN;
            }
        }
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let x0 = if cols[0][i].is_finite() { cols[0][i] } else { 0.0 };
                let x1 = if cols[1][i].is_finite() { cols[1][i] } else { 0.0 };
                (0.7 * x0 - 0.4 * x1 + 0.3 * normal(&mut rng)).exp()
            })
            .collect();
        let d = Binner::fit(&cols).apply(&cols);
        let tb = TargetBins::uniform(&y, 12);

        let configs = [
            (TreeType::LeafWise { max_leaves: 15, max_depth: 5 }, Loss::L2, None, false),
            (TreeType::LeafWise { max_leaves: 15, max_depth: 5 }, Loss::L2, Some(10.0), false),
            (TreeType::LeafWise { max_leaves: 15, max_depth: 5 }, Loss::L2, Some(10.0), true),
            (TreeType::LeafWise { max_leaves: 15, max_depth: 5 }, Loss::Softmax(tb.clone()), None, false),
            (TreeType::LeafWise { max_leaves: 15, max_depth: 5 }, Loss::Ordinal(tb.clone()), Some(10.0), false),
            (TreeType::LeafWise { max_leaves: 15, max_depth: 5 }, Loss::Ordinal(tb.clone()), Some(10.0), true),
            (TreeType::Oblivious { depth: 4 }, Loss::L2, None, false),
            (TreeType::Oblivious { depth: 4 }, Loss::Ordinal(tb.clone()), Some(10.0), false),
        ];

        for (tt, loss, lin, raw_scale) in configs {
            let cfg = Config {
                tree_type: tt,
                max_rounds: 20,
                subsample: 0.8,
                colsample: 0.8,
                linear_lambda: lin,
                linear_raw_scale: raw_scale,
                min_linear_hessian: 5.0,
                seed: 42,
                ..Config::default()
            };
            let m = Model::fit(&d, &y, None, loss.clone(), &cfg);
            let got_raw = m.predict_raw(&d);
            let out_dim = m.loss.n_outputs();
            let mut ref_raw = vec![0.0; d.n * out_dim];
            for i in 0..d.n {
                let slot = &mut ref_raw[i * out_dim..(i + 1) * out_dim];
                slot.copy_from_slice(&m.base);
                for t in &m.trees {
                    t.add_row(&d, i, slot);
                }
            }
            for (i, (a, b)) in got_raw.iter().zip(&ref_raw).enumerate() {
                let tol = 1e-5 + 1e-5 * b.abs();
                assert!((a - b).abs() <= tol, "predict_raw mismatch at {i}: {a} vs {b} (tol={tol})");
            }
            // Also verify legacy uncompiled path stays exact (< 1e-11) vs add_row.
            let mut leg_raw = vec![0.0; d.n * out_dim];
            m.predict_raw_tile_legacy(&d, 0, d.n, &mut leg_raw);
            for (i, (a, b)) in leg_raw.iter().zip(&ref_raw).enumerate() {
                assert!((a - b).abs() < 1e-11, "legacy predict_raw mismatch at {i}: {a} vs {b}");
            }
            // Also verify fused expected_values against bin_probs reference.
            let got_ev = m.loss.expected_values(&got_raw);
            if let Some((probs, nb)) = m.loss.bin_probs(&ref_raw) {
                let tb_ref = m.loss.target_bins().unwrap();
                for i in 0..d.n {
                    let mut ref_ev = 0.0;
                    for b in 0..nb {
                        ref_ev += probs[i * nb + b] * tb_ref.bin_means[b];
                    }
                    let tol = 1e-4 + 1e-4 * ref_ev.abs();
                    assert!((got_ev[i] - ref_ev).abs() <= tol, "expected_values mismatch at {i}: {} vs {ref_ev}", got_ev[i]);
                }
            }
            // Verify TailExtrapolatedModel fused predict against bin_probs reference on Ordinal.
            if matches!(loss, Loss::Ordinal(_)) && lin.is_some() && !raw_scale {
                let tm = TailExtrapolatedModel::fit_on_base(m, &d, &y, None, 20, 99);
                let got_tp = tm.predict(&d);
                if let Some(up) = &tm.upper {
                    let raw_b = tm.base.predict_raw(&d);
                    let (probs, nb) = tm.base.loss.bin_probs(&raw_b).unwrap();
                    let mut dg = vec![0.0; d.n];
                    let inv_k = 1.0 / up.fold_models.len() as f64;
                    for fm in &up.fold_models {
                        let pr = fm.predict_raw(&d);
                        for i in 0..d.n {
                            dg[i] += pr[i] * inv_k;
                        }
                    }
                    let tb_ref = tm.base.loss.target_bins().unwrap();
                    for i in 0..d.n {
                        let row = &probs[i * nb..(i + 1) * nb];
                        let body: f64 = (0..=up.cut_idx).map(|k| row[k] * tb_ref.bin_means[k]).sum();
                        let pt: f64 = ((up.cut_idx + 1)..nb).map(|k| row[k]).sum();
                        let te: f64 = ((up.cut_idx + 1)..nb)
                            .map(|k| row[k] * (tb_ref.bin_means[k] - up.threshold).max(0.0))
                            .sum();
                        let mult = (up.tau * (dg[i] - up.delta_mean)).clamp(-20.0, 20.0).exp() / up.z_norm;
                        let ref_tp = body + pt * up.threshold + te * mult;
                        assert!((got_tp[i] - ref_tp).abs() < 1e-11, "tail predict mismatch at {i}: {} vs {ref_tp}", got_tp[i]);
                    }
                }
            }
        }
    }

    #[test]
    fn gpd_tail_shrinks_under_permutation_null() {
        // Pure noise in upper-tail exceedances: James-Stein tau should shrink to 0 (or near 0) across seeds.
        let mut rng = Rng::new(31415);
        let n = 4000;
        let k = 8;
        let cols: Vec<Vec<f64>> = (0..k).map(|_| (0..n).map(|_| normal(&mut rng)).collect()).collect();
        let mut y: Vec<f64> = (0..n)
            .map(|i| {
                let u = ((rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64).clamp(1e-6, 1.0 - 1e-6);
                // Body has weak signal, upper exceedances are i.i.d. Pareto noise independent of X.
                let pareto = u.powf(-0.45) - 1.0;
                0.2 * cols[0][i] + pareto
            })
            .collect();
        let d = Binner::fit(&cols).apply(&cols);
        let probs = [0.02, 0.08, 0.20, 0.40, 0.60, 0.80, 0.90, 0.95, 0.98];
        let tb = TargetBins::tail_focused(&y, &probs, 1.0);
        let cut_u = *tb.cuts.last().unwrap();
        // Explicitly permute exceedances above cut_u so conditional tail severity is exact null.
        let exc_idx: Vec<usize> = (0..n).filter(|&i| y[i] > cut_u).collect();
        let mut exc_vals: Vec<f64> = exc_idx.iter().map(|&i| y[i]).collect();
        for i in (1..exc_vals.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            exc_vals.swap(i, j);
        }
        for (&idx, &v) in exc_idx.iter().zip(&exc_vals) {
            y[idx] = v;
        }
        let loss = Loss::Ordinal(tb);
        let base = Model::fit(&d, &y, None, loss, &Config { max_rounds: 60, ..Config::default() });
        let mut taus = Vec::new();
        for s in 0..8u64 {
            let ext = TailExtrapolatedModel::fit_on_base(base.clone(), &d, &y, None, 60, 100 + s);
            taus.push(ext.upper.as_ref().map_or(0.0, |u| u.tau));
        }
        let mean_tau = taus.iter().sum::<f64>() / taus.len() as f64;
        let active = taus.iter().filter(|&&t| t > 0.0).count();
        assert!(
            mean_tau < 0.15 && active <= 3,
            "permutation null leaked into GPD head: active={active}/8, mean_tau={mean_tau:.4}, taus={taus:?}"
        );
    }

    #[test]
    fn native_categorical_splits_recover_noncontiguous_subset_and_match_add_row() {
        // Non-contiguous subset {0, 3, 5} -> y = +5.0 + 0.8*x_num; {1, 2, 4} -> y = -5.0 + 0.8*x_num.
        // A single depth-1 categorical split separates the two groups completely, whereas numeric
        // threshold splits on category code cannot.
        let mut rng = Rng::new(2026);
        let n = 1200;
        let mut cat_col = Vec::with_capacity(n);
        let mut num_col = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let c = (i % 6) as f64;
            let x = normal(&mut rng);
            let grp = if c == 0.0 || c == 3.0 || c == 5.0 { 5.0 } else { -5.0 };
            cat_col.push(c);
            num_col.push(x);
            y.push(grp + 0.8 * x);
        }
        let cols = vec![cat_col.clone(), num_col.clone()];
        let binner = Binner::fit_with_categorical(&cols, &[true, false]);
        let d = binner.apply(&cols);
        assert!(d.is_categorical[0] && !d.is_categorical[1]);

        // Test unseen category + NaN handling at test time
        let test_cols = vec![vec![0.0, 1.0, 3.0, 4.0, 99.0, f64::NAN], vec![0.5, 0.5, -0.5, -0.5, 0.0, 0.0]];
        let d_te = binner.apply(&test_cols);
        assert_eq!(d_te.bins[4], MISSING_BIN);
        assert_eq!(d_te.bins[5], MISSING_BIN);

        for tree_type in [
            TreeType::LeafWise { max_leaves: 8, max_depth: 3 },
            TreeType::Oblivious { depth: 3 },
        ] {
            for lin_lam in [None, Some(5.0)] {
                let cfg = Config {
                    tree_type,
                    lr: 0.1,
                    max_rounds: 60,
                    patience: 60,
                    lambda_l2: 1.0,
                    min_data_in_leaf: 10,
                    subsample: 1.0,
                    colsample: 1.0,
                    linear_lambda: lin_lam,
                    ..Config::default()
                };
                let m = Model::fit(&d, &y, None, Loss::L2, &cfg);
                let pred = m.predict(&d);
                let mse = pred.iter().zip(&y).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / n as f64;
                assert!(mse < 0.05, "categorical L2 failed to recover signal (tree={tree_type:?}, lin={lin_lam:?}): mse={mse:.4}");

                // Parity between compiled predict_raw and f64 add_row reference (f32 leaves)
                let raw_fast = m.predict_raw(&d);
                for i in 0..n {
                    let mut ref_v = m.base.clone();
                    for t in &m.trees {
                        t.add_row(&d, i, &mut ref_v);
                    }
                    let tol = 1e-5 + 1e-5 * ref_v[0].abs();
                    assert!(
                        (raw_fast[i] - ref_v[0]).abs() <= tol,
                        "cat tile vs add_row mismatch at {i}: {} vs {}",
                        raw_fast[i],
                        ref_v[0]
                    );
                }

                // Predictions on unseen/NaN categories must remain finite
                let p_te = m.predict(&d_te);
                assert!(p_te.iter().all(|v| v.is_finite()));
                assert!(p_te[0] > p_te[1] + 5.0 && p_te[2] > p_te[3] + 5.0);
            }
        }
    }

    #[test]
    fn binary_and_multiclass_classification_recover_signal_and_calibrate() {
        // 1. Exact ROC-AUC check with ties
        let y_a = [0.0, 0.0, 1.0, 1.0];
        assert!((roc_auc(&y_a, &[0.1, 0.2, 0.8, 0.9]) - 1.0).abs() < 1e-12);
        assert!((roc_auc(&y_a, &[0.5, 0.5, 0.5, 0.5]) - 0.5).abs() < 1e-12);
        assert!((roc_auc(&y_a, &[0.1, 0.5, 0.5, 0.9]) - 0.875).abs() < 1e-12);

        // 2. BinaryLogLoss with numeric + native categorical feature (leaf-wise + linear + oblivious)
        let mut rng = Rng::new(777);
        let n = 1500;
        let x0: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
        let x1: Vec<f64> = (0..n).map(|i| (i % 5) as f64).collect();
        let mut p_true = Vec::with_capacity(n);
        let y_bin: Vec<f64> = (0..n)
            .map(|i| {
                let c_eff = if x1[i] == 1.0 || x1[i] == 4.0 { 1.5 } else { -1.5 };
                let logit = 1.4 * x0[i] + c_eff;
                let p = 1.0 / (1.0 + (-logit).exp());
                p_true.push(p);
                if rng.uniform() < p { 1.0 } else { 0.0 }
            })
            .collect();
        let oracle_auc = roc_auc(&y_bin[1100..], &p_true[1100..]);
        let oracle_ll = binary_log_loss(&y_bin[1100..], &p_true[1100..]);
        let binner = Binner::fit_with_categorical(&[x0.clone(), x1.clone()], &[false, true]);
        let d_tr = binner.apply(&[x0[..1100].to_vec(), x1[..1100].to_vec()]);
        let d_va = binner.apply(&[x0[1100..].to_vec(), x1[1100..].to_vec()]);
        for tree_type in [TreeType::LeafWise { max_leaves: 15, max_depth: 5 }, TreeType::Oblivious { depth: 4 }] {
            let cfg = Config {
                tree_type,
                lr: 0.05,
                max_rounds: 200,
                patience: 30,
                lambda_l2: 2.0,
                min_data_in_leaf: 10,
                linear_lambda: Some(10.0),
                ..Config::default()
            };
            let m = Model::fit(&d_tr, &y_bin[..1100], Some((&d_va, &y_bin[1100..])), Loss::BinaryLogLoss, &cfg);
            let p_va = m.predict(&d_va);
            let auc = roc_auc(&y_bin[1100..], &p_va);
            let ll = binary_log_loss(&y_bin[1100..], &p_va);
            assert!(
                auc >= oracle_auc - 0.025,
                "binary AUC too far from oracle ({tree_type:?}): got {auc:.4} vs oracle {oracle_auc:.4}"
            );
            assert!(
                ll <= oracle_ll + 0.04,
                "binary log-loss too far from oracle ({tree_type:?}): got {ll:.4} vs oracle {oracle_ll:.4}"
            );
            let (proba, nc) = m.predict_proba(&d_va).unwrap();
            assert_eq!(nc, 2);
            for i in 0..d_va.n {
                assert!((proba[i * 2] + proba[i * 2 + 1] - 1.0).abs() < 1e-12);
                assert!((proba[i * 2 + 1] - p_va[i]).abs() < 1e-12);
            }
        }

        // 3. Multiclass (4 classes) with vector-leaf trees + native categorical feature
        let y_mc: Vec<f64> = (0..n)
            .map(|i| {
                let c_hi = x1[i] == 0.0 || x1[i] == 3.0;
                match (x0[i] > 0.0, c_hi) {
                    (false, false) => 0.0,
                    (false, true) => 1.0,
                    (true, false) => 2.0,
                    (true, true) => 3.0,
                }
            })
            .collect();
        let cfg_mc = Config {
            tree_type: TreeType::LeafWise { max_leaves: 15, max_depth: 5 },
            lr: 0.1,
            max_rounds: 150,
            patience: 25,
            lambda_l2: 2.0,
            min_data_in_leaf: 10,
            ..Config::default()
        };
        let m_mc = Model::fit(
            &d_tr,
            &y_mc[..1100],
            Some((&d_va, &y_mc[1100..])),
            Loss::Multiclass { n_classes: 4 },
            &cfg_mc,
        );
        let (probs_mc, nc) = m_mc.predict_proba(&d_va).unwrap();
        assert_eq!(nc, 4);
        let mll = multiclass_log_loss(&y_mc[1100..], &probs_mc, 4);
        let preds = m_mc.predict(&d_va);
        let acc = preds
            .iter()
            .zip(&y_mc[1100..])
            .filter(|(a, b)| (*a - *b).abs() < 0.5)
            .count() as f64
            / d_va.n as f64;
        assert!(acc > 0.97 && mll < 0.15, "multiclass failed: acc={acc:.4}, logloss={mll:.4}");
        for i in 0..d_va.n {
            let s: f64 = probs_mc[i * 4..(i + 1) * 4].iter().sum();
            assert!((s - 1.0).abs() < 1e-11);
        }
    }

    #[test]
    fn hardened_linear_bin_midpoints_and_hinge_splits_match_reference() {
        let n = 800usize;
        let mut rng = Rng::new(777);
        let x0: Vec<f64> = (0..n).map(|i| if i % 25 == 0 { f64::NAN } else { rng.uniform() * 4.0 - 2.0 }).collect();
        let x1: Vec<f64> = (0..n).map(|_| rng.uniform() * 4.0 - 2.0).collect();
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let a = if x0[i].is_finite() { x0[i] } else { 0.0 };
                let b = x1[i];
                2.0 * a.max(0.0) - 1.5 * a.min(0.0) + 0.8 * b + 0.1 * (rng.uniform() - 0.5)
            })
            .collect();
        let binner = Binner::fit(&[x0.clone(), x1.clone()]);
        let d_tr = binner.apply(&[x0[..600].to_vec(), x1[..600].to_vec()]);
        let d_va = binner.apply(&[x0[600..].to_vec(), x1[600..].to_vec()]);
        for (linear_safe, linear_bin_midpoints, split_gain) in [
            (true, false, SplitGainMode::Constant),
            (false, true, SplitGainMode::Constant),
            (true, true, SplitGainMode::PiecewiseLinear { lin_lambda: 10.0, pen: 0.0 }),
            (true, false, SplitGainMode::ContinuousHinge { lin_lambda: 10.0, pen: 0.0 }),
        ] {
            let cfg = Config {
                tree_type: TreeType::LeafWise { max_leaves: 15, max_depth: 5 },
                lr: 0.05,
                max_rounds: 120,
                patience: 25,
                min_data_in_leaf: 10,
                linear_lambda: Some(10.0),
                linear_safe,
                linear_bin_midpoints,
                split_gain,
                ..Config::default()
            };
            let m = Model::fit(&d_tr, &y[..600], Some((&d_va, &y[600..])), Loss::L2, &cfg);
            let p_tiled = m.predict_raw(&d_va);
            let mut p_ref = vec![m.base[0]; d_va.n];
            for tree in &m.trees {
                for i in 0..d_va.n {
                    tree.add_row(&d_va, i, &mut p_ref[i..i + 1]);
                }
            }
            for i in 0..d_va.n {
                let tol = 1e-5 + 1e-5 * p_ref[i].abs();
                assert!(
                    (p_tiled[i] - p_ref[i]).abs() <= tol,
                    "tiled vs add_row mismatch for safe={linear_safe} mid={linear_bin_midpoints} split={split_gain:?}"
                );
            }
            let mse = p_tiled
                .iter()
                .zip(&y[600..])
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                / d_va.n as f64;
            assert!(mse.sqrt() < 0.45, "poor hinge recovery rmse={:.4}", mse.sqrt());
        }
    }

    #[test]
    fn path_smooth_and_init_margin_work_for_regression_and_binary() {
        let n = 600usize;
        let mut rng = Rng::new(909);
        let x0: Vec<f64> = (0..n).map(|_| rng.uniform() * 4.0 - 2.0).collect();
        let x1: Vec<f64> = (0..n).map(|_| rng.uniform() * 4.0 - 2.0).collect();
        let y_reg: Vec<f64> = (0..n).map(|i| 1.5 * x0[i] + 0.5 * x1[i] * x1[i] + 0.1 * (rng.uniform() - 0.5)).collect();
        let cols_tr = vec![x0[..450].to_vec(), x1[..450].to_vec()];
        let cols_va = vec![x0[450..].to_vec(), x1[450..].to_vec()];
        let is_cat = [false, false];

        let rg = crate::smooth::RidgeModel::fit(&cols_tr, &is_cat, &y_reg[..450]);
        let gam = crate::smooth::SplineGamModel::fit(&cols_tr, &is_cat, &y_reg[..450]);
        let f0_tr = gam.predict(&cols_tr);
        let f0_va = gam.predict(&cols_va);
        let binner = Binner::fit(&cols_tr);
        let d_tr = binner.apply(&cols_tr);
        let d_va = binner.apply(&cols_va);
        let cfg = Config {
            tree_type: TreeType::LeafWise { max_leaves: 15, max_depth: 5 },
            lr: 0.05,
            max_rounds: 100,
            patience: 20,
            min_data_in_leaf: 10,
            path_smooth: 5.0,
            ..Config::default()
        };
        let m = Model::fit_with(
            &d_tr,
            &y_reg[..450],
            FitOptions {
                valid: Some((&d_va, &y_reg[450..])),
                init_tr: Some(&f0_tr),
                init_va: Some(&f0_va),
                ..Default::default()
            },
            Loss::L2,
            &cfg,
        );
        let p_va: Vec<f64> = m.predict_raw(&d_va).into_iter().zip(&f0_va).map(|(r, f)| r + f).collect();
        let mse = p_va.iter().zip(&y_reg[450..]).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / 150.0;
        assert!(mse.sqrt() < 0.25 && rg.predict(&cols_va).len() == 150, "init_margin L2 rmse={:.4}", mse.sqrt());

        // Binary logistic F_0 + residual boosting via Model::fit_with
        let y_bin: Vec<f64> = (0..n)
            .map(|i| {
                let z = 1.4 * x0[i] - 0.8 * x1[i] + 0.6 * (x0[i] * x1[i]);
                let p = 1.0 / (1.0 + (-z).exp());
                if rng.uniform() < p { 1.0 } else { 0.0 }
            })
            .collect();
        let lr_m = crate::smooth::LogisticRidgeModel::fit(&cols_tr, &is_cat, &y_bin[..450]);
        let l0_tr = lr_m.predict_logits(&cols_tr);
        let l0_va = lr_m.predict_logits(&cols_va);
        let mb = Model::fit_with(
            &d_tr,
            &y_bin[..450],
            FitOptions {
                valid: Some((&d_va, &y_bin[450..])),
                init_tr: Some(&l0_tr),
                init_va: Some(&l0_va),
                ..Default::default()
            },
            Loss::BinaryLogLoss,
            &cfg,
        );
        let probs: Vec<f64> = mb
            .predict_raw(&d_va)
            .into_iter()
            .zip(&l0_va)
            .map(|(r, f)| 1.0 / (1.0 + (-(r + f)).exp()))
            .collect();
        let auc = roc_auc(&y_bin[450..], &probs);
        assert!(auc > 0.80, "binary init_margin auc={auc:.4}");
    }

    #[test]
    fn per_class_multiclass_and_oblivious_cat_ovr_recover_xor_interaction() {
        let mut rng = Rng::new(73);
        let n = 600usize;
        // Pure XOR interaction between binary x0 and 3-level categorical c1 (c1 == 1 vs {0, 2}):
        // pooled gradient for c1 cancels to 0 at depth 1, testing oblivious 1-vs-rest scan + per_class_trees.
        let mut x0 = Vec::with_capacity(n);
        let mut c1 = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let a = if i % 2 == 0 { 0.0 } else { 1.0 };
            let c = (i % 3) as f64;
            let cls = match (a > 0.5, c == 1.0) {
                (false, false) => 0.0,
                (false, true) => 1.0,
                (true, false) => 1.0,
                (true, true) => 2.0,
            };
            x0.push(a + 0.05 * normal(&mut rng));
            c1.push(c);
            y.push(cls);
        }
        let cols_tr = vec![x0[..450].to_vec(), c1[..450].to_vec()];
        let cols_va = vec![x0[450..].to_vec(), c1[450..].to_vec()];
        let is_cat = [false, true];
        let binner = Binner::fit_with_categorical(&cols_tr, &is_cat);
        let d_tr = binner.apply(&cols_tr);
        let d_va = binner.apply(&cols_va);

        for &pc in &[false, true] {
            let cfg = Config {
                tree_type: TreeType::Oblivious { depth: 3 },
                per_class_trees: pc,
                lr: 0.1,
                max_rounds: 60,
                patience: 20,
                lambda_l2: 0.5,
                min_child_weight: 1e-3,
                min_data_in_leaf: 2,
                subsample: 1.0,
                colsample: 1.0,
                cat_l2: 0.5,
                cat_l2_per_level: 0.0,
                cat_smooth: 2.0,
                ..Config::default()
            };
            let m = Model::fit(&d_tr, &y[..450], Some((&d_va, &y[450..])), Loss::Multiclass { n_classes: 3 }, &cfg);
            let (probs, nc) = m.predict_proba(&d_va).unwrap();
            assert_eq!(nc, 3);
            let ll = multiclass_log_loss(&y[450..], &probs, 3);
            assert!(ll < 0.08, "pc={pc} failed to recover XOR interaction: ll={ll:.4}");
            // Verify tiled predict_raw matches add_row reference
            let raw_t = m.predict_raw(&d_va);
            for i in 0..10 {
                let mut ref_r = m.base.clone();
                for t in &m.trees {
                    t.add_row(&d_va, i, &mut ref_r);
                }
                for c in 0..3 {
                    let tol = 1e-5 + 1e-5 * ref_r[c].abs();
                    assert!((raw_t[i * 3 + c] - ref_r[c]).abs() <= tol);
                }
            }
        }
    }

    #[test]
    fn target_bins_quantile_and_prob_gt_round_trip() {
        let mut rng = Rng::new(77);
        let y: Vec<f64> = (0..4000).map(|_| normal(&mut rng) * 0.35 + 0.05).collect();
        let grid = [0.005, 0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 0.995];
        let tb = TargetBins::from_quantiles_with_cuts(&y, &grid, &[0.5], None);
        assert!(tb.cuts.iter().any(|&c| (c - 0.5).abs() <= 1e-12), "explicit 0.5 cut missing");
        let b = tb.n_bins();
        let mut counts = vec![0.0; b];
        for &v in &y {
            counts[tb.bin_of(v)] += 1.0;
        }
        let probs: Vec<f64> = counts.iter().map(|&c| c / y.len() as f64).collect();
        let taus = [0.001, 0.01, 0.05, 0.50, 0.95, 0.99, 0.999];
        let mut prev_q = f64::NEG_INFINITY;
        for &tau in &taus {
            let q = tb.quantile_from_probs(&probs, tau);
            assert!(q >= prev_q, "quantile crossing at tau={tau}: {q} < {prev_q}");
            prev_q = q;
            let p_gt = tb.prob_gt_from_probs(&probs, q);
            assert!((p_gt - (1.0 - tau)).abs() < 1e-9, "round-trip mismatch at tau={tau}: p_gt={p_gt}");
        }
        let emp_gt_05 = y.iter().filter(|&&v| v > 0.5).count() as f64 / y.len() as f64;
        let pred_gt_05 = tb.prob_gt_from_probs(&probs, 0.5);
        assert!((pred_gt_05 - emp_gt_05).abs() < 1e-9, "exact 0.5 exceedance mismatch: {pred_gt_05} vs {emp_gt_05}");
    }

    #[test]
    fn multi_l2_init_margin_and_missing_target_masking() {
        let mut rng = Rng::new(131);
        let n = 800usize;
        let n_tr = 600usize;
        let n_va = n - n_tr;
        let x0: Vec<f64> = (0..n).map(|_| rng.uniform() * 4.0 - 2.0).collect();
        let x1: Vec<f64> = (0..n).map(|_| rng.uniform() * 4.0 - 2.0).collect();

        // Shared linear base + shared nonlinear interaction across 2 correlated outputs.
        let mut f0 = Vec::with_capacity(n * 2);
        let mut y_true = Vec::with_capacity(n * 2);
        let mut y_obs = Vec::with_capacity(n * 2);
        let mut y_single = Vec::with_capacity(n);
        for i in 0..n {
            let b0 = 0.7 * x0[i] - 0.4 * x1[i];
            let b1 = 0.5 * x0[i] + 0.3 * x1[i];
            let nl = (x0[i] * x1[i]).tanh() + 0.4 * (x0[i] > 0.0) as i32 as f64;
            let y0 = b0 + 1.2 * nl + 0.05 * normal(&mut rng);
            let y1 = b1 - 0.9 * nl + 0.3 * (x1[i] * x1[i] - 1.3) + 0.05 * normal(&mut rng);
            f0.push(b0);
            f0.push(b1);
            y_true.push(y0);
            y_true.push(y1);
            y_single.push(y0);
            // Mask ~20% of output-1 targets in train and ~15% in valid as NaN.
            y_obs.push(y0);
            let mask_out1 = if i < n_tr { rng.uniform() < 0.20 } else { rng.uniform() < 0.15 };
            y_obs.push(if mask_out1 { f64::NAN } else { y1 });
        }

        let cols_tr = vec![x0[..n_tr].to_vec(), x1[..n_tr].to_vec()];
        let cols_va = vec![x0[n_tr..].to_vec(), x1[n_tr..].to_vec()];
        let binner = Binner::fit(&cols_tr);
        let d_tr = binner.apply(&cols_tr);
        let d_va = binner.apply(&cols_va);

        // 1. MultiL2 { n_outputs: 1 } matches scalar L2 numerically.
        let cfg1 = Config {
            tree_type: TreeType::LeafWise { max_leaves: 15, max_depth: 5 },
            lr: 0.08,
            max_rounds: 60,
            patience: 20,
            subsample: 1.0,
            colsample: 1.0,
            min_data_in_leaf: 8,
            ..Config::default()
        };
        let m_l2 = Model::fit(&d_tr, &y_single[..n_tr], Some((&d_va, &y_single[n_tr..])), Loss::L2, &cfg1);
        let m_m1 = Model::fit(
            &d_tr,
            &y_single[..n_tr],
            Some((&d_va, &y_single[n_tr..])),
            Loss::MultiL2 { n_outputs: 1 },
            &cfg1,
        );
        let p_l2 = m_l2.predict(&d_va);
        let p_m1 = m_m1.predict_raw(&d_va);
        let max_diff = p_l2.iter().zip(&p_m1).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(max_diff < 1e-6, "MultiL2(1) vs L2 max_diff={max_diff}");

        // 2. grad_hess_into and eval_loss_prepared agree with grad_hess_f64 reference under NaN masking.
        let loss2 = Loss::MultiL2 { n_outputs: 2 };
        let pt_tr = loss2.prepare_targets(&y_obs[..n_tr * 2]);
        let dim = padded_dim(2);
        let mut gh = vec![0.0f32; n_tr * 2 * dim];
        loss2.grad_hess_into(&f0[..n_tr * 2], &pt_tr, None, &mut gh, dim, None);
        let mut g_ref = vec![0.0f64; n_tr * 2];
        let mut h_ref = vec![0.0f64; n_tr * 2];
        let ref_loss = loss2.grad_hess_f64(&f0[..n_tr * 2], &pt_tr, &mut g_ref, &mut h_ref);
        let fast_loss = loss2.eval_loss_prepared(&f0[..n_tr * 2], &pt_tr, None);
        assert!((ref_loss - fast_loss).abs() < 1e-12, "eval_loss mismatch: {ref_loss} vs {fast_loss}");
        for i in 0..n_tr {
            let off = i * 2 * dim;
            for k in 0..2 {
                assert!((f64::from(gh[off + k]) - g_ref[i * 2 + k]).abs() < 1e-5);
                assert!((f64::from(gh[off + dim + k]) - h_ref[i * 2 + k]).abs() < 1e-5);
            }
            for k in 2..dim {
                assert_eq!(gh[off + k], 0.0);
                assert_eq!(gh[off + dim + k], 0.0);
            }
        }

        // 3. Joint MultiL2(2) with fit_with_init_margin + NaN masking across LeafWise (const & linear) and Oblivious.
        let configs = [
            Config {
                tree_type: TreeType::LeafWise { max_leaves: 15, max_depth: 5 },
                lr: 0.08,
                max_rounds: 120,
                patience: 25,
                min_data_in_leaf: 8,
                ..Config::default()
            },
            Config {
                tree_type: TreeType::LeafWise { max_leaves: 15, max_depth: 5 },
                lr: 0.08,
                max_rounds: 120,
                patience: 25,
                min_data_in_leaf: 10,
                linear_lambda: Some(10.0),
                ..Config::default()
            },
            Config {
                tree_type: TreeType::Oblivious { depth: 4 },
                lr: 0.08,
                max_rounds: 120,
                patience: 25,
                min_data_in_leaf: 8,
                ..Config::default()
            },
        ];
        for (ci, cfg) in configs.iter().enumerate() {
            let m = Model::fit_with(
                &d_tr,
                &y_obs[..n_tr * 2],
                FitOptions {
                    valid: Some((&d_va, &y_obs[n_tr * 2..])),
                    init_tr: Some(&f0[..n_tr * 2]),
                    init_va: Some(&f0[n_tr * 2..]),
                    ..Default::default()
                },
                Loss::MultiL2 { n_outputs: 2 },
                cfg,
            );
            assert_eq!(m.base, vec![0.0, 0.0]);
            let resid = m.predict_raw(&d_va);
            assert_eq!(resid.len(), n_va * 2);
            assert!(resid.iter().all(|v| v.is_finite()), "cfg {ci} produced non-finite prediction");
            let mut mse0 = 0.0;
            let mut mse1 = 0.0;
            let mut base_mse0 = 0.0;
            let mut base_mse1 = 0.0;
            for i in 0..n_va {
                let p0 = f0[(n_tr + i) * 2] + resid[i * 2];
                let p1 = f0[(n_tr + i) * 2 + 1] + resid[i * 2 + 1];
                let t0 = y_true[(n_tr + i) * 2];
                let t1 = y_true[(n_tr + i) * 2 + 1];
                mse0 += (p0 - t0).powi(2);
                mse1 += (p1 - t1).powi(2);
                base_mse0 += (f0[(n_tr + i) * 2] - t0).powi(2);
                base_mse1 += (f0[(n_tr + i) * 2 + 1] - t1).powi(2);
            }
            let rmse0 = (mse0 / n_va as f64).sqrt();
            let rmse1 = (mse1 / n_va as f64).sqrt();
            let b_rmse0 = (base_mse0 / n_va as f64).sqrt();
            let b_rmse1 = (base_mse1 / n_va as f64).sqrt();
            assert!(
                rmse0 < 0.25 && rmse1 < 0.30 && rmse0 < 0.3 * b_rmse0 && rmse1 < 0.4 * b_rmse1,
                "cfg {ci} failed recovery: rmse=({rmse0:.4}, {rmse1:.4}) vs base=({b_rmse0:.4}, {b_rmse1:.4})"
            );
        }

        // 4. Standalone weighted fit + init_margin smoke test.
        let sw: Vec<f64> = (0..n_tr).map(|i| 0.5 + (i as f64) / (n_tr as f64)).collect();
        let mw = Model::fit_with(
            &d_tr,
            &y_obs[..n_tr * 2],
            FitOptions {
                sample_weight: Some(&sw),
                valid: Some((&d_va, &y_obs[n_tr * 2..])),
                init_tr: Some(&f0[..n_tr * 2]),
                init_va: Some(&f0[n_tr * 2..]),
                ..Default::default()
            },
            Loss::MultiL2 { n_outputs: 2 },
            &configs[0],
        );
        let pw = mw.predict_raw(&d_va);
        assert_eq!(pw.len(), n_va * 2);
        assert!(pw.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn compiled_model_matches_legacy_across_all_tree_types_nans_and_edges() {
        let mut rng = Rng::new(20261209);
        let n_tr = 900usize;
        let n_te = 1040usize;
        let k = 6usize;
        let is_cat = vec![false, false, false, false, true, true];
        let mut x_tr = vec![vec![0.0; n_tr]; k];
        let mut x_te = vec![vec![0.0; n_te]; k];
        let mut y_reg = vec![0.0; n_tr];
        let mut y_mc = vec![0.0; n_tr];
        for i in 0..n_tr {
            let x0 = normal(&mut rng);
            let x1 = normal(&mut rng);
            let x2 = normal(&mut rng);
            let x3 = normal(&mut rng);
            let c4 = (i % 7) as f64;
            let c5 = ((i / 3) % 5) as f64;
            x_tr[0][i] = if rng.uniform() < 0.06 { f64::NAN } else { x0 };
            x_tr[1][i] = if rng.uniform() < 0.06 { f64::NAN } else { x1 };
            x_tr[2][i] = x2;
            x_tr[3][i] = x3;
            x_tr[4][i] = if rng.uniform() < 0.05 { f64::NAN } else { c4 };
            x_tr[5][i] = c5;
            let signal = 2.5 * x0 - 1.2 * x1 + 0.8 * (x2 * x3) + if c4 > 3.0 { 1.5 } else { -1.0 } + 0.3 * c5;
            y_reg[i] = signal + 0.2 * normal(&mut rng);
            y_mc[i] = if signal < -1.0 { 0.0 } else if signal < 1.5 { 1.0 } else { 2.0 };
        }
        for i in 0..n_te {
            x_te[0][i] = if rng.uniform() < 0.07 { f64::NAN } else { normal(&mut rng) };
            x_te[1][i] = if rng.uniform() < 0.07 { f64::NAN } else { normal(&mut rng) };
            x_te[2][i] = normal(&mut rng);
            x_te[3][i] = normal(&mut rng);
            x_te[4][i] = if rng.uniform() < 0.05 { f64::NAN } else { (i % 7) as f64 };
            x_te[5][i] = ((i / 2) % 5) as f64;
        }

        let binner = Binner::fit_with_categorical(&x_tr, &is_cat);
        let d_tr = binner.apply(&x_tr);
        let d_te_std = binner.apply(&x_te);

        let check_model = |label: &str, m: &Model, expect_compiled: bool| {
            assert_eq!(m.compiled.is_some(), expect_compiled, "{label}: compiled state mismatch");
            let mut used_mask = vec![false; k];
            let mut lin_mask = vec![false; k];
            m.collect_feature_masks(&mut used_mask, &mut lin_mask);
            let d_te_pred = binner.apply_predict(&x_te, Some(&used_mask), Some(&lin_mask));
            let od = m.loss.n_outputs();

            let mut ref_leg = vec![0.0; n_te * od];
            m.predict_raw_tile_legacy(&d_te_std, 0, n_te, &mut ref_leg);

            for (mode_lbl, d_te) in [("apply", &d_te_std), ("apply_predict", &d_te_pred)] {
                let mut got = vec![0.0; n_te * od];
                m.predict_raw_tile(d_te, 0, n_te, &mut got);
                for (i, (&a, &b)) in got.iter().zip(ref_leg.iter()).enumerate() {
                    let tol = 1e-5 + 1e-5 * b.abs();
                    assert!(
                        (a - b).abs() <= tol,
                        "{label} ({mode_lbl}) idx {i}: compiled={a} legacy={b} diff={} tol={tol}",
                        (a - b).abs()
                    );
                }
                // Check non-trivial edge row counts.
                for &edge in &[0usize, 1, 7, 31, 32, 33, 129, 1025] {
                    let mut ge = vec![0.0; edge * od];
                    m.predict_raw_tile(d_te, 0, edge, &mut ge);
                    for i in 0..edge * od {
                        assert_eq!(ge[i], got[i], "{label} edge={edge} idx={i} mismatch");
                    }
                }
            }
        };

        // 1. Oblivious depth 6 linear_safe + cat splits
        let m_ob6_lin = Model::fit(
            &d_tr,
            &y_reg,
            None,
            Loss::L2,
            &Config {
                tree_type: TreeType::Oblivious { depth: 6 },
                max_rounds: 35,
                lr: 0.08,
                linear_lambda: Some(5.0),
                linear_safe: true,
                min_data_in_leaf: 5,
                use_spin_pool: false,
                ..Config::default()
            },
        );
        check_model("ob6_lin_safe", &m_ob6_lin, true);

        // 2. Oblivious depth 4 constant + non-safe linear
        let m_ob4_nosafe = Model::fit(
            &d_tr,
            &y_reg,
            None,
            Loss::L2,
            &Config {
                tree_type: TreeType::Oblivious { depth: 4 },
                max_rounds: 30,
                lr: 0.08,
                linear_lambda: Some(5.0),
                linear_safe: false,
                min_data_in_leaf: 5,
                use_spin_pool: false,
                ..Config::default()
            },
        );
        check_model("ob4_lin_nosafe", &m_ob4_nosafe, true);

        // 3. LeafWise deep constant (>64 leaves) + cat splits
        let m_lw_deep = Model::fit(
            &d_tr,
            &y_reg,
            None,
            Loss::L2,
            &Config {
                tree_type: TreeType::LeafWise { max_leaves: 127, max_depth: 10 },
                max_rounds: 25,
                lr: 0.08,
                linear_lambda: None,
                min_data_in_leaf: 3,
                use_spin_pool: false,
                ..Config::default()
            },
        );
        check_model("lw_deep_cat_const", &m_lw_deep, true);

        // 4. LeafWise linear_safe + PiecewiseLinear + cat splits
        let m_lw_lin = Model::fit(
            &d_tr,
            &y_reg,
            None,
            Loss::L2,
            &Config {
                tree_type: TreeType::LeafWise { max_leaves: 31, max_depth: 6 },
                max_rounds: 35,
                lr: 0.08,
                linear_lambda: Some(5.0),
                linear_safe: true,
                split_gain: SplitGainMode::PiecewiseLinear { lin_lambda: 10.0, pen: 0.0 },
                min_data_in_leaf: 5,
                use_spin_pool: false,
                ..Config::default()
            },
        );
        check_model("lw_pwlin_safe", &m_lw_lin, true);

        // 5. Multiclass vector-leaf Oblivious depth 6 constant (out_dim = 3)
        let m_mc_ob = Model::fit(
            &d_tr,
            &y_mc,
            None,
            Loss::Multiclass { n_classes: 3 },
            &Config {
                per_class_trees: false,
                tree_type: TreeType::Oblivious { depth: 6 },
                max_rounds: 25,
                lr: 0.08,
                linear_lambda: None,
                min_data_in_leaf: 4,
                use_spin_pool: false,
                ..Config::default()
            },
        );
        check_model("mc_ob6_vec_const", &m_mc_ob, true);

        // 6. Multiclass PerOutput LeafWise constant (out_dim = 3)
        let m_mc_pc = Model::fit(
            &d_tr,
            &y_mc,
            None,
            Loss::Multiclass { n_classes: 3 },
            &Config {
                per_class_trees: true,
                tree_type: TreeType::LeafWise { max_leaves: 31, max_depth: 6 },
                max_rounds: 25,
                lr: 0.08,
                linear_lambda: None,
                min_data_in_leaf: 4,
                use_spin_pool: false,
                ..Config::default()
            },
        );
        check_model("mc_per_output_const", &m_mc_pc, true);

        // 7. Multi-output linear Ordinal (out_dim = 5) falls back cleanly to legacy (compiled = None)
        let tb = TargetBins::from_quantiles(&y_reg, &[0.1, 0.3, 0.5, 0.7, 0.9], None);
        let m_ord_lin = Model::fit(
            &d_tr,
            &y_reg,
            None,
            Loss::Ordinal(tb),
            &Config {
                tree_type: TreeType::LeafWise { max_leaves: 15, max_depth: 6 },
                max_rounds: 20,
                lr: 0.08,
                linear_lambda: Some(10.0),
                linear_safe: true,
                min_data_in_leaf: 8,
                use_spin_pool: false,
                ..Config::default()
            },
        );
        check_model("ord_multi_out_lin_fallback", &m_ord_lin, false);
    }

    #[test]
    fn leaf_store_compaction_variants_and_exact_eval() {
        let mut rng = Rng::new(777);
        let n = 400;
        let x0: Vec<f64> = (0..n).map(|_| (rng.next_u64() as f64 / u64::MAX as f64) * 4.0 - 2.0).collect();
        let x1: Vec<f64> = (0..n).map(|_| (rng.next_u64() as f64 / u64::MAX as f64) * 4.0 - 2.0).collect();
        let y_reg: Vec<f64> = (0..n).map(|i| 1.5 * x0[i] - 0.8 * x1[i] + 0.5 * (x0[i] * x1[i])).collect();
        let y_mc: Vec<f64> = (0..n).map(|i| (i % 3) as f64).collect();
        let cols = vec![x0, x1];
        let binner = Binner::fit(&cols);
        let d = binner.apply(&cols);

        // 1. Constant scalar tree -> ScalarConst
        let m_sc = Model::fit(
            &d,
            &y_reg,
            None,
            Loss::L2,
            &Config {
                tree_type: TreeType::LeafWise { max_leaves: 15, max_depth: 5 },
                max_rounds: 10,
                linear_lambda: None,
                use_spin_pool: false,
                ..Config::default()
            },
        );
        assert!(m_sc.trees.iter().all(|t| matches!(t, VectorTree::LeafWise { leaves: LeafStore::ScalarConst(_), .. })));

        // 2. Constant multi-output tree -> VecConst
        let m_vc = Model::fit(
            &d,
            &y_mc,
            None,
            Loss::Multiclass { n_classes: 3 },
            &Config {
                per_class_trees: false,
                tree_type: TreeType::Oblivious { depth: 4 },
                max_rounds: 10,
                linear_lambda: None,
                use_spin_pool: false,
                ..Config::default()
            },
        );
        assert!(m_vc.trees.iter().all(|t| matches!(t, VectorTree::Oblivious { leaves: LeafStore::VecConst { out_dim: 3, .. }, .. })));

        // 3. Linear scalar tree (safe + oblivious + leafwise) -> ScalarLinear (or ScalarConst if a tree has 0 linear leaves)
        for tt in [TreeType::Oblivious { depth: 4 }, TreeType::LeafWise { max_leaves: 15, max_depth: 5 }] {
            let m_lin = Model::fit(
                &d,
                &y_reg,
                None,
                Loss::L2,
                &Config {
                    tree_type: tt,
                    max_rounds: 15,
                    linear_lambda: Some(5.0),
                    linear_safe: true,
                    min_data_in_leaf: 5,
                    use_spin_pool: false,
                    ..Config::default()
                },
            );
            let mut n_sl = 0usize;
            for t in &m_lin.trees {
                match t {
                    VectorTree::LeafWise { leaves, .. } | VectorTree::Oblivious { leaves, .. } => {
                        assert!(!matches!(leaves, LeafStore::General(_)), "scalar linear tree should compact to ScalarLinear/ScalarConst");
                        if matches!(leaves, LeafStore::ScalarLinear(_)) {
                            n_sl += 1;
                        }
                    }
                    _ => unreachable!(),
                }
            }
            assert!(n_sl > 0, "expected at least one ScalarLinear tree");
            let p_comp = m_lin.predict(&d);
            let mut m_uncomp = m_lin.clone();
            m_uncomp.compiled = None;
            let p_legacy = m_uncomp.predict(&d);
            let max_diff = p_comp.iter().zip(&p_legacy).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
            assert!(max_diff < 1e-5, "ScalarLinear compiled vs legacy max_diff={max_diff}");
        }
    }

    #[cfg(feature = "serde")]
    #[test]
    fn leaf_store_deserializes_format_v1_array_and_matches_predictions() {
        let mut rng = Rng::new(4242);
        let n = 300;
        let x0: Vec<f64> = (0..n).map(|_| (rng.next_u64() as f64 / u64::MAX as f64) * 4.0 - 2.0).collect();
        let x1: Vec<f64> = (0..n).map(|_| (rng.next_u64() as f64 / u64::MAX as f64) * 4.0 - 2.0).collect();
        let y_reg: Vec<f64> = (0..n).map(|i| 1.2 * x0[i] - 0.7 * x1[i] + 0.3 * x0[i] * x1[i]).collect();
        let cols = vec![x0, x1];
        let binner = Binner::fit(&cols);
        let d = binner.apply(&cols);

        // Fit both a constant-leaf model and a linear-leaf model, rewrite each tree's `"leaves"`
        // JSON into format-1 array-of-LeafModel form + `"format_version": 1`, and verify
        // deserialization compacts them cleanly and reproduces bit-identical predictions.
        for linear_lambda in [None, Some(5.0)] {
            let model = Model::fit(
                &d,
                &y_reg,
                None,
                Loss::L2,
                &Config {
                    tree_type: TreeType::LeafWise { max_leaves: 15, max_depth: 5 },
                    max_rounds: 12,
                    linear_lambda,
                    linear_safe: true,
                    min_data_in_leaf: 5,
                    use_spin_pool: false,
                    ..Config::default()
                },
            );
            let want = model.predict(&d);

            // Convert every tree's LeafStore into format-1 Vec<LeafModel> JSON array.
            let mut val: serde_json::Value = serde_json::to_value(&model).unwrap();
            val["format_version"] = serde_json::json!(1);
            for (tree_val, tree) in val["trees"].as_array_mut().unwrap().iter_mut().zip(&model.trees) {
                let (variant_key, store) = match tree {
                    VectorTree::LeafWise { leaves, .. } => ("LeafWise", leaves),
                    VectorTree::Oblivious { leaves, .. } => ("Oblivious", leaves),
                    _ => unreachable!(),
                };
                let v1_leaves: Vec<LeafModel> = match store {
                    LeafStore::ScalarConst(vs) => vs.iter().map(|&v| LeafModel::constant(vec![v])).collect(),
                    LeafStore::VecConst { out_dim, vals } => vals
                        .chunks_exact(*out_dim)
                        .map(|c| LeafModel::constant(c.to_vec()))
                        .collect(),
                    LeafStore::ScalarLinear(s) => (0..s.len())
                        .map(|li| {
                            let lo = s.offsets[li] as usize;
                            let hi = s.offsets[li + 1] as usize;
                            let has_lin = hi > lo;
                            LeafModel {
                                intercept: vec![s.intercept[li]],
                                features: s.feats[lo..hi].iter().map(|&f| f as usize).collect(),
                                slopes: s.slopes[lo..hi].to_vec(),
                                const_fallback: if s.raw_scale { vec![s.const_fallback[li]] } else { Vec::new() },
                                raw_scale: s.raw_scale,
                                use_bin_mid: s.use_bin_mid,
                                x_bar: if s.has_safe_clamp && has_lin { s.x_bar[lo..hi].to_vec() } else { Vec::new() },
                                s_lo: if s.has_safe_clamp && has_lin { vec![s.s_lo[li]] } else { Vec::new() },
                                s_hi: if s.has_safe_clamp && has_lin { vec![s.s_hi[li]] } else { Vec::new() },
                                in_sample_score: 0.0,
                            }
                        })
                        .collect(),
                    LeafStore::General(g) => g.clone(),
                };
                tree_val[variant_key]["leaves"] = serde_json::to_value(&v1_leaves).unwrap();
            }

            let v1_json = serde_json::to_string(&val).unwrap();
            let loaded = Model::from_json(&v1_json).expect("format-1 Model JSON should deserialize");
            assert_eq!(loaded.format_version, 1);
            let got = loaded.predict(&d);
            assert_eq!(want.len(), got.len());
            for (i, (&a, &b)) in want.iter().zip(&got).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "format-1 prediction mismatch at row {i}: {a} vs {b}");
            }
        }
    }
}
