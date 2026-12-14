//! Gradient boosting of oblivious trees with soft axis-aligned splits and linear leaves.
//!
//! Each tree has depth 2 or 3, one split feature and threshold per level (oblivious, as in CatBoost). A split routes a
//! row left with probability sigmoid((threshold - x) / s) on its standardized value, so s is the split's softness width
//! in standard deviations; s = 0 is a hard split. Levels are chosen greedily by the summed second-order gain over the
//! level's nodes, from histograms of the gradients and Hessians over 255 quantile bins per feature, each row weighted by
//! how much of it reaches the node. The first tree has constant leaves; later trees' leaves are linear in the tree's
//! own split features only (clamped to plus or minus 3), plus an intercept. Since the tree's output is linear in all its
//! leaves' coefficients, they are solved together by one Newton system with a hand-written Cholesky: penalties
//! `LAMBDA_L2` (10) on intercepts and `linear_lambda` on slopes, not scaled by leaf weight, and a leaf with less than 100
//! of effective weight keeps only its intercept. Learning rate 0.03, early stopping with patience 75.
//!
//! The loss is squared error, or Pseudo-Huber, delta^2 (sqrt(1 + (r / delta)^2) - 1) with delta c times 1.4826 times
//! the training target's median absolute deviation: gradient capped at delta and Hessian (1 + (r / delta)^2)^(-3/2), so
//! tail rows lose both pull and leverage in the leaf solve. Since it aims at a central value of a skewed target, each
//! round adds the training residuals' mean as a shift.

use crate::cholesky_solve;
use rayon::prelude::*;

pub const LR: f64 = 0.03;
pub const LAMBDA_L2: f64 = 10.0;
pub const MIN_LEAF: f64 = 100.0;
pub const CLAMP: f32 = 3.0;
pub const PATIENCE: usize = 75;
pub const MAX_ROUNDS: usize = 1000;

/// Settings of one fit.
#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub depth: usize,
    pub softness: f64,
    pub linear_lambda: f64,
    /// Pseudo-Huber scale as a multiple of the training target's scaled median absolute deviation (1.4826 times it);
    /// infinite for squared error on the clipped target.
    pub huber: f64,
}

/// Full boosting configuration for `boost_with_config`, making learning rate, rounds, patience,
/// regularization, subsampling, constant/linear leaves, and RNG seed configurable.
#[derive(Clone, Copy, Debug)]
pub struct BoostConfig {
    pub params: Params,
    pub lr: f64,
    pub max_rounds: usize,
    pub patience: usize,
    pub lambda_l2: f64,
    pub min_leaf: f64,
    pub subsample: f64,
    pub colsample: f64,
    pub constant_leaves: bool,
    pub seed: u64,
}

impl Default for BoostConfig {
    fn default() -> Self {
        Self {
            params: Params { depth: 3, softness: 0.25, linear_lambda: 15.0, huber: f64::INFINITY },
            lr: LR,
            max_rounds: MAX_ROUNDS,
            patience: PATIENCE,
            lambda_l2: LAMBDA_L2,
            min_leaf: MIN_LEAF,
            subsample: 1.0,
            colsample: 1.0,
            constant_leaves: false,
            seed: 42,
        }
    }
}

/// Rows standardized by a reference set: features column by column (`x[j * n + i]`), their quantile bins, and the bins'
/// upper edges in standardized units.
pub struct Data {
    pub n: usize,
    pub k: usize,
    x: Vec<f32>,
    bins: Vec<u8>,
}

/// Standardization and bin edges fitted on training rows, applied to any rows.
#[derive(Clone)]
pub struct Scaler {
    mean: Vec<f64>,
    sd: Vec<f64>,
    edges: Vec<Vec<f32>>,
}

impl Scaler {
    /// Fit NaN-safe standardization and 255-bin quantile edges on column-major `cols[j][i]`.
    pub fn fit_cols(cols: &[Vec<f64>]) -> Scaler {
        let k = cols.len();
        let mut mean = vec![0.0; k];
        let mut sd = vec![f64::INFINITY; k];
        let mut edges = Vec::with_capacity(k);
        for j in 0..k {
            let finite: Vec<f64> = cols[j].iter().copied().filter(|v| v.is_finite()).collect();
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
            let mut v: Vec<f32> = finite.iter().map(|&x| (((x - m) / s) as f32).clamp(-10.0, 10.0)).collect();
            v.sort_by(f32::total_cmp);
            let mut e: Vec<f32> = (1..255).map(|q| v[q * (v.len() - 1) / 255]).collect();
            e.dedup();
            edges.push(e);
        }
        Scaler { mean, sd, edges }
    }

    /// Apply fitted scaler to column-major `cols[j][i]` (non-finite values map to standardized 0.0).
    pub fn apply_cols(&self, cols: &[Vec<f64>]) -> Data {
        let k = self.mean.len();
        let n = cols.first().map_or(0, Vec::len);
        let mut x = vec![0f32; n * k];
        let mut bins = vec![0u8; n * k];
        for j in 0..k {
            let m = self.mean[j];
            let s = self.sd[j];
            let e = &self.edges[j];
            let col = &cols[j];
            let x_out = &mut x[j * n..(j + 1) * n];
            let b_out = &mut bins[j * n..(j + 1) * n];
            for i in 0..n {
                let raw_v = col[i];
                let v = if raw_v.is_finite() && s.is_finite() {
                    (((raw_v - m) / s) as f32).clamp(-10.0, 10.0)
                } else {
                    0.0
                };
                x_out[i] = v;
                b_out[i] = e.partition_point(|edge| *edge < v) as u8;
            }
        }
        Data { n, k, x, bins }
    }

    pub fn fit(raw: &[Vec<f64>]) -> Scaler {
        let k = raw[0].len();
        let n = raw.len();
        let mut cols = vec![Vec::with_capacity(n); k];
        for r in raw {
            for j in 0..k {
                cols[j].push(r[j]);
            }
        }
        Self::fit_cols(&cols)
    }

    pub fn apply(&self, raw: &[Vec<f64>]) -> Data {
        let (n, k) = (raw.len(), self.mean.len());
        let mut x = vec![0f32; n * k];
        let mut bins = vec![0u8; n * k];
        for j in 0..k {
            let m = self.mean[j];
            let s = self.sd[j];
            let e = &self.edges[j];
            for (i, r) in raw.iter().enumerate() {
                let raw_v = r[j];
                let v = if raw_v.is_finite() && s.is_finite() {
                    (((raw_v - m) / s) as f32).clamp(-10.0, 10.0)
                } else {
                    0.0
                };
                x[j * n + i] = v;
                bins[j * n + i] = e.partition_point(|edge| *edge < v) as u8;
            }
        }
        Data { n, k, x, bins }
    }
}

/// One oblivious tree: per level the split feature, its bin threshold (left when the bin is at most it) and the
/// threshold in standardized units; the leaf features (the distinct split features, empty for a constant tree); and
/// the coefficients, per leaf the intercept then one slope per leaf feature.
#[derive(Clone)]
pub struct Tree {
    feature: Vec<usize>,
    bin: Vec<u8>,
    threshold: Vec<f32>,
    leaf_features: Vec<usize>,
    beta: Vec<f64>,
}

pub fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z.clamp(-25.0, 25.0)).exp())
}

impl Tree {
    /// Probability that row i goes left at each level.
    pub fn left(&self, d: &Data, i: usize, softness: f64) -> Vec<f64> {
        (0..self.feature.len())
            .map(|l| {
                let j = self.feature[l];
                if softness <= 0.0 {
                    f64::from(u8::from(d.bins[j * d.n + i] <= self.bin[l]))
                } else {
                    sigmoid((f64::from(self.threshold[l]) - f64::from(d.x[j * d.n + i])) / softness)
                }
            })
            .collect()
    }

    #[inline]
    pub fn predict(&self, d: &Data, i: usize, softness: f64) -> f64 {
        let depth = self.feature.len();
        let width = 1 + self.leaf_features.len();
        if softness <= 0.0 {
            let mut leaf = 0usize;
            for l in 0..depth {
                let j = self.feature[l];
                if d.bins[j * d.n + i] > self.bin[l] {
                    leaf |= 1usize << l;
                }
            }
            let b = &self.beta[leaf * width..(leaf + 1) * width];
            let mut v = b[0];
            for (t, &jf) in self.leaf_features.iter().enumerate() {
                v += b[1 + t] * f64::from(d.x[jf * d.n + i].clamp(-CLAMP, CLAMP));
            }
            return v;
        }
        let mut p = [0.0f64; 16];
        debug_assert!(depth <= 16);
        for l in 0..depth {
            let j = self.feature[l];
            p[l] = sigmoid((f64::from(self.threshold[l]) - f64::from(d.x[j * d.n + i])) / softness);
        }
        let mut x_lf = [0.0f64; 16];
        for (t, &jf) in self.leaf_features.iter().enumerate() {
            x_lf[t] = f64::from(d.x[jf * d.n + i].clamp(-CLAMP, CLAMP));
        }
        let nf = self.leaf_features.len();
        let mut out = 0.0;
        for leaf in 0..(1usize << depth) {
            let mut share = 1.0;
            for l in 0..depth {
                share *= if (leaf >> l) & 1 == 0 { p[l] } else { 1.0 - p[l] };
            }
            if share < 1e-12 {
                continue;
            }
            let b = &self.beta[leaf * width..(leaf + 1) * width];
            let mut value = b[0];
            for t in 0..nf {
                value += b[1 + t] * x_lf[t];
            }
            out += share * value;
        }
        out
    }

    /// Add this tree's predictions into `out` across all rows of `d` in parallel chunks.
    pub fn add_all(&self, d: &Data, softness: f64, out: &mut [f64]) {
        const CHUNK: usize = 4096;
        if d.n < CHUNK * 2 {
            for (i, slot) in out.iter_mut().enumerate() {
                *slot += self.predict(d, i, softness);
            }
        } else {
            out.par_chunks_mut(CHUNK).enumerate().for_each(|(ci, chunk)| {
                let base = ci * CHUNK;
                for (r, slot) in chunk.iter_mut().enumerate() {
                    *slot += self.predict(d, base + r, softness);
                }
            });
        }
    }
}

/// Grows one tree on gradients g and Hessians h using default regularization and all rows/features.
pub fn grow(d: &Data, g: &[f64], h: &[f64], params: Params, constant: bool) -> Tree {
    let rows: Vec<u32> = (0..d.n as u32).collect();
    let feats: Vec<usize> = (0..d.k).collect();
    grow_subset(d, g, h, &rows, &feats, params, LAMBDA_L2, MIN_LEAF, constant)
}

fn grow_subset(
    d: &Data,
    g: &[f64],
    h: &[f64],
    rows: &[u32],
    active_feats: &[usize],
    params: Params,
    lambda_l2: f64,
    min_leaf: f64,
    constant: bool,
) -> Tree {
    let n = d.n;
    let m = rows.len();
    let mut reach: Vec<Vec<f64>> = vec![vec![1.0; m]];
    let (mut feature, mut bin, mut threshold) = (Vec::new(), Vec::new(), Vec::new());

    for _level in 0..params.depth {
        // Best (feature, bin) by summed gain over the level's nodes (deterministic tie-break).
        let best = active_feats
            .par_iter()
            .map(|&j| {
                let col = &d.bins[j * n..(j + 1) * n];
                let mut best = (f64::NEG_INFINITY, 0u8);
                let hists: Vec<[(f64, f64); 256]> = reach
                    .iter()
                    .map(|r| {
                        let mut hist = [(0.0f64, 0.0f64); 256];
                        for (pos, &idx_u32) in rows.iter().enumerate() {
                            let w = r[pos];
                            if w > 1e-12 {
                                let i = idx_u32 as usize;
                                let e = &mut hist[col[i] as usize];
                                e.0 += w * g[i];
                                e.1 += w * h[i];
                            }
                        }
                        hist
                    })
                    .collect();
                let totals: Vec<(f64, f64)> =
                    hists.iter().map(|hs| hs.iter().fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1))).collect();
                let mut left = vec![(0.0f64, 0.0f64); hists.len()];
                for b in 0..255usize {
                    let mut gain = 0.0;
                    let mut ok = true;
                    for (v, hs) in hists.iter().enumerate() {
                        left[v].0 += hs[b].0;
                        left[v].1 += hs[b].1;
                        let (gl, hl) = left[v];
                        let (gr, hr) = (totals[v].0 - gl, totals[v].1 - hl);
                        if hl < min_leaf || hr < min_leaf {
                            ok = false;
                        }
                        gain += gl * gl / (hl + lambda_l2)
                            + gr * gr / (hr + lambda_l2)
                            - totals[v].0 * totals[v].0 / (totals[v].1 + lambda_l2);
                    }
                    if ok && gain > best.0 {
                        best = (gain, b as u8);
                    }
                }
                (best.0, j, best.1)
            })
            .reduce(
                || (f64::NEG_INFINITY, usize::MAX, 0),
                |a, b| {
                    if b.0 > a.0 || (b.0 == a.0 && (b.1 < a.1 || (b.1 == a.1 && b.2 < a.2))) {
                        b
                    } else {
                        a
                    }
                },
            );
        if !best.0.is_finite() {
            break;
        }
        let (_, j, b) = best;
        let col_x = &d.x[j * n..(j + 1) * n];
        let col_b = &d.bins[j * n..(j + 1) * n];
        let mut edge = f32::NEG_INFINITY;
        for &idx_u32 in rows {
            let i = idx_u32 as usize;
            if col_b[i] <= b && col_x[i] > edge {
                edge = col_x[i];
            }
        }
        if !edge.is_finite() {
            edge = 0.0;
        }
        feature.push(j);
        bin.push(b);
        threshold.push(edge);
        let p_left: Vec<f64> = rows
            .iter()
            .map(|&idx_u32| {
                let i = idx_u32 as usize;
                if params.softness <= 0.0 {
                    f64::from(u8::from(col_b[i] <= b))
                } else {
                    sigmoid((f64::from(edge) - f64::from(col_x[i])) / params.softness)
                }
            })
            .collect();
        let mut next_reach = Vec::with_capacity(reach.len() * 2);
        for r in &reach {
            let mut rl = Vec::with_capacity(m);
            let mut rr = Vec::with_capacity(m);
            for pos in 0..m {
                let w = r[pos];
                let q = p_left[pos];
                rl.push(w * q);
                rr.push(w * (1.0 - q));
            }
            next_reach.push(rl);
            next_reach.push(rr);
        }
        reach = next_reach;
    }

    // Reorder leaves so leaf index bit l is level l's direction (0 left).
    let depth = feature.len();
    let leaves = 1usize << depth;
    let leaf_order: Vec<usize> = (0..leaves)
        .map(|leaf| {
            let mut idx = 0usize;
            for l in 0..depth {
                idx = idx * 2 + ((leaf >> l) & 1);
            }
            idx
        })
        .collect();
    let mut leaf_features: Vec<usize> = if constant { Vec::new() } else { feature.clone() };
    leaf_features.sort_unstable();
    leaf_features.dedup();
    let nf = leaf_features.len();
    let width = 1 + nf;
    let p = leaves * width;

    const CHUNK: usize = 4096;
    let accum_chunk = |c0: usize, c1: usize| -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut a = vec![0.0f64; p * p];
        let mut rhs = vec![0.0f64; p];
        let mut weight = vec![0.0f64; leaves];
        let mut phi = vec![0.0f64; p];
        let mut nz = Vec::with_capacity(p);
        let mut x_lf = [0.0f64; 16];

        for pos in c0..c1 {
            let i = rows[pos] as usize;
            let gi = g[i];
            let hi = h[i];
            nz.clear();
            for (t, &jf) in leaf_features.iter().enumerate() {
                x_lf[t] = f64::from(d.x[jf * n + i].clamp(-CLAMP, CLAMP));
            }
            for leaf in 0..leaves {
                let s = reach[leaf_order[leaf]][pos];
                if s < 1e-12 {
                    continue;
                }
                weight[leaf] += hi * s;
                let base = leaf * width;
                phi[base] = s;
                nz.push(base);
                for t in 0..nf {
                    phi[base + 1 + t] = s * x_lf[t];
                    nz.push(base + 1 + t);
                }
            }
            for (ai, &r) in nz.iter().enumerate() {
                let pr = phi[r];
                rhs[r] += gi * pr;
                let hpr = hi * pr;
                let row_a = &mut a[r * p..(r + 1) * p];
                for &c in &nz[ai..] {
                    row_a[c] += hpr * phi[c];
                }
            }
        }
        (a, rhs, weight)
    };

    let (mut a, rhs, weight) = if m < CHUNK * 2 {
        accum_chunk(0, m)
    } else {
        let n_chunks = m.div_ceil(CHUNK);
        let partials: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = (0..n_chunks)
            .into_par_iter()
            .map(|ci| accum_chunk(ci * CHUNK, ((ci + 1) * CHUNK).min(m)))
            .collect();
        let mut a = vec![0.0f64; p * p];
        let mut rhs = vec![0.0f64; p];
        let mut weight = vec![0.0f64; leaves];
        for (pa, pr, pw) in partials {
            for (dst, src) in a.iter_mut().zip(&pa) {
                *dst += *src;
            }
            for (dst, src) in rhs.iter_mut().zip(&pr) {
                *dst += *src;
            }
            for (dst, src) in weight.iter_mut().zip(&pw) {
                *dst += *src;
            }
        }
        (a, rhs, weight)
    };

    // Mirror upper triangle into lower triangle for `cholesky_solve`.
    for r in 0..p {
        for c in (r + 1)..p {
            a[c * p + r] = a[r * p + c];
        }
    }
    for leaf in 0..leaves {
        let base = leaf * width;
        a[base * p + base] += lambda_l2;
        for t in 1..width {
            a[(base + t) * p + base + t] += if weight[leaf] < min_leaf { 1e12 } else { params.linear_lambda };
        }
    }
    let mut beta: Vec<f64> = rhs.iter().map(|v| -v).collect();
    if cholesky_solve(&mut a, &mut beta, p).is_none() {
        // Fall back to constant leaves.
        beta = vec![0.0; p];
        for leaf in 0..leaves {
            let s = &reach[leaf_order[leaf]];
            let (mut gs, mut hs) = (0.0, 0.0);
            for (pos, &idx_u32) in rows.iter().enumerate() {
                let i = idx_u32 as usize;
                gs += s[pos] * g[i];
                hs += s[pos] * h[i];
            }
            beta[leaf * width] = -gs / (hs + lambda_l2);
        }
    }
    Tree { feature, bin, threshold, leaf_features, beta }
}

/// Boosts on (train, y) for at most `max_rounds`, early-stopping on (valid, yv) when given; returns the trees up to the
/// best round, the base score, and the best validation error.
pub fn boost(train: &Data, y: &[f64], valid: Option<(&Data, &[f64])>, params: Params, max_rounds: usize) -> (Vec<Tree>, f64, f64) {
    let cfg = BoostConfig {
        params,
        lr: LR,
        max_rounds,
        patience: PATIENCE,
        lambda_l2: LAMBDA_L2,
        min_leaf: MIN_LEAF,
        subsample: 1.0,
        colsample: 1.0,
        constant_leaves: false,
        seed: 0,
    };
    boost_with_config(train, y, valid, cfg)
}

/// Configurable version of `boost` supporting custom learning rate, rounds, patience,
/// regularization, row/column subsampling, constant/linear leaves, and RNG seed.
pub fn boost_with_config(
    train: &Data,
    y: &[f64],
    valid: Option<(&Data, &[f64])>,
    cfg: BoostConfig,
) -> (Vec<Tree>, f64, f64) {
    boost_with_config_weighted(train, y, None, valid, cfg)
}

/// Configurable version of `boost` with optional non-negative per-row training weights
/// (normalized internally to mean 1.0 so `lambda_l2` and `min_leaf` retain their scale).
/// Validation early-stopping MSE on `valid` remains unweighted.
pub fn boost_with_config_weighted(
    train: &Data,
    y: &[f64],
    sample_weight: Option<&[f64]>,
    valid: Option<(&Data, &[f64])>,
    cfg: BoostConfig,
) -> (Vec<Tree>, f64, f64) {
    assert_eq!(y.len(), train.n);
    let weights: Option<Vec<f64>> = sample_weight.map(|sw| {
        assert_eq!(sw.len(), train.n, "sample_weight length must equal train.n");
        let mut w: Vec<f64> = sw.iter().map(|&v| if v.is_finite() && v > 0.0 { v } else { 0.0 }).collect();
        let sum: f64 = w.iter().sum();
        if sum > 0.0 {
            let scale = (train.n as f64) / sum;
            for v in &mut w {
                *v *= scale;
            }
        } else {
            w.fill(1.0);
        }
        w
    });
    let params = cfg.params;
    let base = if let Some(w) = weights.as_deref() {
        let wsum: f64 = w.iter().sum();
        if wsum > 0.0 {
            y.iter().zip(w).map(|(&yi, &wi)| wi * yi).sum::<f64>() / wsum
        } else {
            y.iter().sum::<f64>() / y.len().max(1) as f64
        }
    } else {
        y.iter().sum::<f64>() / y.len().max(1) as f64
    };
    let mut pred = vec![base; train.n];
    let mut vpred = valid.map(|(v, _)| vec![base; v.n]);
    let mut trees = Vec::with_capacity(cfg.max_rounds);
    let (mut best, mut best_round, mut best_shift) = (f64::INFINITY, 0, 0.0);
    // Pseudo-Huber scale from the training target's median absolute deviation.
    let delta = if params.huber.is_finite() {
        let mut s = y.to_vec();
        s.sort_by(f64::total_cmp);
        let med = s[s.len() / 2];
        let mut dev: Vec<f64> = y.iter().map(|v| (v - med).abs()).collect();
        dev.sort_by(f64::total_cmp);
        params.huber * 1.4826 * dev[dev.len() / 2]
    } else {
        f64::INFINITY
    };
    let mut g = vec![0.0; train.n];
    let mut h = if let Some(w) = weights.as_deref() { w.to_vec() } else { vec![1.0; train.n] };
    let mut rows = Vec::with_capacity(train.n);
    let mut rng = crate::Rng::new(cfg.seed);
    let mut shift = 0.0;

    if let (Some((_, yv)), Some(vp)) = (valid, vpred.as_ref()) {
        best = vp.iter().zip(yv).map(|(p, t)| (p - t).powi(2)).sum::<f64>() / yv.len() as f64;
    }

    for round in 0..cfg.max_rounds {
        if delta.is_finite() {
            if let Some(w) = weights.as_deref() {
                g.par_iter_mut()
                    .zip(h.par_iter_mut())
                    .zip(pred.par_iter().zip(y.par_iter()).zip(w.par_iter()))
                    .for_each(|((gg, hh), ((&p, &t), &wi))| {
                        let r = p - t;
                        let q = 1.0 + (r / delta).powi(2);
                        let sq = q.sqrt();
                        *hh = wi / (q * sq);
                        *gg = wi * r / sq;
                    });
            } else {
                g.par_iter_mut()
                    .zip(h.par_iter_mut())
                    .zip(pred.par_iter().zip(y.par_iter()))
                    .for_each(|((gg, hh), (&p, &t))| {
                        let r = p - t;
                        let q = 1.0 + (r / delta).powi(2);
                        let sq = q.sqrt();
                        *hh = 1.0 / (q * sq);
                        *gg = r / sq;
                    });
            }
        } else if let Some(w) = weights.as_deref() {
            g.par_iter_mut()
                .zip(pred.par_iter().zip(y.par_iter()).zip(w.par_iter()))
                .for_each(|(gg, ((&p, &t), &wi))| *gg = wi * (p - t));
        } else {
            g.par_iter_mut()
                .zip(pred.par_iter().zip(y.par_iter()))
                .for_each(|(gg, (&p, &t))| *gg = p - t);
        }
        rng.sample_subset_u32_into(train.n, cfg.subsample, &mut rows);
        let active_feats = rng.sample_subset(train.k, cfg.colsample);
        let constant = cfg.constant_leaves || round == 0;
        let mut tree = grow_subset(train, &g, &h, &rows, &active_feats, params, cfg.lambda_l2, cfg.min_leaf, constant);
        tree.beta.iter_mut().for_each(|b| *b *= cfg.lr);
        tree.add_all(train, params.softness, &mut pred);
        trees.push(tree);
        // A robust loss aims at a central value; this shift restores the mean, from the training residuals.
        if delta.is_finite() {
            shift = if let Some(w) = weights.as_deref() {
                let wsum: f64 = w.iter().sum();
                if wsum > 0.0 {
                    y.iter().zip(&pred).zip(w).map(|((t, p), wi)| wi * (t - p)).sum::<f64>() / wsum
                } else {
                    0.0
                }
            } else {
                y.iter().zip(&pred).map(|(t, p)| t - p).sum::<f64>() / y.len() as f64
            };
        }
        if let (Some((v, yv)), Some(vp)) = (valid, vpred.as_mut()) {
            let t = trees.last().expect("just pushed");
            t.add_all(v, params.softness, vp);
            let sse: f64 = vp.par_iter().zip(yv.par_iter()).map(|(&p, &yt)| (p + shift - yt).powi(2)).sum();
            let mse = sse / v.n as f64;
            if mse < best {
                (best, best_round, best_shift) = (mse, round + 1, shift);
            } else if round + 1 - best_round >= cfg.patience {
                break;
            }
        }
    }
    if valid.is_some() {
        trees.truncate(best_round);
        shift = best_shift;
    }
    (trees, base + shift, best)
}

pub fn predict_all(trees: &[Tree], base: f64, d: &Data, softness: f64) -> Vec<f64> {
    const CHUNK: usize = 4096;
    let mut out = vec![base; d.n];
    if d.n < CHUNK * 2 {
        for (i, slot) in out.iter_mut().enumerate() {
            let mut v = base;
            for t in trees {
                v += t.predict(d, i, softness);
            }
            *slot = v;
        }
    } else {
        out.par_chunks_mut(CHUNK).enumerate().for_each(|(ci, chunk)| {
            let base_row = ci * CHUNK;
            for (r, slot) in chunk.iter_mut().enumerate() {
                let mut v = base;
                for t in trees {
                    v += t.predict(d, base_row + r, softness);
                }
                *slot = v;
            }
        });
    }
    out
}

/// Clips y to the 1st and 99th percentiles of `reference`.
pub fn clip(y: &[f64], reference: &[f64]) -> Vec<f64> {
    let mut s = reference.to_vec();
    s.sort_by(f64::total_cmp);
    let (lo, hi) = (s[s.len() / 100], s[s.len() * 99 / 100]);
    y.iter().map(|v| v.clamp(lo, hi)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn uniform(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn normal(&mut self) -> f64 {
            let (a, b) = (self.uniform().max(1e-12), self.uniform());
            (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
        }
    }

    /// Rows with two signal features and eight noise features; y follows a smooth two-regime linear function of x0
    /// switched by x1, plus noise with the given standard deviation.
    fn synthetic(n: usize, noise: f64, seed: u64) -> (Vec<Vec<f64>>, Vec<f64>) {
        let mut rng = Rng(seed);
        let x: Vec<Vec<f64>> = (0..n).map(|_| (0..10).map(|_| rng.normal()).collect()).collect();
        let y = x.iter().map(|v| { let s = sigmoid(v[1] / 0.4); s * (1.5 * v[0] + 0.5) + (1.0 - s) * (-1.5 * v[0] - 0.5) + noise * rng.normal() }).collect();
        (x, y)
    }

    fn mse(trees: &[Tree], base: f64, d: &Data, y: &[f64], s: f64) -> f64 {
        predict_all(trees, base, d, s).iter().zip(y).map(|(p, t)| (p - t).powi(2)).sum::<f64>() / y.len() as f64
    }

    /// On a smooth two-regime target, linear leaves beat constant ones, and the model beats the target's variance by far.
    #[test]
    fn linear_leaves_fit_a_smooth_regime_switch() {
        let (x, y) = synthetic(6000, 0.5, 3);
        let (xv, yv) = synthetic(3000, 0.5, 4);
        let scaler = Scaler::fit(&x);
        let (d, dv) = (scaler.apply(&x), scaler.apply(&xv));
        let var = yv.iter().map(|t| t * t).sum::<f64>() / yv.len() as f64;
        let linear = Params { depth: 2, softness: 0.25, linear_lambda: 10.0, huber: f64::INFINITY };
        let (trees, base, best) = boost(&d, &y, Some((&dv, &yv)), linear, 600);
        assert!(best < 0.35 * var, "soft linear validation MSE {best} against variance {var}");
        assert!((mse(&trees, base, &dv, &yv, 0.25) - best).abs() < 1e-9);
        let constant = Params { depth: 2, softness: 0.0, linear_lambda: 1e12, huber: f64::INFINITY };
        let (_, _, best_constant) = boost(&d, &y, Some((&dv, &yv)), constant, 600);
        assert!(best < best_constant, "linear leaves {best} should beat constant ones {best_constant}");
    }

    /// On pure noise, early stopping keeps the model near the mean.
    #[test]
    fn stops_early_on_noise() {
        let mut rng = Rng(9);
        let x: Vec<Vec<f64>> = (0..5000).map(|_| (0..10).map(|_| rng.normal()).collect()).collect();
        let y: Vec<f64> = (0..5000).map(|_| rng.normal().exp()).collect();
        let xv: Vec<Vec<f64>> = (0..2000).map(|_| (0..10).map(|_| rng.normal()).collect()).collect();
        let yv: Vec<f64> = (0..2000).map(|_| rng.normal().exp()).collect();
        let scaler = Scaler::fit(&x);
        let (trees, _, best) = boost(&scaler.apply(&x), &y, Some((&scaler.apply(&xv), &yv)), Params { depth: 2, softness: 0.25, linear_lambda: 100.0, huber: f64::INFINITY }, 600);
        let m = yv.iter().sum::<f64>() / yv.len() as f64;
        let var = yv.iter().map(|t| (t - m).powi(2)).sum::<f64>() / yv.len() as f64;
        assert!(trees.len() < 60, "kept {} rounds on noise", trees.len());
        assert!(best < 1.01 * var, "noise MSE {best} against variance {var}");
    }

    /// Under heavy-tailed, right-skewed noise the Pseudo-Huber fit keeps the mean (through its shift) and is not worse
    /// than squared error on the raw target.
    #[test]
    fn pseudo_huber_keeps_the_mean_under_skewed_tails() {
        let (x, y0) = synthetic(6000, 0.0, 5);
        let (xv, yv0) = synthetic(3000, 0.0, 6);
        let mut rng = Rng(7);
        let mut tail = |v: f64| v + (rng.normal() * 1.2).exp() - (0.72f64).exp();
        let y: Vec<f64> = y0.iter().map(|v| tail(*v)).collect();
        let yv: Vec<f64> = yv0.iter().map(|v| tail(*v)).collect();
        let scaler = Scaler::fit(&x);
        let (d, dv) = (scaler.apply(&x), scaler.apply(&xv));
        let params = Params { depth: 2, softness: 0.25, linear_lambda: 10.0, huber: 2.0 };
        let (trees, base, best) = boost(&d, &y, Some((&dv, &yv)), params, 600);
        let (_, _, best_l2) = boost(&d, &y, Some((&dv, &yv)), Params { huber: f64::INFINITY, ..params }, 600);
        let bias = predict_all(&trees, base, &d, 0.25).iter().zip(&y).map(|(p, t)| p - t).sum::<f64>() / y.len() as f64;
        assert!(bias.abs() < 0.02, "Pseudo-Huber training bias {bias}");
        assert!(best < 1.02 * best_l2, "Pseudo-Huber {best} against squared error {best_l2}");
    }

    /// The Cholesky solver inverts a known system.
    #[test]
    fn cholesky_solves() {
        let mut a = vec![4.0, 2.0, 2.0, 3.0];
        let mut b = vec![2.0, 1.0];
        cholesky_solve(&mut a, &mut b, 2).expect("positive definite");
        assert!((b[0] - 0.5).abs() < 1e-12 && b[1].abs() < 1e-12);
    }

    /// `Scaler::fit_cols`/`apply_cols` handles NaNs and constant columns and `boost_with_config`
    /// runs cleanly for both constant and linear leaves at s = 0 and s = 0.25 across seeds.
    #[test]
    fn scaler_cols_nan_safe_and_boost_with_config_runs() {
        let (x_tr, y_tr) = synthetic(2000, 0.5, 13);
        let (x_va, y_va) = synthetic(800, 0.5, 14);
        let to_cols = |rows: &[Vec<f64>]| -> Vec<Vec<f64>> {
            let k = rows[0].len();
            let mut cols = vec![Vec::with_capacity(rows.len()); k + 1];
            for (i, r) in rows.iter().enumerate() {
                for j in 0..k {
                    cols[j].push(if i % 40 == 0 && j == 2 { f64::NAN } else { r[j] });
                }
                cols[k].push(7.0); // constant column
            }
            cols
        };
        let c_tr = to_cols(&x_tr);
        let c_va = to_cols(&x_va);
        let sc = Scaler::fit_cols(&c_tr);
        let d_tr = sc.apply_cols(&c_tr);
        let d_va = sc.apply_cols(&c_va);
        assert!(d_tr.x.iter().all(|v| v.is_finite()));
        assert!(d_va.x.iter().all(|v| v.is_finite()));

        for &(softness, constant_leaves) in &[(0.0, true), (0.25, true), (0.0, false), (0.25, false)] {
            let cfg = BoostConfig {
                params: Params { depth: 3, softness, linear_lambda: 15.0, huber: f64::INFINITY },
                lr: 0.05,
                max_rounds: 60,
                patience: 20,
                lambda_l2: 10.0,
                min_leaf: 30.0,
                subsample: 0.7,
                colsample: 0.8,
                constant_leaves,
                seed: 7,
            };
            let (trees, base, best) = boost_with_config(&d_tr, &y_tr, Some((&d_va, &y_va)), cfg);
            assert!(!trees.is_empty());
            let p = predict_all(&trees, base, &d_va, softness);
            let mse = p.iter().zip(&y_va).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / y_va.len() as f64;
            assert!((mse - best).abs() < 1e-9, "val mse {mse} != {best}");
        }
    }

    /// Uniform sample weights reproduce unweighted `boost_with_config`, and recency weights
    /// track a regime flip in the second half of the training data.
    #[test]
    fn weighted_soft_tracks_recency_regime_flip() {
        let mut rng = Rng(29);
        let n = 2400;
        let x: Vec<Vec<f64>> = (0..n).map(|_| (0..4).map(|_| rng.normal()).collect()).collect();
        // First half: y = +2*x0; second half (recent): y = -2*x0.
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let sign = if i < n / 2 { 2.0 } else { -2.0 };
                sign * x[i][0] + 0.3 * rng.normal()
            })
            .collect();
        let x_te: Vec<Vec<f64>> = (0..600).map(|_| (0..4).map(|_| rng.normal()).collect()).collect();
        let y_te: Vec<f64> = x_te.iter().map(|r| -2.0 * r[0]).collect();

        let sc = Scaler::fit(&x);
        let d_tr = sc.apply(&x);
        let d_te = sc.apply(&x_te);
        let cfg = BoostConfig {
            params: Params { depth: 3, softness: 0.0, linear_lambda: 15.0, huber: f64::INFINITY },
            lr: 0.05,
            max_rounds: 60,
            patience: 20,
            lambda_l2: 10.0,
            min_leaf: 30.0,
            subsample: 0.8,
            colsample: 1.0,
            constant_leaves: true,
            seed: 42,
        };

        let (t_none, b_none, _) = boost_with_config(&d_tr, &y, None, cfg);
        let p_none = predict_all(&t_none, b_none, &d_te, 0.0);
        let ones = vec![3.5; n];
        let (t_unif, b_unif, _) = boost_with_config_weighted(&d_tr, &y, Some(&ones), None, cfg);
        let p_unif = predict_all(&t_unif, b_unif, &d_te, 0.0);
        let max_diff = p_none.iter().zip(&p_unif).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(max_diff < 1e-12, "uniform weights diverged from None by {max_diff}");

        let rec_w: Vec<f64> = (0..n).map(|i| 0.5f64.powf(((n - 1 - i) as f64) / 200.0)).collect();
        let (t_rec, b_rec, _) = boost_with_config_weighted(&d_tr, &y, Some(&rec_w), None, cfg);
        let p_rec = predict_all(&t_rec, b_rec, &d_te, 0.0);
        let mse_none = p_none.iter().zip(&y_te).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / y_te.len() as f64;
        let mse_rec = p_rec.iter().zip(&y_te).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / y_te.len() as f64;
        assert!(mse_rec < 0.25 * mse_none, "recency MSE {mse_rec} did not beat unweighted {mse_none}");
    }
}

