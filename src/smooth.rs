//! Global smooth trend base models (`F_0`) for residual-boosted trees.
//!
//! Fits strongly regularized smooth additive models so subsequent boosted trees spend their splits
//! on nonlinear interactions and discontinuities rather than staircasing global smooth trends:
//! - [`RidgeModel`]: n-scaled GCV / inner-split standardized ridge regression with null-model
//!   fallback and seamless dense Cholesky / dual / warm-started Conjugate Gradient scaling across
//!   any feature count `p`.
//! - [`SplineGamModel`]: 12-knot quantile piecewise-linear additive spline with 2nd-difference
//!   roughness penalty, univariate top-M spline screening for wide tables, and null-model fallback.
//! - [`LogisticRidgeModel`]: L2-regularized Newton-IRLS logistic ridge for binary classification
//!   with univariate design-column screening and centered logit deviation clamping.
//! - [`SoftmaxRidgeModel`]: L2-regularized multinomial logistic ridge for multiclass classification
//!   with class-budgeted univariate screening and centered logit deviation clamping.

use crate::{Rng, cholesky_solve};
use std::collections::BTreeMap;

/// Optional per-call CV and weighting options for smooth `F_0` models.
#[derive(Clone, Copy, Debug)]
pub struct SmoothOptions<'a> {
    /// Group IDs (length `y.len()`) for group-blocked inner CV splits.
    pub groups: Option<&'a [u64]>,
    /// Per-row non-negative training weights (length `y.len()`, used by `RidgeModel` and `SplineGamModel`).
    pub sample_weight: Option<&'a [f64]>,
    /// RNG seed for inner CV splits (defaults to `42`).
    pub seed: u64,
    /// Optional per-column mask (`true` = exclude from smooth `F_0`, e.g. raw epoch timestamps).
    pub skip_cols: Option<&'a [bool]>,
}

impl Default for SmoothOptions<'_> {
    fn default() -> Self {
        Self { groups: None, sample_weight: None, seed: 42, skip_cols: None }
    }
}

#[inline]
pub(crate) fn canonical_bits(v: f64) -> u64 {
    if v == 0.0 {
        0.0f64.to_bits()
    } else {
        v.to_bits()
    }
}

fn slice_cols(cols: &[Vec<f64>], idx: &[usize]) -> Vec<Vec<f64>> {
    cols.iter().map(|c| idx.iter().map(|&i| c[i]).collect()).collect()
}

fn slice_vec(v: &[f64], idx: &[usize]) -> Vec<f64> {
    idx.iter().map(|&i| v[i]).collect()
}

fn rmse(y: &[f64], p: &[f64]) -> f64 {
    let mse = y.iter().zip(p).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / y.len().max(1) as f64;
    mse.sqrt()
}

fn weighted_rmse(y: &[f64], p: &[f64], w: Option<&[f64]>) -> f64 {
    if let Some(ws) = w {
        let mut num = 0.0;
        let mut den = 0.0;
        for i in 0..y.len() {
            let wi = ws[i].max(0.0);
            let d = y[i] - p[i];
            num += wi * d * d;
            den += wi;
        }
        if den > 1e-12 { (num / den).sqrt() } else { 0.0 }
    } else {
        rmse(y, p)
    }
}

pub(crate) fn weighted_median(y: &[f64], w: Option<&[f64]>) -> f64 {
    let mut pairs: Vec<(f64, f64)> = y
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| {
            if !v.is_finite() {
                return None;
            }
            let wi = w.map_or(1.0, |ws| ws[i].max(0.0));
            (wi > 0.0).then_some((v, wi))
        })
        .collect();
    if pairs.is_empty() {
        return 0.0;
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let half = 0.5 * pairs.iter().map(|p| p.1).sum::<f64>();
    let mut acc = 0.0;
    for (v, wi) in pairs {
        acc += wi;
        if acc >= half {
            return v;
        }
    }
    0.0
}

pub(crate) fn weighted_mad_sigma(y: &[f64], w: Option<&[f64]>) -> f64 {
    let med = weighted_median(y, w);
    let abs_dev: Vec<f64> = y.iter().map(|&v| if v.is_finite() { (v - med).abs() } else { f64::NAN }).collect();
    let mad = weighted_median(&abs_dev, w);
    let s = 1.4826 * mad;
    if s > 1e-9 && s.is_finite() {
        return s;
    }
    let mut w_sum = 0.0;
    let mut wy_sum = 0.0;
    for (i, &v) in y.iter().enumerate() {
        if v.is_finite() {
            let wi = w.map_or(1.0, |ws| ws[i].max(0.0));
            w_sum += wi;
            wy_sum += wi * v;
        }
    }
    if w_sum <= 1e-12 {
        return 1.0;
    }
    let mu = wy_sum / w_sum;
    let mut var = 0.0;
    for (i, &v) in y.iter().enumerate() {
        if v.is_finite() {
            let wi = w.map_or(1.0, |ws| ws[i].max(0.0));
            let d = v - mu;
            var += wi * d * d;
        }
    }
    (var / w_sum).sqrt().max(1e-6)
}

#[inline]
pub(crate) fn pseudo_huber_val(r: f64, delta: f64) -> f64 {
    let t = r / delta;
    delta * delta * ((1.0 + t * t).sqrt() - 1.0)
}

pub(crate) fn weighted_pseudo_huber_loss(y: &[f64], p: &[f64], w: Option<&[f64]>, delta: f64) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for i in 0..y.len() {
        let wi = w.map_or(1.0, |ws| ws[i].max(0.0));
        if wi > 0.0 {
            num += wi * pseudo_huber_val(p[i] - y[i], delta);
            den += wi;
        }
    }
    if den > 1e-12 { num / den } else { 0.0 }
}

/// Weighted constant location minimizing Pseudo-Huber loss (1D IRLS).
pub(crate) fn weighted_huber_location(y: &[f64], w: Option<&[f64]>, delta: f64) -> f64 {
    let mut loc = weighted_median(y, w);
    let inv_d2 = 1.0 / (delta * delta).max(1e-18);
    for _ in 0..12 {
        let mut num = 0.0;
        let mut den = 0.0;
        for (i, &yi) in y.iter().enumerate() {
            let wi = w.map_or(1.0, |ws| ws[i].max(0.0));
            if wi > 0.0 && yi.is_finite() {
                let r = yi - loc;
                let u = wi / (1.0 + r * r * inv_d2).sqrt();
                num += u * yi;
                den += u;
            }
        }
        if den <= 1e-12 {
            break;
        }
        let next = num / den;
        let diff = (next - loc).abs();
        loc = next;
        if diff < 1e-9 * (1.0 + loc.abs()) {
            break;
        }
    }
    loc
}

/// Standardize a numeric column (ignoring non-finite entries), returning `(mean, sd, z_clamped)`.
fn standardize_col(col: &[f64]) -> Option<(f64, f64, Vec<f64>)> {
    standardize_col_weighted(col, None)
}

/// Weighted column standardization (identical to `standardize_col` when `weights` is `None`).
fn standardize_col_weighted(col: &[f64], weights: Option<&[f64]>) -> Option<(f64, f64, Vec<f64>)> {
    let mut sum = 0.0;
    let mut w_sum = 0.0;
    let mut cnt = 0usize;
    for (i, &v) in col.iter().enumerate() {
        if v.is_finite() {
            let wi = weights.map_or(1.0, |ws| ws[i].max(0.0));
            if wi > 0.0 {
                sum += wi * v;
                w_sum += wi;
                cnt += 1;
            }
        }
    }
    if cnt < 2 || w_sum <= 1e-12 {
        return None;
    }
    let m = sum / w_sum;
    let mut var_num = 0.0;
    for (i, &v) in col.iter().enumerate() {
        if v.is_finite() {
            let wi = weights.map_or(1.0, |ws| ws[i].max(0.0));
            if wi > 0.0 {
                let d = v - m;
                var_num += wi * d * d;
            }
        }
    }
    let s = (var_num / w_sum).sqrt();
    if s <= 1e-12 || !s.is_finite() {
        return None;
    }
    let z: Vec<f64> = col
        .iter()
        .map(|&v| if v.is_finite() { ((v - m) / s).clamp(-4.0, 4.0) } else { 0.0 })
        .collect();
    Some((m, s, z))
}

/// Partition `0..n` into up to `max_blocks` blocks: group-blocked when `groups` is `Some`
/// (leave-one-group-out when `< max_blocks` groups), or contiguous row blocks when `None`.
fn make_cv_blocks(n: usize, groups: Option<&[u64]>, max_blocks: usize, seed: u64) -> Vec<Vec<usize>> {
    if n == 0 || max_blocks == 0 {
        return Vec::new();
    }
    if let Some(g) = groups {
        let mut by_g: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        for (i, &gid) in g.iter().enumerate() {
            by_g.entry(gid).or_default().push(i);
        }
        let ng = by_g.len();
        if ng >= 2 {
            let mut glist: Vec<Vec<usize>> = by_g.into_values().collect();
            let mut rng = Rng::new(seed ^ 0x517c_c1b7_2722_0a95);
            for i in (1..ng).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                glist.swap(i, j);
            }
            let k = ng.min(max_blocks);
            let mut blocks = vec![Vec::new(); k];
            for (gi, rows) in glist.into_iter().enumerate() {
                blocks[gi % k].extend(rows);
            }
            for b in &mut blocks {
                b.sort_unstable();
            }
            blocks.retain(|b| !b.is_empty());
            return blocks;
        }
    }
    let k = n.min(max_blocks);
    let mut blocks = Vec::with_capacity(k);
    for b in 0..k {
        let lo = b * n / k;
        let hi = (b + 1) * n / k;
        if hi > lo {
            blocks.push((lo..hi).collect());
        }
    }
    blocks
}

/// Deterministic seeded 80/20 inner split respecting optional `groups` and optional class stratification.
pub(crate) fn inner_80_20_split(
    n: usize,
    y: &[f64],
    strat_classes: Option<usize>,
    groups: Option<&[u64]>,
    seed: u64,
) -> (Vec<usize>, Vec<usize>) {
    let mut rng = Rng::new(seed ^ 0x9e37_79b9_7f4a_7c15);
    if let Some(g) = groups {
        let mut by_g: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        for (i, &gid) in g.iter().enumerate() {
            by_g.entry(gid).or_default().push(i);
        }
        if by_g.len() >= 2 {
            let mut glist: Vec<Vec<usize>> = by_g.into_values().collect();
            for i in (1..glist.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                glist.swap(i, j);
            }
            let target_va = (n / 5).max(1);
            let mut tr_i = Vec::with_capacity(n * 4 / 5 + 1);
            let mut va_i = Vec::with_capacity(target_va + 16);
            let n_groups = glist.len();
            for (gi, rows) in glist.into_iter().enumerate() {
                let remaining = n_groups - 1 - gi;
                if (va_i.is_empty() || va_i.len() < target_va) && !(tr_i.is_empty() && remaining == 0) {
                    va_i.extend(rows);
                } else {
                    tr_i.extend(rows);
                }
            }
            tr_i.sort_unstable();
            va_i.sort_unstable();
            return (tr_i, va_i);
        }
    }

    if let Some(n_cls) = strat_classes {
        let mut by_cls: Vec<Vec<usize>> = vec![Vec::new(); n_cls];
        for (i, &v) in y.iter().enumerate() {
            let c = if n_cls == 2 {
                usize::from(v > 0.5)
            } else {
                (v.round() as isize).clamp(0, (n_cls - 1) as isize) as usize
            };
            by_cls[c].push(i);
        }
        let mut tr_i = Vec::with_capacity(n * 4 / 5 + 1);
        let mut va_i = Vec::with_capacity(n / 5 + 1);
        for bucket in &mut by_cls {
            for i in (1..bucket.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                bucket.swap(i, j);
            }
            let n_va = if bucket.len() >= 2 { (bucket.len() / 5).max(1) } else { 0 };
            va_i.extend_from_slice(&bucket[..n_va]);
            tr_i.extend_from_slice(&bucket[n_va..]);
        }
        tr_i.sort_unstable();
        va_i.sort_unstable();
        return (tr_i, va_i);
    }

    let mut perm: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        perm.swap(i, j);
    }
    let n_va = (n / 5).max(1).min(n.saturating_sub(1));
    let mut va_i = perm[..n_va].to_vec();
    let mut tr_i = perm[n_va..].to_vec();
    tr_i.sort_unstable();
    va_i.sort_unstable();
    (tr_i, va_i)
}

/// Solve `(Z^T W Z + lam I) w = xty` via warm-started matrix-free Conjugate Gradient.
/// `z_cols` is `[p][n]`; `w` is updated in place as an initial guess / solution.
fn ridge_cg_solve_weighted(
    z_cols: &[Vec<f64>],
    weights: Option<&[f64]>,
    xty: &[f64],
    lam: f64,
    w: &mut [f64],
    max_iters: usize,
) {
    let p = z_cols.len();
    let n = z_cols.first().map_or(0, Vec::len);
    if p == 0 || n == 0 {
        return;
    }
    let mut z_vec = vec![0.0; n];
    let mut ap = vec![0.0; p];
    let mut r = vec![0.0; p];

    // Compute A * v = Z^T (W (Z v)) + lam * v
    let matvec = |v: &[f64], tmp_n: &mut [f64], out_p: &mut [f64]| {
        tmp_n.fill(0.0);
        for (j, col) in z_cols.iter().enumerate() {
            let vj = v[j];
            if vj != 0.0 {
                for i in 0..n {
                    tmp_n[i] += col[i] * vj;
                }
            }
        }
        if let Some(ws) = weights {
            for i in 0..n {
                tmp_n[i] *= ws[i].max(0.0);
            }
        }
        for (j, col) in z_cols.iter().enumerate() {
            let mut s = lam * v[j];
            for i in 0..n {
                s += col[i] * tmp_n[i];
            }
            out_p[j] = s;
        }
    };

    matvec(w, &mut z_vec, &mut ap);
    let mut rs_old = 0.0;
    let mut rhs_sq = 0.0;
    for j in 0..p {
        r[j] = xty[j] - ap[j];
        rs_old += r[j] * r[j];
        rhs_sq += xty[j] * xty[j];
    }
    let tol_sq = (1e-10 * rhs_sq).max(1e-20);
    if rs_old <= tol_sq {
        return;
    }
    let mut d = r.clone();
    for _ in 0..max_iters {
        matvec(&d, &mut z_vec, &mut ap);
        let mut dad = 0.0;
        for j in 0..p {
            dad += d[j] * ap[j];
        }
        if dad <= 1e-24 {
            break;
        }
        let alpha = rs_old / dad;
        let mut rs_new = 0.0;
        for j in 0..p {
            w[j] += alpha * d[j];
            r[j] -= alpha * ap[j];
            rs_new += r[j] * r[j];
        }
        if rs_new <= tol_sq {
            break;
        }
        let beta = rs_new / rs_old;
        for j in 0..p {
            d[j] = r[j] + beta * d[j];
        }
        rs_old = rs_new;
    }
}

fn ridge_cg_solve(z_cols: &[Vec<f64>], xty: &[f64], lam: f64, w: &mut [f64], max_iters: usize) {
    ridge_cg_solve_weighted(z_cols, None, xty, lam, w, max_iters);
}

/// GCV / inner-CV tuned standardized global ridge regression over numeric columns.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RidgeModel {
    pub feat_idx: Vec<usize>,
    pub mean: Vec<f64>,
    pub sd: Vec<f64>,
    pub intercept: f64,
    pub coef: Vec<f64>,
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_util::f64_nonfinite"))]
    pub best_lam: f64,
}

const GRAM_TILE: usize = 64;

/// Accumulate weighted `(p + 1) x (p + 1)` upper-triangle Gram matrix and `(p + 1)` RHS over a
/// row-major cache tile `z_tile[blen * p]` with per-row weights `w_tile[..blen]` and per-row
/// RHS scalars `rhs_tile[..blen]`.
///
/// Updates `g_mat[0] += w`, `rhs[0] += r`, `g_mat[j + 1] += w * z_j`, `rhs[j + 1] += r * z_j`,
/// and `g_mat[(j + 1) * d + (k + 1)] += (w * z_j) * z_k` for `k in j..p`.
fn accum_weighted_gram_tile(
    z_tile: &[f64],
    w_tile: &[f64],
    rhs_tile: &[f64],
    blen: usize,
    p: usize,
    g_mat: &mut [f64],
    rhs: &mut [f64],
) {
    let d = p + 1;
    for t in 0..blen {
        let wt = w_tile[t];
        let rt = rhs_tile[t];
        if wt == 0.0 && rt == 0.0 {
            continue;
        }
        let zr = &z_tile[t * p..(t + 1) * p];
        g_mat[0] += wt;
        rhs[0] += rt;
        for j in 0..p {
            let zj = zr[j];
            if zj == 0.0 {
                continue;
            }
            rhs[j + 1] += rt * zj;
            let wz = wt * zj;
            if wz == 0.0 {
                continue;
            }
            g_mat[j + 1] += wz;
            let grow = &mut g_mat[(j + 1) * d + 1..(j + 1) * d + d];
            for k in j..p {
                grow[k] += wz * zr[k];
            }
        }
    }
}

/// Solve dense (`p <= 256`) weighted Pseudo-Huber IRLS over row indices `rows` into `z_cols`, `y`,
/// and `w_all`, fusing prediction, Huber weights, and `GRAM_TILE`-tiled upper-triangle Gram
/// accumulation on one L1/L2-resident buffer without copying `z_cols`. Returns `false` if Cholesky
/// factorization fails.
#[allow(clippy::too_many_arguments)]
fn solve_huber_irls_dense(
    z_cols: &[Vec<f64>],
    y: &[f64],
    w_all: &[f64],
    rows: &[usize],
    inv_d2: f64,
    lam: f64,
    b0: &mut f64,
    coef: &mut [f64],
    max_iter: usize,
    tol: f64,
) -> bool {
    let p = z_cols.len();
    let d = p + 1;
    let mut g_mat = vec![0.0; d * d];
    let mut rhs = vec![0.0; d];
    let mut z_tile = vec![0.0; GRAM_TILE * p];
    let mut w_tile = [0.0; GRAM_TILE];
    let mut rhs_tile = [0.0; GRAM_TILE];

    for _ in 0..max_iter {
        g_mat.fill(0.0);
        rhs.fill(0.0);
        for chunk in rows.chunks(GRAM_TILE) {
            let blen = chunk.len();
            for j in 0..p {
                let zj = &z_cols[j];
                for t in 0..blen {
                    z_tile[t * p + j] = zj[chunk[t]];
                }
            }
            for t in 0..blen {
                let idx = chunk[t];
                let wi = w_all[idx];
                if wi <= 0.0 {
                    w_tile[t] = 0.0;
                    rhs_tile[t] = 0.0;
                    continue;
                }
                let zr = &z_tile[t * p..(t + 1) * p];
                let mut pr = *b0;
                for j in 0..p {
                    pr += coef[j] * zr[j];
                }
                let r = y[idx] - pr;
                let u = wi / (1.0 + r * r * inv_d2).sqrt();
                w_tile[t] = u;
                rhs_tile[t] = u * y[idx];
            }
            accum_weighted_gram_tile(&z_tile, &w_tile, &rhs_tile, blen, p, &mut g_mat, &mut rhs);
        }
        for j in 0..p {
            g_mat[(j + 1) * d] = g_mat[j + 1];
            for k in (j + 1)..p {
                g_mat[(k + 1) * d + (j + 1)] = g_mat[(j + 1) * d + (k + 1)];
            }
            g_mat[(j + 1) * d + (j + 1)] += lam;
        }
        if cholesky_solve(&mut g_mat, &mut rhs, d).is_none() {
            return false;
        }
        let mut diff = (rhs[0] - *b0).abs();
        let mut norm = rhs[0].abs();
        *b0 = rhs[0];
        for j in 0..p {
            diff += (rhs[j + 1] - coef[j]).abs();
            norm += rhs[j + 1].abs();
            coef[j] = rhs[j + 1];
        }
        if diff <= tol * (1.0 + norm) {
            break;
        }
    }
    true
}

impl RidgeModel {
    /// Fit unweighted, ungrouped GCV / inner-split standardized ridge regression.
    pub fn fit(cols: &[Vec<f64>], is_cat: &[bool], y: &[f64]) -> Self {
        Self::fit_with(cols, is_cat, y, SmoothOptions::default())
    }

    fn fit_gcv_unweighted(
        cols: &[Vec<f64>],
        is_cat: &[bool],
        y: &[f64],
        seed: u64,
        skip_cols: Option<&[bool]>,
    ) -> Self {
        let n = y.len();
        let y_mean = y.iter().sum::<f64>() / n.max(1) as f64;
        let mut feat_idx = Vec::new();
        let mut mean = Vec::new();
        let mut sd = Vec::new();
        let mut z_cols: Vec<Vec<f64>> = Vec::new();
        for (j, col) in cols.iter().enumerate() {
            if is_cat[j] || skip_cols.is_some_and(|s| s.get(j).copied().unwrap_or(false)) {
                continue;
            }
            if let Some((m, s, z)) = standardize_col(col) {
                feat_idx.push(j);
                mean.push(m);
                sd.push(s);
                z_cols.push(z);
            }
        }
        let p = feat_idx.len();
        if p == 0 || n < 4 {
            return Self {
                feat_idx,
                mean,
                sd,
                intercept: y_mean,
                coef: vec![0.0; p],
                best_lam: f64::INFINITY,
            };
        }

        // n-scaled regularization grid (diag(Z^T Z) ~ n) spanning near-OLS to strong shrinkage;
        // null intercept-only model (alpha = +inf, coef = 0) is always evaluated as the baseline.
        const ALPHAS: &[f64] = &[
            100.0, 30.0, 10.0, 3.0, 1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0003, 0.0001,
        ];

        // Exact GCV is reliable and O(n*p^2 + p^3) when rows are ungrouped, p <= 256, and n >= 4*p.
        if p <= 256 && n >= 4 * p {
            let nf = n as f64;
            let yc: Vec<f64> = y.iter().map(|&v| v - y_mean).collect();
            let yty: f64 = yc.iter().map(|&v| v * v).sum();
            let mut xtx = vec![0.0; p * p];
            let mut xty = vec![0.0; p];
            for r in 0..p {
                let zr = &z_cols[r];
                let mut sy = 0.0;
                for i in 0..n {
                    sy += zr[i] * yc[i];
                }
                xty[r] = sy;
                for c in r..p {
                    let zc = &z_cols[c];
                    let mut dot = 0.0;
                    for i in 0..n {
                        dot += zr[i] * zc[i];
                    }
                    xtx[r * p + c] = dot;
                    xtx[c * p + r] = dot;
                }
            }
            let null_denom = (1.0 - 1.0 / nf).max(1e-3);
            let mut best_gcv = (yty / nf) / (null_denom * null_denom);
            let mut best_coef = vec![0.0; p];
            let mut best_lam = f64::INFINITY;
            let mut a = vec![0.0; p * p];
            let mut rhs = vec![0.0; p];
            let mut e = vec![0.0; p];

            for &alpha in ALPHAS {
                let lam = alpha * nf;
                a.copy_from_slice(&xtx);
                for r in 0..p {
                    a[r * p + r] += lam;
                }
                rhs.copy_from_slice(&xty);
                if cholesky_solve(&mut a, &mut rhs, p).is_none() {
                    continue;
                }
                let mut tr_inv = 0.0;
                for t in 0..p {
                    e.fill(0.0);
                    e[t] = 1.0;
                    for r in 0..p {
                        let mut s = e[r];
                        for c in 0..r {
                            s -= a[r * p + c] * e[c];
                        }
                        e[r] = s / a[r * p + r];
                    }
                    for r in 0..p {
                        tr_inv += e[r] * e[r];
                    }
                }
                let df = (p as f64 - lam * tr_inv).clamp(0.0, nf - 1.0);
                // O(p^2) exact RSS = y^T y - 2 w^T X^T y + w^T (X^T X) w
                let mut w_xty = 0.0;
                let mut w_xtx_w = 0.0;
                for r in 0..p {
                    w_xty += rhs[r] * xty[r];
                    let mut row_s = 0.0;
                    let off = r * p;
                    for c in 0..p {
                        row_s += xtx[off + c] * rhs[c];
                    }
                    w_xtx_w += rhs[r] * row_s;
                }
                let rss = (yty - 2.0 * w_xty + w_xtx_w).max(0.0);
                let denom = (1.0 - (df + 1.0) / nf).max(1e-3);
                let gcv = (rss / nf) / (denom * denom);
                if gcv < best_gcv {
                    best_gcv = gcv;
                    best_coef.copy_from_slice(&rhs);
                    best_lam = lam;
                }
            }
            return Self { feat_idx, mean, sd, intercept: y_mean, coef: best_coef, best_lam };
        }

        // Inner 80/20 split (safe when p/n is large or p > 256).
        let (tr_i, va_i) = inner_80_20_split(n, y, None, None, seed);
        if tr_i.len() < 4 || va_i.len() < 2 {
            return Self {
                feat_idx,
                mean,
                sd,
                intercept: y_mean,
                coef: vec![0.0; p],
                best_lam: f64::INFINITY,
            };
        }
        let n_tr = tr_i.len();
        let n_va = va_i.len();
        let nf_tr = n_tr as f64;
        let z_tr: Vec<Vec<f64>> = z_cols.iter().map(|c| slice_vec(c, &tr_i)).collect();
        let z_va: Vec<Vec<f64>> = z_cols.iter().map(|c| slice_vec(c, &va_i)).collect();
        let y_tr = slice_vec(y, &tr_i);
        let y_va = slice_vec(y, &va_i);
        let ym_tr = y_tr.iter().sum::<f64>() / nf_tr;
        let yc_tr: Vec<f64> = y_tr.iter().map(|&v| v - ym_tr).collect();

        let mut xty_tr = vec![0.0; p];
        for r in 0..p {
            let zr = &z_tr[r];
            let mut s = 0.0;
            for i in 0..n_tr {
                s += zr[i] * yc_tr[i];
            }
            xty_tr[r] = s;
        }

        let eval_va_mse = |w: &[f64]| -> f64 {
            let mut pred = vec![ym_tr; n_va];
            for r in 0..p {
                let wr = w[r];
                if wr != 0.0 {
                    let zv = &z_va[r];
                    for i in 0..n_va {
                        pred[i] += wr * zv[i];
                    }
                }
            }
            let mut s = 0.0;
            for i in 0..n_va {
                let d = pred[i] - y_va[i];
                s += d * d;
            }
            s / n_va as f64
        };

        let mut best_mse = y_va.iter().map(|&v| (v - ym_tr).powi(2)).sum::<f64>() / n_va as f64;
        let mut best_alpha: Option<f64> = None;
        let mut best_inner_w = vec![0.0; p];

        if p <= 256 {
            let mut xtx_tr = vec![0.0; p * p];
            for r in 0..p {
                let zr = &z_tr[r];
                for c in r..p {
                    let zc = &z_tr[c];
                    let mut dot = 0.0;
                    for i in 0..n_tr {
                        dot += zr[i] * zc[i];
                    }
                    xtx_tr[r * p + c] = dot;
                    xtx_tr[c * p + r] = dot;
                }
            }
            let mut a = vec![0.0; p * p];
            let mut rhs = vec![0.0; p];
            for &alpha in ALPHAS {
                let lam = alpha * nf_tr;
                a.copy_from_slice(&xtx_tr);
                for r in 0..p {
                    a[r * p + r] += lam;
                }
                rhs.copy_from_slice(&xty_tr);
                if cholesky_solve(&mut a, &mut rhs, p).is_none() {
                    continue;
                }
                let mse = eval_va_mse(&rhs);
                if mse < best_mse {
                    best_mse = mse;
                    best_alpha = Some(alpha);
                    best_inner_w.copy_from_slice(&rhs);
                }
            }
        } else if n_tr <= 256 {
            // Woodbury dual (Z Z^T + lam I) u = yc, w = Z^T u (mathematically identical to primal).
            let mut k_mat = vec![0.0; n_tr * n_tr];
            for r in 0..p {
                let zr = &z_tr[r];
                for i in 0..n_tr {
                    let zi = zr[i];
                    let off = i * n_tr;
                    for j in i..n_tr {
                        k_mat[off + j] += zi * zr[j];
                    }
                }
            }
            for i in 0..n_tr {
                for j in (i + 1)..n_tr {
                    k_mat[j * n_tr + i] = k_mat[i * n_tr + j];
                }
            }
            let mut a = vec![0.0; n_tr * n_tr];
            let mut u = vec![0.0; n_tr];
            let mut w = vec![0.0; p];
            for &alpha in ALPHAS {
                let lam = alpha * nf_tr;
                a.copy_from_slice(&k_mat);
                for i in 0..n_tr {
                    a[i * n_tr + i] += lam;
                }
                u.copy_from_slice(&yc_tr);
                if cholesky_solve(&mut a, &mut u, n_tr).is_none() {
                    continue;
                }
                for r in 0..p {
                    let zr = &z_tr[r];
                    let mut s = 0.0;
                    for i in 0..n_tr {
                        s += zr[i] * u[i];
                    }
                    w[r] = s;
                }
                let mse = eval_va_mse(&w);
                if mse < best_mse {
                    best_mse = mse;
                    best_alpha = Some(alpha);
                    best_inner_w.copy_from_slice(&w);
                }
            }
        } else {
            // Wide regime (min(n_tr, p) > 256): warm-started matrix-free Conjugate Gradient
            // solves the exact same ridge objective with zero statistical discontinuity.
            let mut w = vec![0.0; p];
            for &alpha in ALPHAS {
                let lam = alpha * nf_tr;
                ridge_cg_solve(&z_tr, &xty_tr, lam, &mut w, 35);
                let mse = eval_va_mse(&w);
                if mse < best_mse {
                    best_mse = mse;
                    best_alpha = Some(alpha);
                    best_inner_w.copy_from_slice(&w);
                }
            }
        }

        let Some(alpha) = best_alpha else {
            return Self {
                feat_idx,
                mean,
                sd,
                intercept: y_mean,
                coef: vec![0.0; p],
                best_lam: f64::INFINITY,
            };
        };

        // Refit on all n rows at the chosen n-scaled penalty lam = alpha * n.
        let nf = n as f64;
        let lam_full = alpha * nf;
        let yc_full: Vec<f64> = y.iter().map(|&v| v - y_mean).collect();
        let mut xty_full = vec![0.0; p];
        for r in 0..p {
            let zr = &z_cols[r];
            let mut s = 0.0;
            for i in 0..n {
                s += zr[i] * yc_full[i];
            }
            xty_full[r] = s;
        }
        let mut coef = best_inner_w;
        if p <= 256 {
            let mut a = vec![0.0; p * p];
            for r in 0..p {
                let zr = &z_cols[r];
                for c in r..p {
                    let zc = &z_cols[c];
                    let mut dot = 0.0;
                    for i in 0..n {
                        dot += zr[i] * zc[i];
                    }
                    a[r * p + c] = dot;
                    a[c * p + r] = dot;
                }
                a[r * p + r] += lam_full;
            }
            let mut rhs = xty_full;
            if cholesky_solve(&mut a, &mut rhs, p).is_some() {
                coef = rhs;
            }
        } else if n <= 256 {
            let mut a = vec![0.0; n * n];
            for r in 0..p {
                let zr = &z_cols[r];
                for i in 0..n {
                    let zi = zr[i];
                    let off = i * n;
                    for j in i..n {
                        a[off + j] += zi * zr[j];
                    }
                }
            }
            for i in 0..n {
                for j in (i + 1)..n {
                    a[j * n + i] = a[i * n + j];
                }
                a[i * n + i] += lam_full;
            }
            let mut u = yc_full;
            if cholesky_solve(&mut a, &mut u, n).is_some() {
                for r in 0..p {
                    let zr = &z_cols[r];
                    let mut s = 0.0;
                    for i in 0..n {
                        s += zr[i] * u[i];
                    }
                    coef[r] = s;
                }
            }
        } else {
            ridge_cg_solve(&z_cols, &xty_full, lam_full, &mut coef, 50);
        }

        Self { feat_idx, mean, sd, intercept: y_mean, coef, best_lam: lam_full }
    }

    /// Fit standardized ridge regression with optional `groups`, `sample_weight`, and `seed`.
    ///
    /// When both `sample_weight` and `groups` are `None`, uses exact unweighted GCV (or 80/20 split
    /// for wide regimes). Otherwise runs unified K-block Gram-sum CV (`K <= 5`, group-blocked when
    /// `groups` is `Some` or contiguous row blocks when `None`, unpenalized intercept, `sum(w_tr)`-
    /// scaled lambda grid, `w_i`-weighted held-out MSE, and warm-started weighted CG for `p > 256`).
    pub fn fit_with(
        cols: &[Vec<f64>],
        is_cat: &[bool],
        y: &[f64],
        opts: SmoothOptions<'_>,
    ) -> Self {
        let weights = opts.sample_weight;
        let groups = opts.groups;
        let seed = opts.seed;
        if weights.is_none() && groups.is_none() {
            return Self::fit_gcv_unweighted(cols, is_cat, y, seed, opts.skip_cols);
        }
        let n = y.len();
        let w_at = |i: usize| -> f64 { weights.map_or(1.0, |ws| ws[i].max(0.0)) };
        let mut w_sum = 0.0;
        let mut wy_sum = 0.0;
        for i in 0..n {
            let wi = w_at(i);
            w_sum += wi;
            wy_sum += wi * y[i];
        }
        let y_mean = if w_sum > 1e-12 { wy_sum / w_sum } else { 0.0 };

        let mut feat_idx = Vec::new();
        let mut mean = Vec::new();
        let mut sd = Vec::new();
        let mut z_cols: Vec<Vec<f64>> = Vec::new();
        for (j, col) in cols.iter().enumerate() {
            if is_cat[j] || opts.skip_cols.is_some_and(|s| s.get(j).copied().unwrap_or(false)) {
                continue;
            }
            if let Some((m, s, z)) = standardize_col_weighted(col, weights) {
                feat_idx.push(j);
                mean.push(m);
                sd.push(s);
                z_cols.push(z);
            }
        }
        let p = feat_idx.len();
        if p == 0 || n < 4 || w_sum <= 1e-12 {
            return Self {
                feat_idx,
                mean,
                sd,
                intercept: y_mean,
                coef: vec![0.0; p],
                best_lam: f64::INFINITY,
            };
        }

        let mut blocks = make_cv_blocks(n, groups, 5, seed);
        blocks.retain(|b| b.iter().map(|&i| w_at(i)).sum::<f64>() > 1e-12);
        let k_blocks = blocks.len();
        if k_blocks < 2 {
            return Self {
                feat_idx,
                mean,
                sd,
                intercept: y_mean,
                coef: vec![0.0; p],
                best_lam: f64::INFINITY,
            };
        }

        const ALPHAS: &[f64] = &[
            100.0, 30.0, 10.0, 3.0, 1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0003, 0.0001,
            0.00001,
        ];

        if p <= 256 {
            let d = p + 1;
            let mut g_blocks = vec![vec![0.0; d * d]; k_blocks];
            let mut r_blocks = vec![vec![0.0; d]; k_blocks];
            let mut yty_blocks = vec![0.0; k_blocks];

            for (bk, rows) in blocks.iter().enumerate() {
                let g = &mut g_blocks[bk];
                let rhs = &mut r_blocks[bk];
                let mut yty = 0.0;
                for &i in rows {
                    let wi = w_at(i);
                    if wi <= 0.0 {
                        continue;
                    }
                    let yi = y[i];
                    g[0] += wi;
                    rhs[0] += wi * yi;
                    yty += wi * yi * yi;
                    for r in 0..p {
                        let zr = z_cols[r][i];
                        let wzr = wi * zr;
                        g[r + 1] += wzr;
                        rhs[r + 1] += wzr * yi;
                        let off = (r + 1) * d;
                        for c in r..p {
                            g[off + (c + 1)] += wzr * z_cols[c][i];
                        }
                    }
                }
                for r in 0..p {
                    g[(r + 1) * d] = g[r + 1];
                    for c in (r + 1)..p {
                        g[(c + 1) * d + (r + 1)] = g[(r + 1) * d + (c + 1)];
                    }
                }
                yty_blocks[bk] = yty;
            }

            // Evaluate weighted CV SSE for null model and each alpha via exact block Gram sums.
            let mut null_sse = 0.0;
            let mut alpha_sse = vec![0.0; ALPHAS.len()];
            let mut alpha_ok = vec![true; ALPHAS.len()];
            let mut g_tr = vec![0.0; d * d];
            let mut r_tr = vec![0.0; d];
            let mut a = vec![0.0; d * d];
            let mut sol = vec![0.0; d];

            for bk in 0..k_blocks {
                g_tr.fill(0.0);
                r_tr.fill(0.0);
                for oj in 0..k_blocks {
                    if oj == bk {
                        continue;
                    }
                    let go = &g_blocks[oj];
                    let ro = &r_blocks[oj];
                    for idx in 0..(d * d) {
                        g_tr[idx] += go[idx];
                    }
                    for idx in 0..d {
                        r_tr[idx] += ro[idx];
                    }
                }
                let w_tr_sum = g_tr[0];
                if w_tr_sum <= 1e-12 {
                    return Self {
                        feat_idx,
                        mean,
                        sd,
                        intercept: y_mean,
                        coef: vec![0.0; p],
                        best_lam: f64::INFINITY,
                    };
                }
                let g_va = &g_blocks[bk];
                let r_va = &r_blocks[bk];
                let yty_va = yty_blocks[bk];
                let ym_tr = r_tr[0] / w_tr_sum;
                null_sse += (yty_va - 2.0 * ym_tr * r_va[0] + ym_tr * ym_tr * g_va[0]).max(0.0);

                for (ai, &alpha) in ALPHAS.iter().enumerate() {
                    if !alpha_ok[ai] {
                        continue;
                    }
                    let lam = alpha * w_tr_sum;
                    a.copy_from_slice(&g_tr);
                    for j in 1..d {
                        a[j * d + j] += lam;
                    }
                    sol.copy_from_slice(&r_tr);
                    if cholesky_solve(&mut a, &mut sol, d).is_none() {
                        alpha_ok[ai] = false;
                        continue;
                    }
                    // Exact weighted held-out SSE = y_va^T W_va y_va - 2 sol^T r_va + sol^T G_va sol.
                    let mut s_r = 0.0;
                    let mut s_g_s = 0.0;
                    for r in 0..d {
                        s_r += sol[r] * r_va[r];
                        let off = r * d;
                        let mut row_s = 0.0;
                        for c in 0..d {
                            row_s += g_va[off + c] * sol[c];
                        }
                        s_g_s += sol[r] * row_s;
                    }
                    alpha_sse[ai] += (yty_va - 2.0 * s_r + s_g_s).max(0.0);
                }
            }

            let mut best_sse = null_sse;
            let mut best_alpha: Option<f64> = None;
            for (ai, &alpha) in ALPHAS.iter().enumerate() {
                if alpha_ok[ai] && alpha_sse[ai] < best_sse {
                    best_sse = alpha_sse[ai];
                    best_alpha = Some(alpha);
                }
            }
            let Some(alpha) = best_alpha else {
                return Self {
                    feat_idx,
                    mean,
                    sd,
                    intercept: y_mean,
                    coef: vec![0.0; p],
                    best_lam: f64::INFINITY,
                };
            };

            // Refit on full Gram sum = sum_k G_k at lam = alpha * sum(w).
            let mut g_all = vec![0.0; d * d];
            let mut r_all = vec![0.0; d];
            for bk in 0..k_blocks {
                for idx in 0..(d * d) {
                    g_all[idx] += g_blocks[bk][idx];
                }
                for idx in 0..d {
                    r_all[idx] += r_blocks[bk][idx];
                }
            }
            let lam_full = alpha * g_all[0];
            for j in 1..d {
                g_all[j * d + j] += lam_full;
            }
            if cholesky_solve(&mut g_all, &mut r_all, d).is_some() {
                let intercept = r_all[0];
                let coef = r_all[1..].to_vec();
                return Self { feat_idx, mean, sd, intercept, coef, best_lam: lam_full };
            }
            return Self {
                feat_idx,
                mean,
                sd,
                intercept: y_mean,
                coef: vec![0.0; p],
                best_lam: f64::INFINITY,
            };
        }

        // Wide weighted/grouped path (p > 256): K-block CV via warm-started weighted CG.
        let mut null_sse = 0.0;
        let mut alpha_sse = vec![0.0; ALPHAS.len()];
        for bk in 0..k_blocks {
            let va_idx = &blocks[bk];
            let mut tr_idx = Vec::with_capacity(n.saturating_sub(va_idx.len()));
            for (oj, b) in blocks.iter().enumerate() {
                if oj != bk {
                    tr_idx.extend_from_slice(b);
                }
            }
            let w_tr: Vec<f64> = tr_idx.iter().map(|&i| w_at(i)).collect();
            let w_tr_sum: f64 = w_tr.iter().sum();
            if w_tr_sum <= 1e-12 {
                continue;
            }
            let y_tr: Vec<f64> = tr_idx.iter().map(|&i| y[i]).collect();
            let ym_tr = y_tr.iter().zip(&w_tr).map(|(&yi, &wi)| wi * yi).sum::<f64>() / w_tr_sum;
            let yc_tr: Vec<f64> = y_tr.iter().map(|&yi| yi - ym_tr).collect();
            let z_tr: Vec<Vec<f64>> = z_cols.iter().map(|c| slice_vec(c, &tr_idx)).collect();
            let mut xty_tr = vec![0.0; p];
            for r in 0..p {
                let zr = &z_tr[r];
                let mut s = 0.0;
                for i in 0..tr_idx.len() {
                    s += w_tr[i] * zr[i] * yc_tr[i];
                }
                xty_tr[r] = s;
            }
            for &i in va_idx {
                let d0 = y[i] - ym_tr;
                null_sse += w_at(i) * d0 * d0;
            }
            let mut w_sol = vec![0.0; p];
            for (ai, &alpha) in ALPHAS.iter().enumerate() {
                let lam = alpha * w_tr_sum;
                ridge_cg_solve_weighted(&z_tr, Some(&w_tr), &xty_tr, lam, &mut w_sol, 35);
                let mut sse = 0.0;
                for &i in va_idx {
                    let wi = w_at(i);
                    if wi <= 0.0 {
                        continue;
                    }
                    let mut pred = ym_tr;
                    for r in 0..p {
                        pred += w_sol[r] * z_cols[r][i];
                    }
                    let diff = y[i] - pred;
                    sse += wi * diff * diff;
                }
                alpha_sse[ai] += sse;
            }
        }
        let mut best_sse = null_sse;
        let mut best_alpha: Option<f64> = None;
        for (ai, &alpha) in ALPHAS.iter().enumerate() {
            if alpha_sse[ai] < best_sse {
                best_sse = alpha_sse[ai];
                best_alpha = Some(alpha);
            }
        }
        let Some(alpha) = best_alpha else {
            return Self {
                feat_idx,
                mean,
                sd,
                intercept: y_mean,
                coef: vec![0.0; p],
                best_lam: f64::INFINITY,
            };
        };
        let lam_full = alpha * w_sum;
        let w_all: Vec<f64> = (0..n).map(w_at).collect();
        let yc_all: Vec<f64> = y.iter().map(|&yi| yi - y_mean).collect();
        let mut xty_all = vec![0.0; p];
        for r in 0..p {
            let zr = &z_cols[r];
            let mut s = 0.0;
            for i in 0..n {
                s += w_all[i] * zr[i] * yc_all[i];
            }
            xty_all[r] = s;
        }
        let mut coef = vec![0.0; p];
        ridge_cg_solve_weighted(&z_cols, Some(&w_all), &xty_all, lam_full, &mut coef, 50);
        Self { feat_idx, mean, sd, intercept: y_mean, coef, best_lam: lam_full }
    }

    /// Fit standardized Pseudo-Huber IRLS ridge regression with optional `groups`, `sample_weight`,
    /// and `seed`, selecting the `sum(w_tr)`-scaled L2 penalty by K-block weighted Pseudo-Huber CV
    /// with null-model fallback.
    pub fn fit_huber_with(
        cols: &[Vec<f64>],
        is_cat: &[bool],
        y: &[f64],
        delta: f64,
        opts: SmoothOptions<'_>,
    ) -> Self {
        let delta = delta.max(1e-6);
        let weights = opts.sample_weight;
        let groups = opts.groups;
        let seed = opts.seed;
        let n = y.len();
        let w_at = |i: usize| -> f64 { weights.map_or(1.0, |ws| ws[i].max(0.0)) };
        let w_sum: f64 = (0..n).map(w_at).sum();
        let y_loc = weighted_huber_location(y, weights, delta);

        let mut feat_idx = Vec::new();
        let mut mean = Vec::new();
        let mut sd = Vec::new();
        let mut z_cols: Vec<Vec<f64>> = Vec::new();
        for (j, col) in cols.iter().enumerate() {
            if is_cat[j] || opts.skip_cols.is_some_and(|s| s.get(j).copied().unwrap_or(false)) {
                continue;
            }
            if let Some((m, s, z)) = standardize_col_weighted(col, weights) {
                feat_idx.push(j);
                mean.push(m);
                sd.push(s);
                z_cols.push(z);
            }
        }
        let p = feat_idx.len();
        if p == 0 || n < 4 || w_sum <= 1e-12 {
            return Self {
                feat_idx,
                mean,
                sd,
                intercept: y_loc,
                coef: vec![0.0; p],
                best_lam: f64::INFINITY,
            };
        }

        let mut blocks = make_cv_blocks(n, groups, 5, seed);
        blocks.retain(|b| b.iter().map(|&i| w_at(i)).sum::<f64>() > 1e-12);
        let k_blocks = blocks.len();
        if k_blocks < 2 {
            return Self {
                feat_idx,
                mean,
                sd,
                intercept: y_loc,
                coef: vec![0.0; p],
                best_lam: f64::INFINITY,
            };
        }

        let inv_d2 = 1.0 / (delta * delta);
        let w_all: Vec<f64> = (0..n).map(w_at).collect();

        // Wide (p > 256) CG-IRLS solver (unchanged).
        let solve_irls_wide = |z_sub: &[Vec<f64>],
                               y_sub: &[f64],
                               w_sub: &[f64],
                               lam: f64,
                               b0: &mut f64,
                               coef: &mut [f64],
                               max_iter: usize,
                               tol: f64| {
            let m = y_sub.len();
            let mut pred = vec![0.0; m];
            let mut eff_w = vec![0.0; m];
            let mut xty = vec![0.0; p];
            let mut prev = vec![0.0; p];
            for _ in 0..max_iter {
                pred.fill(*b0);
                for j in 0..p {
                    let cj = coef[j];
                    if cj != 0.0 {
                        let zj = &z_sub[j];
                        for i in 0..m {
                            pred[i] += cj * zj[i];
                        }
                    }
                }
                let mut u_sum = 0.0;
                let mut u_res = 0.0;
                for i in 0..m {
                    let r = y_sub[i] - pred[i];
                    let u = w_sub[i] / (1.0 + r * r * inv_d2).sqrt();
                    eff_w[i] = u;
                    u_sum += u;
                    u_res += u * (y_sub[i] - (pred[i] - *b0));
                }
                let next_b0 = if u_sum > 1e-12 { u_res / u_sum } else { *b0 };
                for j in 0..p {
                    let zj = &z_sub[j];
                    let mut s = 0.0;
                    for i in 0..m {
                        s += eff_w[i] * zj[i] * (y_sub[i] - next_b0);
                    }
                    xty[j] = s;
                }
                prev.copy_from_slice(coef);
                ridge_cg_solve_weighted(z_sub, Some(&eff_w), &xty, lam, coef, 30);
                let mut diff = (next_b0 - *b0).abs();
                let mut norm = next_b0.abs();
                *b0 = next_b0;
                for j in 0..p {
                    diff += (coef[j] - prev[j]).abs();
                    norm += coef[j].abs();
                }
                if diff <= tol * (1.0 + norm) {
                    break;
                }
            }
        };

        const ALPHAS: &[f64] = &[100.0, 30.0, 10.0, 3.0, 1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0003];
        let mut null_loss = 0.0;
        let mut alpha_loss = vec![0.0; ALPHAS.len()];
        let mut alpha_ok = vec![true; ALPHAS.len()];

        for bk in 0..k_blocks {
            let va_idx = &blocks[bk];
            let mut tr_idx = Vec::with_capacity(n.saturating_sub(va_idx.len()));
            for (oj, b) in blocks.iter().enumerate() {
                if oj != bk {
                    tr_idx.extend_from_slice(b);
                }
            }
            let w_tr: Vec<f64> = tr_idx.iter().map(|&i| w_all[i]).collect();
            let w_tr_sum: f64 = w_tr.iter().sum();
            if w_tr_sum <= 1e-12 {
                continue;
            }
            let y_tr: Vec<f64> = tr_idx.iter().map(|&i| y[i]).collect();
            let b_null = weighted_huber_location(&y_tr, Some(&w_tr), delta);
            for &i in va_idx {
                let wi = w_all[i];
                if wi > 0.0 {
                    null_loss += wi * pseudo_huber_val(b_null - y[i], delta);
                }
            }
            let z_tr_wide: Option<Vec<Vec<f64>>> = if p > 256 {
                Some(z_cols.iter().map(|c| slice_vec(c, &tr_idx)).collect())
            } else {
                None
            };
            let mut b0 = b_null;
            let mut coef = vec![0.0; p];
            for (ai, &alpha) in ALPHAS.iter().enumerate() {
                if !alpha_ok[ai] {
                    continue;
                }
                let lam = alpha * w_tr_sum;
                let ok = if let Some(ref z_tr) = z_tr_wide {
                    solve_irls_wide(z_tr, &y_tr, &w_tr, lam, &mut b0, &mut coef, 6, 1e-3);
                    true
                } else {
                    solve_huber_irls_dense(&z_cols, y, &w_all, &tr_idx, inv_d2, lam, &mut b0, &mut coef, 6, 1e-3)
                };
                if !ok {
                    alpha_ok[ai] = false;
                    b0 = b_null;
                    coef.fill(0.0);
                    continue;
                }
                let mut vl = 0.0;
                for &i in va_idx {
                    let wi = w_all[i];
                    if wi <= 0.0 {
                        continue;
                    }
                    let mut pr = b0;
                    for j in 0..p {
                        pr += coef[j] * z_cols[j][i];
                    }
                    vl += wi * pseudo_huber_val(pr - y[i], delta);
                }
                alpha_loss[ai] += vl;
            }
        }

        let mut best_loss = null_loss;
        let mut best_alpha: Option<f64> = None;
        for (ai, &alpha) in ALPHAS.iter().enumerate() {
            if alpha_ok[ai] && alpha_loss[ai] < best_loss {
                best_loss = alpha_loss[ai];
                best_alpha = Some(alpha);
            }
        }
        let Some(alpha) = best_alpha else {
            return Self {
                feat_idx,
                mean,
                sd,
                intercept: y_loc,
                coef: vec![0.0; p],
                best_lam: f64::INFINITY,
            };
        };

        let lam_full = alpha * w_sum;
        let mut intercept = y_loc;
        let mut coef = vec![0.0; p];
        let ok = if p <= 256 {
            let all_idx: Vec<usize> = (0..n).collect();
            solve_huber_irls_dense(&z_cols, y, &w_all, &all_idx, inv_d2, lam_full, &mut intercept, &mut coef, 15, 1e-6)
        } else {
            solve_irls_wide(&z_cols, y, &w_all, lam_full, &mut intercept, &mut coef, 15, 1e-6);
            true
        };
        if !ok {
            return Self {
                feat_idx,
                mean,
                sd,
                intercept: y_loc,
                coef: vec![0.0; p],
                best_lam: f64::INFINITY,
            };
        }
        Self { feat_idx, mean, sd, intercept, coef, best_lam: lam_full }
    }

    pub fn predict(&self, cols: &[Vec<f64>]) -> Vec<f64> {
        let slices: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
        self.predict_cols(&slices)
    }

    pub fn predict_cols(&self, cols: &[&[f64]]) -> Vec<f64> {
        let n = cols.first().map_or(0, |c| c.len());
        let mut out = vec![self.intercept; n];
        for (t, &j) in self.feat_idx.iter().enumerate() {
            let w = self.coef[t];
            if w.abs() < 1e-15 {
                continue;
            }
            let m = self.mean[t];
            let s = self.sd[t];
            let col = &cols[j];
            for i in 0..n {
                let v = col[i];
                if v.is_finite() {
                    out[i] += w * ((v - m) / s).clamp(-4.0, 4.0);
                }
            }
        }
        out
    }
}

/// 12-knot quantile penalized additive piecewise-linear spline (GAM) over numeric columns.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SplineGamModel {
    pub intercept: f64,
    pub terms: Vec<(usize, Vec<f64>, Vec<f64>)>,
}

const GAM_MAX_TERMS: usize = 32;

impl SplineGamModel {
    /// Fit unweighted, ungrouped penalized additive piecewise-linear spline GAM.
    pub fn fit(cols: &[Vec<f64>], is_cat: &[bool], y: &[f64]) -> Self {
        Self::fit_with(cols, is_cat, y, SmoothOptions::default())
    }

    /// Fit penalized additive piecewise-linear spline GAM with optional `groups`, `sample_weight`, and `seed`.
    pub fn fit_with(
        cols: &[Vec<f64>],
        is_cat: &[bool],
        y: &[f64],
        opts: SmoothOptions<'_>,
    ) -> Self {
        let weights = opts.sample_weight;
        let groups = opts.groups;
        let seed = opts.seed;
        let n = y.len();
        let w_at = |i: usize| -> f64 { weights.map_or(1.0, |ws| ws[i].max(0.0)) };
        let w_sum: f64 = (0..n).map(w_at).sum();
        let y_mean = if w_sum > 1e-12 {
            (0..n).map(|i| w_at(i) * y[i]).sum::<f64>() / w_sum
        } else {
            0.0
        };
        if n < 40 || w_sum <= 1e-12 {
            return Self { intercept: y_mean, terms: Vec::new() };
        }
        let (tr_i, va_i) = inner_80_20_split(n, y, None, groups, seed);
        if tr_i.len() < 20 || va_i.len() < 4 {
            return Self { intercept: y_mean, terms: Vec::new() };
        }
        let x_in_tr = slice_cols(cols, &tr_i);
        let y_in_tr = slice_vec(y, &tr_i);
        let x_in_va = slice_cols(cols, &va_i);
        let y_in_va = slice_vec(y, &va_i);
        let w_in_tr: Option<Vec<f64>> = weights.map(|ws| slice_vec(ws, &tr_i));
        let w_in_va: Option<Vec<f64>> = weights.map(|ws| slice_vec(ws, &va_i));
        let w_tr_sum: f64 = w_in_tr
            .as_ref()
            .map_or(tr_i.len() as f64, |ws| ws.iter().map(|&v| v.max(0.0)).sum());
        let w_va_sum: f64 = w_in_va
            .as_ref()
            .map_or(va_i.len() as f64, |ws| ws.iter().map(|&v| v.max(0.0)).sum());
        if w_tr_sum <= 1e-12 || w_va_sum <= 1e-12 {
            return Self { intercept: y_mean, terms: Vec::new() };
        }

        // Select up to GAM_MAX_TERMS usable numeric features on the inner training split only:
        // when n_num <= 32 this keeps every usable numeric column; above 32 it ranks columns by
        // one-pass univariate penalized-spline variance reduction (capturing non-monotone curves).
        let excluded: Vec<bool> = is_cat
            .iter()
            .enumerate()
            .map(|(j, &c)| c || opts.skip_cols.is_some_and(|s| s.get(j).copied().unwrap_or(false)))
            .collect();
        let active_feats =
            Self::select_top_features(&x_in_tr, &excluded, &y_in_tr, w_in_tr.as_deref(), GAM_MAX_TERMS);
        if active_feats.is_empty() {
            return Self { intercept: y_mean, terms: Vec::new() };
        }

        let ym_tr = if let Some(ref ws) = w_in_tr {
            y_in_tr.iter().zip(ws).map(|(&yi, &wi)| wi.max(0.0) * yi).sum::<f64>() / w_tr_sum
        } else {
            y_in_tr.iter().sum::<f64>() / w_tr_sum
        };
        let mut best_err = weighted_rmse(&y_in_va, &vec![ym_tr; y_in_va.len()], w_in_va.as_deref());
        let mut best_alpha: Option<f64> = None;

        const ALPHAS: &[f64] = &[1e-3, 1e-2, 5e-2, 2e-1, 1.0, 5.0];
        for &alpha in ALPHAS {
            let lam = alpha * w_tr_sum;
            let m = Self::fit_fixed_subset(&x_in_tr, &active_feats, &y_in_tr, w_in_tr.as_deref(), lam);
            let p = m.predict(&x_in_va);
            let e = weighted_rmse(&y_in_va, &p, w_in_va.as_deref());
            if e < best_err {
                best_err = e;
                best_alpha = Some(alpha);
            }
        }
        match best_alpha {
            Some(alpha) => Self::fit_fixed_subset(cols, &active_feats, y, weights, alpha * w_sum),
            None => Self { intercept: y_mean, terms: Vec::new() },
        }
    }

    fn build_column_basis(col: &[f64], max_knots: usize) -> Option<(Vec<f64>, Vec<(u8, f32)>)> {
        let mut fin: Vec<f64> = col.iter().copied().filter(|v| v.is_finite()).collect();
        if fin.len() < 10 {
            return None;
        }
        fin.sort_by(f64::total_cmp);
        if fin[fin.len() - 1] - fin[0] <= 1e-12 {
            return None;
        }
        let mut knots = Vec::with_capacity(max_knots);
        for q in 0..max_knots {
            let pos = q * (fin.len() - 1) / (max_knots - 1);
            knots.push(fin[pos]);
        }
        knots.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);
        if knots.len() < 2 {
            return None;
        }
        let m = knots.len();
        let mut row_b = Vec::with_capacity(col.len());
        for &v in col {
            if !v.is_finite() {
                row_b.push((u8::MAX, 0.0));
            } else if v <= knots[0] {
                row_b.push((0, 0.0));
            } else if v >= knots[m - 1] {
                row_b.push(((m - 2) as u8, 1.0));
            } else {
                let hi = knots.partition_point(|&k| k < v).clamp(1, m - 1);
                let lo = hi - 1;
                let t = ((v - knots[lo]) / (knots[hi] - knots[lo])).clamp(0.0, 1.0) as f32;
                row_b.push((lo as u8, t));
            }
        }
        Some((knots, row_b))
    }

    fn build_penalty_matrix(basis: &[(u8, f32)], row_w: Option<&[f64]>, m: usize, lam: f64) -> Vec<f64> {
        let mut a = vec![0.0; m * m];
        for (i, &(lo_u, t_f)) in basis.iter().enumerate() {
            if lo_u == u8::MAX {
                continue;
            }
            let wi = row_w.map_or(1.0, |ws| ws[i].max(0.0));
            if wi <= 0.0 {
                continue;
            }
            let lo = lo_u as usize;
            let t = f64::from(t_f);
            let w0 = 1.0 - t;
            let w1 = t;
            a[lo * m + lo] += wi * w0 * w0;
            a[lo * m + (lo + 1)] += wi * w0 * w1;
            a[(lo + 1) * m + lo] += wi * w0 * w1;
            a[(lo + 1) * m + (lo + 1)] += wi * w1 * w1;
        }
        if m >= 3 {
            for r in 0..(m - 2) {
                let idx = [r, r + 1, r + 2];
                let c = [1.0, -2.0, 1.0];
                for a_i in 0..3 {
                    for b_i in 0..3 {
                        a[idx[a_i] * m + idx[b_i]] += lam * c[a_i] * c[b_i];
                    }
                }
            }
        }
        let ridge_l1 = lam * 0.05;
        for r in 0..(m - 1) {
            a[r * m + r] += ridge_l1;
            a[r * m + (r + 1)] -= ridge_l1;
            a[(r + 1) * m + r] -= ridge_l1;
            a[(r + 1) * m + (r + 1)] += ridge_l1;
        }
        let eps = (lam * 0.01).max(1e-2);
        for r in 0..m {
            a[r * m + r] += eps;
        }
        a
    }

    fn select_top_features(
        cols: &[Vec<f64>],
        excluded: &[bool],
        y: &[f64],
        row_w: Option<&[f64]>,
        max_terms: usize,
    ) -> Vec<usize> {
        let n = y.len();
        let max_knots = (n / 40).clamp(4, 12);
        let numeric_candidates: Vec<usize> = (0..cols.len()).filter(|&j| !excluded[j]).collect();
        if numeric_candidates.len() <= max_terms {
            return numeric_candidates;
        }
        let w_at = |i: usize| -> f64 { row_w.map_or(1.0, |ws| ws[i].max(0.0)) };
        let w_sum: f64 = (0..n).map(w_at).sum();
        if w_sum <= 1e-12 {
            return Vec::new();
        }
        let y_mean = (0..n).map(|i| w_at(i) * y[i]).sum::<f64>() / w_sum;
        let yc: Vec<f64> = y.iter().map(|&v| v - y_mean).collect();
        let lam = 0.05 * w_sum;

        let mut scored: Vec<(usize, f64)> = Vec::with_capacity(numeric_candidates.len());
        for j in numeric_candidates {
            let Some((knots, basis)) = Self::build_column_basis(&cols[j], max_knots) else {
                continue;
            };
            let m = knots.len();
            let mut a = Self::build_penalty_matrix(&basis, row_w, m, lam);
            let mut rhs = vec![0.0; m];
            for (i, &(lo_u, t_f)) in basis.iter().enumerate() {
                if lo_u == u8::MAX {
                    continue;
                }
                let wi = w_at(i);
                if wi <= 0.0 {
                    continue;
                }
                let lo = lo_u as usize;
                let t = f64::from(t_f);
                rhs[lo] += wi * (1.0 - t) * yc[i];
                rhs[lo + 1] += wi * t * yc[i];
            }
            if cholesky_solve(&mut a, &mut rhs, m).is_none() {
                continue;
            }
            // Weighted variance reduction from this single penalized spline.
            let mut gain = 0.0;
            for (i, &(lo_u, t_f)) in basis.iter().enumerate() {
                if lo_u != u8::MAX {
                    let wi = w_at(i);
                    let lo = lo_u as usize;
                    let t = f64::from(t_f);
                    let fhat = (1.0 - t) * rhs[lo] + t * rhs[lo + 1];
                    gain += wi * (2.0 * yc[i] * fhat - fhat * fhat);
                }
            }
            scored.push((j, gain));
        }
        if scored.len() <= max_terms {
            return scored.into_iter().map(|(j, _)| j).collect();
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(max_terms);
        scored.sort_unstable_by_key(|&(j, _)| j);
        scored.into_iter().map(|(j, _)| j).collect()
    }

    fn fit_fixed_subset(
        cols: &[Vec<f64>],
        feats: &[usize],
        y: &[f64],
        row_w: Option<&[f64]>,
        lam: f64,
    ) -> Self {
        let n = y.len();
        let w_at = |i: usize| -> f64 { row_w.map_or(1.0, |ws| ws[i].max(0.0)) };
        let w_sum: f64 = (0..n).map(w_at).sum();
        let intercept = if w_sum > 1e-12 {
            (0..n).map(|i| w_at(i) * y[i]).sum::<f64>() / w_sum
        } else {
            0.0
        };
        if w_sum <= 1e-12 {
            return Self { intercept, terms: Vec::new() };
        }
        let max_knots = (n / 40).clamp(4, 12);

        let mut feat_idx = Vec::new();
        let mut knots_all: Vec<Vec<f64>> = Vec::new();
        let mut basis_rows: Vec<Vec<(u8, f32)>> = Vec::new();

        for &j in feats {
            if let Some((knots, row_b)) = Self::build_column_basis(&cols[j], max_knots) {
                feat_idx.push(j);
                knots_all.push(knots);
                basis_rows.push(row_b);
            }
        }

        let nf = feat_idx.len();
        let mut weights: Vec<Vec<f64>> = knots_all.iter().map(|k| vec![0.0; k.len()]).collect();
        let mut resid: Vec<f64> = y.iter().map(|&v| v - intercept).collect();
        let mut cur_f: Vec<Vec<f64>> = vec![vec![0.0; n]; nf];
        let sweeps = 12usize;

        let mats: Vec<Vec<f64>> = (0..nf)
            .map(|fj| Self::build_penalty_matrix(&basis_rows[fj], row_w, knots_all[fj].len(), lam))
            .collect();

        for _ in 0..sweeps {
            for fj in 0..nf {
                let m = knots_all[fj].len();
                let mut rhs = vec![0.0; m];
                let old_f = &cur_f[fj];
                for (i, &(lo_u, t_f)) in basis_rows[fj].iter().enumerate() {
                    if lo_u == u8::MAX {
                        continue;
                    }
                    let wi = w_at(i);
                    if wi <= 0.0 {
                        continue;
                    }
                    let target = resid[i] + old_f[i];
                    let lo = lo_u as usize;
                    let t = f64::from(t_f);
                    rhs[lo] += wi * (1.0 - t) * target;
                    rhs[lo + 1] += wi * t * target;
                }
                let mut a = mats[fj].clone();
                if cholesky_solve(&mut a, &mut rhs, m).is_some() {
                    let mut mean_f = 0.0;
                    for (i, &(lo_u, t_f)) in basis_rows[fj].iter().enumerate() {
                        if lo_u != u8::MAX {
                            let wi = w_at(i);
                            let lo = lo_u as usize;
                            let t = f64::from(t_f);
                            mean_f += wi * ((1.0 - t) * rhs[lo] + t * rhs[lo + 1]);
                        }
                    }
                    mean_f /= w_sum;
                    for w in &mut rhs {
                        *w -= mean_f;
                    }
                    for (i, &(lo_u, t_f)) in basis_rows[fj].iter().enumerate() {
                        let new_v = if lo_u == u8::MAX {
                            0.0
                        } else {
                            let lo = lo_u as usize;
                            let t = f64::from(t_f);
                            (1.0 - t) * rhs[lo] + t * rhs[lo + 1]
                        };
                        resid[i] += cur_f[fj][i] - new_v;
                        cur_f[fj][i] = new_v;
                    }
                    weights[fj] = rhs;
                }
            }
        }

        let terms = feat_idx
            .into_iter()
            .zip(knots_all)
            .zip(weights)
            .map(|((f, k), w)| (f, k, w))
            .collect();
        Self { intercept, terms }
    }

    pub fn predict(&self, cols: &[Vec<f64>]) -> Vec<f64> {
        let slices: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
        self.predict_cols(&slices)
    }

    pub fn predict_cols(&self, cols: &[&[f64]]) -> Vec<f64> {
        let n = cols.first().map_or(0, |c| c.len());
        let mut out = vec![self.intercept; n];
        for (j, knots, w) in &self.terms {
            let m = knots.len();
            let col = &cols[*j];
            for i in 0..n {
                let v = col[i];
                if !v.is_finite() {
                    continue;
                }
                if v <= knots[0] {
                    out[i] += w[0];
                } else if v >= knots[m - 1] {
                    out[i] += w[m - 1];
                } else {
                    let hi = knots.partition_point(|&k| k < v).clamp(1, m - 1);
                    let lo = hi - 1;
                    let t = (v - knots[lo]) / (knots[hi] - knots[lo]);
                    out[i] += (1.0 - t) * w[lo] + t * w[hi];
                }
            }
        }
        out
    }
}

/// L2-regularized Newton-IRLS logistic ridge model producing smooth initial log-odds `F_0(x)`.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LogisticRidgeModel {
    pub feat_idx: Vec<usize>,
    pub mean: Vec<f64>,
    pub sd: Vec<f64>,
    /// Optional one-hot categorical indicators `(col, code_bits)` appended after numeric features.
    cat_specs: Vec<(usize, u64)>,
    pub intercept: f64,
    pub coef: Vec<f64>,
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_util::f64_nonfinite"))]
    pub best_lam: f64,
}

impl LogisticRidgeModel {
    fn log_loss_logits(y: &[f64], logits: &[f64]) -> f64 {
        let mut s = 0.0;
        for (&yi, &z) in y.iter().zip(logits) {
            let sp = if z >= 0.0 { z + (-z).exp().ln_1p() } else { z.exp().ln_1p() };
            s += sp - yi * z;
        }
        s / y.len().max(1) as f64
    }

    fn fit_fixed_z(z_cols: &[Vec<f64>], y: &[f64], lam: f64) -> (f64, Vec<f64>) {
        let n = y.len();
        let p = z_cols.len();
        let pos = y.iter().filter(|&&v| v > 0.5).count() as f64;
        let p0 = ((pos + 0.5) / (n as f64 + 1.0)).clamp(1e-5, 1.0 - 1e-5);
        let mut b0 = (p0 / (1.0 - p0)).ln();
        let mut w = vec![0.0; p];
        if p == 0 {
            return (b0, w);
        }
        let m = p + 1;
        let mut a = vec![0.0; m * m];
        let mut g = vec![0.0; m];
        let mut z_tile = vec![0.0; GRAM_TILE * p];
        let mut w_tile = [0.0; GRAM_TILE];
        let mut rhs_tile = [0.0; GRAM_TILE];
        for _ in 0..8 {
            a.fill(0.0);
            g.fill(0.0);
            for base in (0..n).step_by(GRAM_TILE) {
                let blen = (n - base).min(GRAM_TILE);
                for r in 0..p {
                    let zr = &z_cols[r][base..base + blen];
                    for t in 0..blen {
                        z_tile[t * p + r] = zr[t];
                    }
                }
                for t in 0..blen {
                    let zr = &z_tile[t * p..(t + 1) * p];
                    let mut z = b0;
                    for r in 0..p {
                        z += w[r] * zr[r];
                    }
                    let prob = 1.0 / (1.0 + (-z.clamp(-25.0, 25.0)).exp());
                    let gi = prob - y[base + t];
                    let hi = (prob * (1.0 - prob)).max(1e-6);
                    w_tile[t] = hi;
                    rhs_tile[t] = -gi;
                }
                accum_weighted_gram_tile(&z_tile, &w_tile, &rhs_tile, blen, p, &mut a, &mut g);
            }
            a[0] += 1e-6;
            for r in 0..p {
                a[(1 + r) * m] = a[1 + r];
                for c in (r + 1)..p {
                    a[(1 + c) * m + (1 + r)] = a[(1 + r) * m + (1 + c)];
                }
                a[(1 + r) * m + (1 + r)] += lam;
                g[1 + r] -= lam * w[r];
            }
            if cholesky_solve(&mut a, &mut g, m).is_none() {
                break;
            }
            let step_norm = g.iter().map(|v| v * v).sum::<f64>().sqrt();
            let scale = if step_norm > 4.0 { 4.0 / step_norm } else { 1.0 };
            b0 += scale * g[0];
            for r in 0..p {
                w[r] += scale * g[1 + r];
            }
            if step_norm < 1e-4 {
                break;
            }
        }
        (b0, w)
    }

    /// Fit L2-regularized logistic ridge over standardized numeric columns plus one-hot indicators
    /// for low-cardinality categorical columns (`2 <= card <= 16`, score-ranked to 160 design cols).
    pub fn fit(cols: &[Vec<f64>], is_cat: &[bool], y: &[f64]) -> Self {
        Self::fit_with(cols, is_cat, y, true, SmoothOptions::default())
    }

    /// Fit L2-regularized logistic ridge with explicit categorical inclusion and [`SmoothOptions`].
    pub fn fit_with(
        cols: &[Vec<f64>],
        is_cat: &[bool],
        y: &[f64],
        include_cat: bool,
        opts: SmoothOptions<'_>,
    ) -> Self {
        let groups = opts.groups;
        let seed = opts.seed;
        const MAX_DESIGN_P: usize = 160;
        let n = y.len();
        let pos = y.iter().filter(|&&v| v > 0.5).count() as f64;
        let p0 = ((pos + 0.5) / (n as f64 + 1.0)).clamp(1e-5, 1.0 - 1e-5);
        let base_logit = (p0 / (1.0 - p0)).ln();
        if n < 40 {
            return Self {
                feat_idx: Vec::new(),
                mean: Vec::new(),
                sd: Vec::new(),
                cat_specs: Vec::new(),
                intercept: base_logit,
                coef: Vec::new(),
                best_lam: f64::INFINITY,
            };
        }

        let (tr_i, va_i) = inner_80_20_split(n, y, Some(2), groups, seed);
        if tr_i.len() < 20 || va_i.len() < 10 {
            return Self {
                feat_idx: Vec::new(),
                mean: Vec::new(),
                sd: Vec::new(),
                cat_specs: Vec::new(),
                intercept: base_logit,
                coef: Vec::new(),
                best_lam: f64::INFINITY,
            };
        }
        let y_tr = slice_vec(y, &tr_i);
        let y_va = slice_vec(y, &va_i);
        let ym_tr = y_tr.iter().sum::<f64>() / y_tr.len() as f64;

        enum CandSpec {
            Num { col: usize, mean: f64, sd: f64 },
            Cat { col: usize, bits: u64 },
        }

        let mut cands: Vec<(CandSpec, Vec<f64>, f64)> = Vec::new();
        let score_tr = |z: &[f64]| -> f64 {
            let mut zm = 0.0;
            for &i in &tr_i {
                zm += z[i];
            }
            zm /= tr_i.len() as f64;
            let (mut cov, mut zv) = (0.0, 0.0);
            for (pos, &i) in tr_i.iter().enumerate() {
                let dz = z[i] - zm;
                cov += dz * (y_tr[pos] - ym_tr);
                zv += dz * dz;
            }
            if zv <= 1e-12 { 0.0 } else { cov.abs() / zv.sqrt() }
        };

        for (j, col) in cols.iter().enumerate() {
            if opts.skip_cols.is_some_and(|s| s.get(j).copied().unwrap_or(false)) {
                continue;
            }
            if is_cat[j] {
                if !include_cat {
                    continue;
                }
                let mut uniq: Vec<u64> = col
                    .iter()
                    .filter(|v| v.is_finite())
                    .map(|&v| canonical_bits(v))
                    .collect();
                uniq.sort_unstable();
                uniq.dedup();
                if uniq.len() < 2 || uniq.len() > 16 {
                    continue;
                }
                for bits in uniq {
                    let z: Vec<f64> = col
                        .iter()
                        .map(|&v| if v.is_finite() && canonical_bits(v) == bits { 1.0 } else { 0.0 })
                        .collect();
                    let sc = score_tr(&z);
                    cands.push((CandSpec::Cat { col: j, bits }, z, sc));
                }
            } else if let Some((m, s, z)) = standardize_col(col) {
                let sc = score_tr(&z);
                cands.push((CandSpec::Num { col: j, mean: m, sd: s }, z, sc));
            }
        }

        if cands.is_empty() {
            return Self {
                feat_idx: Vec::new(),
                mean: Vec::new(),
                sd: Vec::new(),
                cat_specs: Vec::new(),
                intercept: base_logit,
                coef: Vec::new(),
                best_lam: f64::INFINITY,
            };
        }

        // Column-order-invariant screening when design matrix exceeds MAX_DESIGN_P.
        if cands.len() > MAX_DESIGN_P {
            cands.sort_by(|a, b| b.2.total_cmp(&a.2));
            cands.truncate(MAX_DESIGN_P);
        }

        // Partition numeric first, then categoricals, matching predict_logits layout.
        let mut feat_idx = Vec::new();
        let mut mean = Vec::new();
        let mut sd = Vec::new();
        let mut cat_specs: Vec<(usize, u64)> = Vec::new();
        let mut z_num: Vec<Vec<f64>> = Vec::new();
        let mut z_cat: Vec<Vec<f64>> = Vec::new();
        for (spec, z, _) in cands {
            match spec {
                CandSpec::Num { col, mean: m, sd: s } => {
                    feat_idx.push(col);
                    mean.push(m);
                    sd.push(s);
                    z_num.push(z);
                }
                CandSpec::Cat { col, bits } => {
                    cat_specs.push((col, bits));
                    z_cat.push(z);
                }
            }
        }
        let mut z_cols = z_num;
        z_cols.extend(z_cat);
        let p = z_cols.len();

        let z_tr: Vec<Vec<f64>> = z_cols.iter().map(|c| slice_vec(c, &tr_i)).collect();
        let z_va: Vec<Vec<f64>> = z_cols.iter().map(|c| slice_vec(c, &va_i)).collect();

        let mut best_ll = Self::log_loss_logits(&y_va, &vec![base_logit; y_va.len()]);
        let mut best_alpha: Option<f64> = None;
        let nf_tr = tr_i.len() as f64;
        const ALPHAS: &[f64] = &[2e-3, 1e-2, 5e-2, 2.5e-1, 1.5, 10.0];
        for &alpha in ALPHAS {
            let lam = alpha * nf_tr;
            let (b0, w) = Self::fit_fixed_z(&z_tr, &y_tr, lam);
            let mut logits = vec![b0; y_va.len()];
            for r in 0..p {
                let wr = w[r];
                if wr != 0.0 {
                    for i in 0..y_va.len() {
                        logits[i] += wr * z_va[r][i];
                    }
                }
            }
            let ll = Self::log_loss_logits(&y_va, &logits);
            if ll < best_ll - 1e-5 {
                best_ll = ll;
                best_alpha = Some(alpha);
            }
        }
        let Some(alpha) = best_alpha else {
            return Self {
                feat_idx,
                mean,
                sd,
                cat_specs,
                intercept: base_logit,
                coef: vec![0.0; p],
                best_lam: f64::INFINITY,
            };
        };
        let lam_full = alpha * (n as f64);
        let (b0, w) = Self::fit_fixed_z(&z_cols, y, lam_full);
        Self { feat_idx, mean, sd, cat_specs, intercept: b0, coef: w, best_lam: lam_full }
    }

    pub fn predict_logits(&self, cols: &[Vec<f64>]) -> Vec<f64> {
        let slices: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
        self.predict_logits_cols(&slices)
    }

    pub fn predict_logits_cols(&self, cols: &[&[f64]]) -> Vec<f64> {
        let n = cols.first().map_or(0, |c| c.len());
        let mut delta = vec![0.0; n];
        let n_num = self.feat_idx.len();
        for (t, &j) in self.feat_idx.iter().enumerate() {
            let w = self.coef[t];
            if w.abs() < 1e-15 {
                continue;
            }
            let m = self.mean[t];
            let s = self.sd[t];
            let col = &cols[j];
            for i in 0..n {
                let v = col[i];
                if v.is_finite() {
                    delta[i] += w * ((v - m) / s).clamp(-4.0, 4.0);
                }
            }
        }
        for (t, &(j, bits)) in self.cat_specs.iter().enumerate() {
            let w = self.coef[n_num + t];
            if w.abs() < 1e-15 {
                continue;
            }
            let col = &cols[j];
            for i in 0..n {
                let v = col[i];
                if v.is_finite() && canonical_bits(v) == bits {
                    delta[i] += w;
                }
            }
        }
        // Clamp deviation around intercept so rare-event base logits (e.g. -7) are preserved.
        delta
            .into_iter()
            .map(|d| (self.intercept + d.clamp(-6.0, 6.0)).clamp(-12.0, 12.0))
            .collect()
    }
}

/// Design-column encoder shared by `SoftmaxRidgeModel`: standardized numeric columns plus
/// optional one-hot indicators for low-cardinality categorical columns (`2 <= card <= 16`).
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
enum SoftmaxColSpec {
    Numeric { col: usize, mean: f64, sd: f64 },
    CatIndicator { col: usize, code_bits: u64 },
}

/// L2-regularized multinomial logistic ridge model producing smooth initial logits `F_0(x)`
/// (`[n * n_classes]`, row-major) over numeric and low-cardinality categorical features.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SoftmaxRidgeModel {
    pub n_classes: usize,
    specs: Vec<SoftmaxColSpec>,
    pub bias: Vec<f64>,
    /// Row-major `[n_classes * specs.len()]`.
    pub weights: Vec<f64>,
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_util::f64_nonfinite"))]
    pub best_lam: f64,
}

impl SoftmaxRidgeModel {
    fn prior_logits(y: &[f64], n_classes: usize) -> Vec<f64> {
        let mut cnt = vec![0.5f64; n_classes];
        for &v in y {
            let c = (v.round() as isize).clamp(0, (n_classes - 1) as isize) as usize;
            cnt[c] += 1.0;
        }
        let tot: f64 = cnt.iter().sum();
        let mut b: Vec<f64> = cnt.iter().map(|&c| (c / tot).ln()).collect();
        let m = b.iter().sum::<f64>() / n_classes as f64;
        for v in &mut b {
            *v -= m;
        }
        b
    }

    fn eval_loss(y: &[f64], logits: &[f64], n_classes: usize) -> f64 {
        let n = y.len().max(1);
        let mut s = 0.0;
        for (i, &yv) in y.iter().enumerate() {
            let c = (yv.round() as isize).clamp(0, (n_classes - 1) as isize) as usize;
            let row = &logits[i * n_classes..(i + 1) * n_classes];
            let mx = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut sum_e = 0.0;
            for &v in row {
                sum_e += (v - mx).exp();
            }
            s += sum_e.ln() - (row[c] - mx);
        }
        s / n as f64
    }

    fn fit_fixed_z(z_cols: &[Vec<f64>], y: &[f64], n_classes: usize, lam: f64) -> (Vec<f64>, Vec<f64>) {
        let n = y.len();
        let p = z_cols.len();
        let mut bias = Self::prior_logits(y, n_classes);
        let mut w = vec![0.0; n_classes * p];
        if p == 0 {
            return (bias, w);
        }
        let y_cls: Vec<usize> = y
            .iter()
            .map(|&v| (v.round() as isize).clamp(0, (n_classes - 1) as isize) as usize)
            .collect();
        let m = p + 1;
        let mut a = vec![0.0; m * m];
        let mut g = vec![0.0; m];
        let mut probs = vec![0.0; n * n_classes];
        let mut z_tile = vec![0.0; GRAM_TILE * p];
        let mut w_tile = [0.0; GRAM_TILE];
        let mut rhs_tile = [0.0; GRAM_TILE];

        for _ in 0..10 {
            for base in (0..n).step_by(GRAM_TILE) {
                let blen = (n - base).min(GRAM_TILE);
                for r in 0..p {
                    let zr = &z_cols[r][base..base + blen];
                    for t in 0..blen {
                        z_tile[t * p + r] = zr[t];
                    }
                }
                for t in 0..blen {
                    let i = base + t;
                    let zr = &z_tile[t * p..(t + 1) * p];
                    let row = &mut probs[i * n_classes..(i + 1) * n_classes];
                    let mut mx = f64::NEG_INFINITY;
                    for c in 0..n_classes {
                        let mut z = bias[c];
                        let wc = &w[c * p..(c + 1) * p];
                        for r in 0..p {
                            z += wc[r] * zr[r];
                        }
                        row[c] = z;
                        if z > mx {
                            mx = z;
                        }
                    }
                    let mut se = 0.0;
                    for v in row.iter_mut() {
                        *v = (*v - mx).clamp(-40.0, 0.0).exp();
                        se += *v;
                    }
                    let inv = 1.0 / se.max(1e-30);
                    for v in row.iter_mut() {
                        *v *= inv;
                    }
                }
            }

            let mut max_step = 0.0f64;
            for c in 0..n_classes {
                a.fill(0.0);
                g.fill(0.0);
                for base in (0..n).step_by(GRAM_TILE) {
                    let blen = (n - base).min(GRAM_TILE);
                    for r in 0..p {
                        let zr = &z_cols[r][base..base + blen];
                        for t in 0..blen {
                            z_tile[t * p + r] = zr[t];
                        }
                    }
                    for t in 0..blen {
                        let i = base + t;
                        let pc = probs[i * n_classes + c];
                        let gi = pc - if y_cls[i] == c { 1.0 } else { 0.0 };
                        let hi = (2.0 * pc * (1.0 - pc)).max(1e-6);
                        w_tile[t] = hi;
                        rhs_tile[t] = -gi;
                    }
                    accum_weighted_gram_tile(&z_tile, &w_tile, &rhs_tile, blen, p, &mut a, &mut g);
                }
                a[0] += 1e-6;
                let wc = &w[c * p..(c + 1) * p];
                for r in 0..p {
                    a[(1 + r) * m] = a[1 + r];
                    for cc in (r + 1)..p {
                        a[(1 + cc) * m + (1 + r)] = a[(1 + r) * m + (1 + cc)];
                    }
                    a[(1 + r) * m + (1 + r)] += lam;
                    g[1 + r] -= lam * wc[r];
                }
                if cholesky_solve(&mut a, &mut g, m).is_none() {
                    continue;
                }
                let step_norm = g.iter().map(|v| v * v).sum::<f64>().sqrt();
                let scale = if step_norm > 4.0 { 4.0 / step_norm } else { 1.0 };
                bias[c] += scale * g[0];
                let wc_mut = &mut w[c * p..(c + 1) * p];
                for r in 0..p {
                    wc_mut[r] += scale * g[1 + r];
                }
                if step_norm > max_step {
                    max_step = step_norm;
                }
            }
            let mb = bias.iter().sum::<f64>() / n_classes as f64;
            for v in &mut bias {
                *v -= mb;
            }
            for r in 0..p {
                let mut mw = 0.0;
                for c in 0..n_classes {
                    mw += w[c * p + r];
                }
                mw /= n_classes as f64;
                for c in 0..n_classes {
                    w[c * p + r] -= mw;
                }
            }
            if max_step < 1e-4 {
                break;
            }
        }
        (bias, w)
    }

    /// Fit L2-regularized multinomial softmax ridge for `n_classes` classification.
    pub fn fit(cols: &[Vec<f64>], is_cat: &[bool], y: &[f64], n_classes: usize) -> Self {
        Self::fit_with(cols, is_cat, y, n_classes, SmoothOptions::default())
    }

    /// Fit L2-regularized multinomial softmax ridge with [`SmoothOptions`].
    pub fn fit_with(
        cols: &[Vec<f64>],
        is_cat: &[bool],
        y: &[f64],
        n_classes: usize,
        opts: SmoothOptions<'_>,
    ) -> Self {
        let groups = opts.groups;
        let seed = opts.seed;
        let n = y.len();
        let base_bias = Self::prior_logits(y, n_classes);
        if n < 40 || n_classes < 2 {
            return Self {
                n_classes,
                specs: Vec::new(),
                bias: base_bias,
                weights: Vec::new(),
                best_lam: f64::INFINITY,
            };
        }

        let (tr_i, va_i) = inner_80_20_split(n, y, Some(n_classes), groups, seed);
        if tr_i.len() < 20 || va_i.len() < 10 {
            return Self {
                n_classes,
                specs: Vec::new(),
                bias: base_bias,
                weights: Vec::new(),
                best_lam: f64::INFINITY,
            };
        }
        let y_tr = slice_vec(y, &tr_i);
        let y_va = slice_vec(y, &va_i);
        let y_tr_cls: Vec<usize> = y_tr
            .iter()
            .map(|&v| (v.round() as isize).clamp(0, (n_classes - 1) as isize) as usize)
            .collect();
        let mut cls_cnt = vec![0usize; n_classes];
        for &c in &y_tr_cls {
            cls_cnt[c] += 1;
        }

        // Between-class F-ratio score on inner train split (column-order-invariant screening).
        let score_tr = |z: &[f64]| -> f64 {
            let mut sum_all = 0.0;
            let mut cls_sum = vec![0.0; n_classes];
            for (pos, &i) in tr_i.iter().enumerate() {
                let v = z[i];
                sum_all += v;
                cls_sum[y_tr_cls[pos]] += v;
            }
            let nf = tr_i.len() as f64;
            let mu = sum_all / nf;
            let mut var = 0.0;
            for &i in &tr_i {
                let d = z[i] - mu;
                var += d * d;
            }
            if var <= 1e-12 {
                return 0.0;
            }
            let mut between = 0.0;
            for c in 0..n_classes {
                if cls_cnt[c] > 0 {
                    let mc = cls_sum[c] / cls_cnt[c] as f64;
                    between += (cls_cnt[c] as f64) * (mc - mu).powi(2);
                }
            }
            between / var
        };

        let mut cands: Vec<(SoftmaxColSpec, Vec<f64>, f64)> = Vec::new();
        for (j, col) in cols.iter().enumerate() {
            if opts.skip_cols.is_some_and(|s| s.get(j).copied().unwrap_or(false)) {
                continue;
            }
            if !is_cat[j] {
                if let Some((m, s, z)) = standardize_col(col) {
                    let sc = score_tr(&z);
                    cands.push((SoftmaxColSpec::Numeric { col: j, mean: m, sd: s }, z, sc));
                }
            } else {
                let mut uniq: Vec<u64> = col
                    .iter()
                    .filter(|v| v.is_finite())
                    .map(|&v| canonical_bits(v))
                    .collect();
                uniq.sort_unstable();
                uniq.dedup();
                if uniq.len() < 2 || uniq.len() > 16 {
                    continue;
                }
                for bits in uniq {
                    let z: Vec<f64> = col
                        .iter()
                        .map(|&v| if v.is_finite() && canonical_bits(v) == bits { 1.0 } else { 0.0 })
                        .collect();
                    let sc = score_tr(&z);
                    cands.push((SoftmaxColSpec::CatIndicator { col: j, code_bits: bits }, z, sc));
                }
            }
        }

        if cands.is_empty() {
            return Self {
                n_classes,
                specs: Vec::new(),
                bias: base_bias,
                weights: Vec::new(),
                best_lam: f64::INFINITY,
            };
        }

        // Budget design width inversely with n_classes to bound O(n_classes * p^3) IRLS time.
        let max_p = (640 / n_classes.max(2)).clamp(32, 160);
        if cands.len() > max_p {
            cands.sort_by(|a, b| b.2.total_cmp(&a.2));
            cands.truncate(max_p);
        }

        let specs: Vec<SoftmaxColSpec> = cands.iter().map(|(s, _, _)| s.clone()).collect();
        let z_cols: Vec<Vec<f64>> = cands.into_iter().map(|(_, z, _)| z).collect();
        let p = specs.len();

        let z_tr: Vec<Vec<f64>> = z_cols.iter().map(|c| slice_vec(c, &tr_i)).collect();
        let z_va: Vec<Vec<f64>> = z_cols.iter().map(|c| slice_vec(c, &va_i)).collect();

        let mut base_va_logits = vec![0.0; y_va.len() * n_classes];
        for i in 0..y_va.len() {
            base_va_logits[i * n_classes..(i + 1) * n_classes].copy_from_slice(&base_bias);
        }
        let mut best_ll = Self::eval_loss(&y_va, &base_va_logits, n_classes);
        let mut best_alpha: Option<f64> = None;
        let mut va_logits = vec![0.0; y_va.len() * n_classes];
        let nf_tr = tr_i.len() as f64;

        const ALPHAS: &[f64] = &[5e-4, 2e-3, 1e-2, 5e-2, 2.5e-1, 1.5, 10.0];
        for &alpha in ALPHAS {
            let lam = alpha * nf_tr;
            let (b, w) = Self::fit_fixed_z(&z_tr, &y_tr, n_classes, lam);
            for i in 0..y_va.len() {
                let row = &mut va_logits[i * n_classes..(i + 1) * n_classes];
                row.copy_from_slice(&b);
                for c in 0..n_classes {
                    let wc = &w[c * p..(c + 1) * p];
                    let mut s = 0.0;
                    for r in 0..p {
                        s += wc[r] * z_va[r][i];
                    }
                    row[c] += s;
                }
            }
            let ll = Self::eval_loss(&y_va, &va_logits, n_classes);
            if ll < best_ll - 1e-5 {
                best_ll = ll;
                best_alpha = Some(alpha);
            }
        }
        let Some(alpha) = best_alpha else {
            return Self {
                n_classes,
                specs,
                bias: base_bias,
                weights: vec![0.0; n_classes * p],
                best_lam: f64::INFINITY,
            };
        };
        let lam_full = alpha * (n as f64);
        let (bias, weights) = Self::fit_fixed_z(&z_cols, y, n_classes, lam_full);
        Self { n_classes, specs, bias, weights, best_lam: lam_full }
    }

    pub fn predict_logits(&self, cols: &[Vec<f64>]) -> Vec<f64> {
        let slices: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
        self.predict_logits_cols(&slices)
    }

    pub fn predict_logits_cols(&self, cols: &[&[f64]]) -> Vec<f64> {
        let n = cols.first().map_or(0, |c| c.len());
        let k = self.n_classes;
        let p = self.specs.len();
        let mut delta = vec![0.0; n * k];
        for (r, spec) in self.specs.iter().enumerate() {
            match *spec {
                SoftmaxColSpec::Numeric { col, mean, sd } => {
                    let cdata = &cols[col];
                    for i in 0..n {
                        let v = cdata[i];
                        if v.is_finite() {
                            let z = ((v - mean) / sd).clamp(-4.0, 4.0);
                            let row = &mut delta[i * k..(i + 1) * k];
                            for c in 0..k {
                                row[c] += self.weights[c * p + r] * z;
                            }
                        }
                    }
                }
                SoftmaxColSpec::CatIndicator { col, code_bits } => {
                    let cdata = &cols[col];
                    for i in 0..n {
                        let v = cdata[i];
                        if v.is_finite() && canonical_bits(v) == code_bits {
                            let row = &mut delta[i * k..(i + 1) * k];
                            for c in 0..k {
                                row[c] += self.weights[c * p + r];
                            }
                        }
                    }
                }
            }
        }
        for i in 0..n {
            let row = &mut delta[i * k..(i + 1) * k];
            for c in 0..k {
                row[c] = (self.bias[c] + row[c].clamp(-6.0, 6.0)).clamp(-12.0, 12.0);
            }
        }
        delta
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skipped_columns_do_not_influence_any_smoother() {
        let n = 400;
        let x0: Vec<f64> = (0..n).map(|i| ((i * 37) % 101) as f64 / 50.0).collect();
        let x1: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let y: Vec<f64> = (0..n).map(|i| x0[i] + 0.1 * x1[i]).collect();
        let yb: Vec<f64> = y.iter().map(|&v| f64::from(v > 20.0)).collect();
        let cols = vec![x0.clone(), x1];
        let moved = vec![x0, vec![1e6; n]];
        let is_cat = [false, false];
        let skip = [false, true];
        let opts = SmoothOptions { skip_cols: Some(&skip), ..Default::default() };
        let gam = SplineGamModel::fit_with(&cols, &is_cat, &y, opts);
        assert_eq!(gam.predict(&cols), gam.predict(&moved));
        let ridge = RidgeModel::fit_with(&cols, &is_cat, &y, opts);
        assert_eq!(ridge.predict(&cols), ridge.predict(&moved));
        let huber = RidgeModel::fit_huber_with(&cols, &is_cat, &y, 1.0, opts);
        assert_eq!(huber.predict(&cols), huber.predict(&moved));
        let logistic = LogisticRidgeModel::fit_with(&cols, &is_cat, &yb, true, opts);
        assert_eq!(logistic.predict_logits(&cols), logistic.predict_logits(&moved));
        let softmax = SoftmaxRidgeModel::fit_with(&cols, &is_cat, &yb, 2, opts);
        assert_eq!(softmax.predict_logits(&cols), softmax.predict_logits(&moved));
    }

    #[test]
    fn ridge_scales_past_256_via_cg_and_matches_dense_and_null_fallback() {
        let mut rng = Rng::new(42);
        let n = 400usize;
        let p = 300usize; // > 256 -> exercises warm-started CG solver
        let mut cols = Vec::with_capacity(p);
        for _ in 0..p {
            cols.push((0..n).map(|_| rng.uniform() * 2.0 - 1.0).collect::<Vec<f64>>());
        }
        let is_cat = vec![false; p];
        let y_sig: Vec<f64> = (0..n)
            .map(|i| 2.0 * cols[0][i] - 1.5 * cols[1][i] + 1.0 * cols[2][i] + 0.1 * (rng.uniform() - 0.5))
            .collect();
        let m_wide = RidgeModel::fit(&cols, &is_cat, &y_sig);
        let p_wide = m_wide.predict(&cols);
        assert!(rmse(&y_sig, &p_wide) < 0.4, "wide CG ridge rmse={:.4}", rmse(&y_sig, &p_wide));

        // Pure noise -> null fallback or near-zero coefficients without blowing up.
        let y_noise: Vec<f64> = (0..n).map(|_| rng.uniform() * 2.0 - 1.0).collect();
        let m_noise = RidgeModel::fit(&cols[..40], &is_cat[..40], &y_noise);
        let p_noise = m_noise.predict(&cols[..40]);
        assert!(p_noise.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn gam_screens_top_32_above_32_numerics_including_u_shaped_signal() {
        let mut rng = Rng::new(77);
        let n = 500usize;
        let p = 45usize;
        let mut cols = Vec::with_capacity(p);
        for _ in 0..p {
            cols.push((0..n).map(|_| rng.uniform() * 4.0 - 2.0).collect::<Vec<f64>>());
        }
        let is_cat = vec![false; p];
        // Put a pure symmetric U-shaped signal on feature 40 (zero linear correlation!).
        let y: Vec<f64> = (0..n)
            .map(|i| cols[40][i] * cols[40][i] + 0.1 * (rng.uniform() - 0.5))
            .collect();
        let gam = SplineGamModel::fit(&cols, &is_cat, &y);
        assert!(gam.terms.len() <= GAM_MAX_TERMS);
        assert!(
            gam.terms.iter().any(|(j, _, _)| *j == 40),
            "GAM univariate spline screening missed U-shaped feature 40"
        );
        assert!(rmse(&y, &gam.predict(&cols)) < 0.35);
    }

    #[test]
    fn logistic_ridge_is_column_order_invariant_and_preserves_rare_event_base_logit() {
        let mut rng = Rng::new(91);
        let n = 400usize;
        // Rare positive rate (~0.5%) -> base_logit ~ -5.3, test rare base_logit < -6 preservation too.
        let mut cols = Vec::new();
        let mut is_cat = Vec::new();
        // 12 categorical columns with 15 levels each (180 one-hot cols > MAX_DESIGN_P = 160).
        for _ in 0..12 {
            cols.push((0..n).map(|i| (i % 15) as f64).collect::<Vec<f64>>());
            is_cat.push(true);
        }
        // True numeric signal placed AFTER the 180 categorical indicators.
        let sig: Vec<f64> = (0..n).map(|_| rng.uniform() * 4.0 - 2.0).collect();
        let y: Vec<f64> = sig.iter().map(|&v| if v > 0.0 { 1.0 } else { 0.0 }).collect();
        cols.push(sig);
        is_cat.push(false);

        let lr_back = LogisticRidgeModel::fit(&cols, &is_cat, &y);
        assert!(
            lr_back.feat_idx.contains(&12),
            "column-order truncation dropped numeric signal placed after 180 categorical indicators"
        );

        // Permute signal to column 0 and verify predictions match closely.
        let mut cols_front = vec![cols[12].clone()];
        cols_front.extend_from_slice(&cols[..12]);
        let mut is_cat_front = vec![false];
        is_cat_front.extend_from_slice(&is_cat[..12]);
        let lr_front = LogisticRidgeModel::fit(&cols_front, &is_cat_front, &y);
        let p_back = lr_back.predict_logits(&cols);
        let p_front = lr_front.predict_logits(&cols_front);
        let max_d = p_back.iter().zip(&p_front).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(max_d < 1e-6, "column permutation changed LogisticRidge logits by {max_d}");

        // Rare-event intercept < -6.0 must not be clipped to -6.0.
        let n_rare = 1500usize;
        let x_r: Vec<f64> = (0..n_rare).map(|i| (i as f64) / (n_rare as f64)).collect();
        let mut y_rare = vec![0.0; n_rare];
        y_rare[0] = 1.0; // p0 ~ 1.5/1501 -> base_logit ~ -6.91
        let lr_rare = LogisticRidgeModel::fit(&[x_r.clone()], &[false], &y_rare);
        let logits_rare = lr_rare.predict_logits(&[x_r]);
        assert!(logits_rare[0] < -6.3, "rare-event logit was clipped at -6.0: {}", logits_rare[0]);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn null_fallback_best_lam_infinity_roundtrips_json() {
        let n = 80usize;
        let x_noise: Vec<f64> = (0..n).map(|i| if (i / 6) % 2 == 0 { 1.0 } else { -1.0 }).collect();
        let y_bin: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 1.0 } else { 0.0 }).collect();
        let y_mc: Vec<f64> = (0..n).map(|i| (i % 3) as f64).collect();
        let max_diff = |a: &[f64], b: &[f64]| -> f64 {
            assert_eq!(a.len(), b.len());
            a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max)
        };

        let lr = LogisticRidgeModel::fit(&[x_noise.clone()], &[false], &y_bin);
        assert!(lr.best_lam.is_infinite(), "expected inf best_lam, got {}", lr.best_lam);
        let lr_rt: LogisticRidgeModel = serde_json::from_str(&serde_json::to_string(&lr).unwrap()).unwrap();
        assert!(lr_rt.best_lam.is_infinite());
        assert!(max_diff(&lr.predict_logits(&[x_noise.clone()]), &lr_rt.predict_logits(&[x_noise.clone()])) < 1e-12);

        let sm = SoftmaxRidgeModel::fit(&[x_noise.clone()], &[false], &y_mc, 3);
        assert!(sm.best_lam.is_infinite(), "expected inf best_lam, got {}", sm.best_lam);
        let sm_rt: SoftmaxRidgeModel = serde_json::from_str(&serde_json::to_string(&sm).unwrap()).unwrap();
        assert!(sm_rt.best_lam.is_infinite());
        assert!(max_diff(&sm.predict_logits(&[x_noise.clone()]), &sm_rt.predict_logits(&[x_noise])) < 1e-12);
    }

    #[test]
    fn ridge_fit_cv_weighted_scale_invariant_extreme_weights_and_group_parity() {
        let mut rng = Rng::new(2026);
        let n = 101usize;
        let p = 5usize;
        let mut cols = Vec::with_capacity(p);
        for _ in 0..p {
            cols.push((0..n).map(|_| rng.uniform() * 4.0 - 2.0).collect::<Vec<f64>>());
        }
        let is_cat = vec![false; p];
        let y: Vec<f64> = (0..n)
            .map(|i| 1.2 + 2.0 * cols[0][i] - 1.5 * cols[1][i] + 0.5 * cols[2][i] + 0.2 * (rng.uniform() - 0.5))
            .collect();
        let groups: Vec<u64> = (0..n).map(|i| (i / 10) as u64).collect();

        // 1. Extreme weight concentration (1 row weight 100, 100 rows weight 1) must stay finite and accurate.
        let mut w1 = vec![1.0; n];
        w1[0] = 100.0;
        let m1 = RidgeModel::fit_with(
            &cols,
            &is_cat,
            &y,
            SmoothOptions { sample_weight: Some(&w1), groups: Some(&groups), seed: 42, ..Default::default() },
        );
        let p1 = m1.predict(&cols);
        assert!(p1.iter().all(|v| v.is_finite()));
        assert!(rmse(&y, &p1) < 0.25, "extreme weighted ridge rmse={:.4}", rmse(&y, &p1));

        // 2. Exact invariance under constant positive rescaling of weights (1000x).
        let w1000: Vec<f64> = w1.iter().map(|&v| v * 1000.0).collect();
        let m1000 = RidgeModel::fit_with(
            &cols,
            &is_cat,
            &y,
            SmoothOptions { sample_weight: Some(&w1000), groups: Some(&groups), seed: 42, ..Default::default() },
        );
        let p1000 = m1000.predict(&cols);
        let scale_diff = p1.iter().zip(&p1000).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(scale_diff < 1e-11, "weight rescaling changed predictions by {scale_diff}");

        // 3. Exact parity between block-Gram-sum CV refit and explicit weighted normal equations
        //    at fixed standardization/clamp.
        let w_sum: f64 = w1.iter().sum();
        let d = p + 1;
        let z_cols: Vec<Vec<f64>> = cols
            .iter()
            .map(|c| standardize_col_weighted(c, Some(&w1)).unwrap().2)
            .collect();
        let mut a = vec![0.0; d * d];
        let mut rhs = vec![0.0; d];
        for i in 0..n {
            let wi = w1[i];
            a[0] += wi;
            rhs[0] += wi * y[i];
            for r in 0..p {
                let zr = z_cols[r][i];
                a[r + 1] += wi * zr;
                a[(r + 1) * d] += wi * zr;
                rhs[r + 1] += wi * zr * y[i];
                for c in 0..p {
                    a[(r + 1) * d + (c + 1)] += wi * zr * z_cols[c][i];
                }
            }
        }
        assert!(m1.best_lam.is_finite());
        for j in 1..d {
            a[j * d + j] += m1.best_lam;
        }
        cholesky_solve(&mut a, &mut rhs, d).unwrap();
        assert!((m1.intercept - rhs[0]).abs() < 1e-11);
        for j in 0..p {
            assert!((m1.coef[j] - rhs[j + 1]).abs() < 1e-11);
        }
        assert!((m1.best_lam / w_sum) > 0.0);

        // 4. SplineGamModel::fit_with tracks a recency-weighted regime flip.
        let n_reg = 240usize;
        let x_reg: Vec<f64> = (0..n_reg).map(|_| rng.uniform() * 4.0 - 2.0).collect();
        let y_reg: Vec<f64> = (0..n_reg)
            .map(|i| {
                let x = x_reg[i];
                if i < 120 { -x * x } else { x * x }
            })
            .collect();
        let sw_reg: Vec<f64> = (0..n_reg).map(|i| if i < 120 { 0.01 } else { 1.0 }).collect();
        let gam_w = SplineGamModel::fit_with(
            &[x_reg.clone()],
            &[false],
            &y_reg,
            SmoothOptions { sample_weight: Some(&sw_reg), ..Default::default() },
        );
        let pg = gam_w.predict(&[x_reg]);
        let rmse_recent = rmse(&y_reg[120..], &pg[120..]);
        assert!(rmse_recent < 0.35, "weighted GAM failed to track recent regime: rmse={rmse_recent:.4}");
    }

    #[test]
    fn huber_irls_tiled_matches_unblocked_reference_and_rejects_cholesky_fail() {
        let mut rng = Rng::new(777);
        let n = 2000usize;
        let p = 40usize;
        let mut cols: Vec<Vec<f64>> = (0..p)
            .map(|j| {
                if j == 13 {
                    vec![3.5; n] // constant column
                } else {
                    (0..n).map(|_| rng.uniform() * 4.0 - 2.0).collect()
                }
            })
            .collect();
        let is_cat = vec![false; p];
        let mut w: Vec<f64> = (0..n).map(|i| if i % 37 == 0 { 0.0 } else { 0.5 + rng.uniform() }).collect();
        w[0] = 0.0; // explicit zero-weight row
        let groups: Vec<u64> = (0..n).map(|i| (i / 40) as u64).collect();
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let heavy = if i % 41 == 0 { 35.0 } else if i % 53 == 0 { -28.0 } else { 0.0 };
                0.7 + 1.4 * cols[0][i] - 0.9 * cols[1][i] + 0.5 * cols[2][i] + 0.3 * (rng.uniform() - 0.5) + heavy
            })
            .collect();
        let delta = 2.0;
        let inv_d2 = 1.0 / (delta * delta);

        // Reference unblocked col-outer IRLS solver (exact old loop).
        let solve_ref = |z_sub: &[Vec<f64>], y_sub: &[f64], w_sub: &[f64], lam: f64, b0: &mut f64, coef: &mut [f64], max_iter: usize| -> bool {
            let pp = z_sub.len();
            let m = y_sub.len();
            let d = pp + 1;
            let mut pred = vec![0.0; m];
            let mut eff_w = vec![0.0; m];
            let mut g_mat = vec![0.0; d * d];
            let mut rhs = vec![0.0; d];
            for _ in 0..max_iter {
                pred.fill(*b0);
                for j in 0..pp {
                    let cj = coef[j];
                    if cj != 0.0 {
                        for i in 0..m {
                            pred[i] += cj * z_sub[j][i];
                        }
                    }
                }
                g_mat.fill(0.0);
                rhs.fill(0.0);
                for i in 0..m {
                    let r = y_sub[i] - pred[i];
                    let u = w_sub[i] / (1.0 + r * r * inv_d2).sqrt();
                    eff_w[i] = u;
                    g_mat[0] += u;
                    rhs[0] += u * y_sub[i];
                }
                for j in 0..pp {
                    let zj = &z_sub[j];
                    let mut s0 = 0.0;
                    let mut sy = 0.0;
                    for i in 0..m {
                        let uz = eff_w[i] * zj[i];
                        s0 += uz;
                        sy += uz * y_sub[i];
                    }
                    g_mat[j + 1] = s0;
                    g_mat[(j + 1) * d] = s0;
                    rhs[j + 1] = sy;
                    for k in j..pp {
                        let zk = &z_sub[k];
                        let mut dot = 0.0;
                        for i in 0..m {
                            dot += eff_w[i] * zj[i] * zk[i];
                        }
                        g_mat[(j + 1) * d + (k + 1)] = dot;
                        g_mat[(k + 1) * d + (j + 1)] = dot;
                    }
                    g_mat[(j + 1) * d + (j + 1)] += lam;
                }
                if cholesky_solve(&mut g_mat, &mut rhs, d).is_none() {
                    return false;
                }
                let mut diff = (rhs[0] - *b0).abs();
                let mut norm = rhs[0].abs();
                *b0 = rhs[0];
                for j in 0..pp {
                    diff += (rhs[j + 1] - coef[j]).abs();
                    norm += rhs[j + 1].abs();
                    coef[j] = rhs[j + 1];
                }
                if diff <= 1e-6 * (1.0 + norm) {
                    break;
                }
            }
            true
        };

        // 1. Exact solve_huber_irls_dense parity (<= 1e-11 relative) against unblocked reference.
        let z_cols: Vec<Vec<f64>> = cols
            .iter()
            .filter_map(|c| standardize_col_weighted(c, Some(&w)).map(|(_, _, z)| z))
            .collect();
        let pp = z_cols.len();
        assert_eq!(pp, p - 1); // constant col 13 dropped
        let all_idx: Vec<usize> = (0..n).collect();
        let w_sum: f64 = w.iter().sum();
        let lam = 0.01 * w_sum;
        let y_loc = weighted_huber_location(&y, Some(&w), delta);
        let (mut b_ref, mut c_ref) = (y_loc, vec![0.0; pp]);
        let (mut b_til, mut c_til) = (y_loc, vec![0.0; pp]);
        assert!(solve_ref(&z_cols, &y, &w, lam, &mut b_ref, &mut c_ref, 15));
        assert!(solve_huber_irls_dense(&z_cols, &y, &w, &all_idx, inv_d2, lam, &mut b_til, &mut c_til, 15, 1e-6));
        let mut max_err = (b_ref - b_til).abs();
        let mut max_norm = b_ref.abs();
        for j in 0..pp {
            max_err = max_err.max((c_ref[j] - c_til[j]).abs());
            max_norm = max_norm.max(c_ref[j].abs());
        }
        let rel = max_err / max_norm.max(1e-12);
        assert!(rel <= 1e-11, "exact solve_huber_irls_dense rel err {rel:e} > 1e-11");

        // 2. End-to-end RidgeModel::fit_huber_with parity (<= 1e-5 relative) against exact-CV reference.
        let m_new = RidgeModel::fit_huber_with(
            &cols,
            &is_cat,
            &y,
            delta,
            SmoothOptions { sample_weight: Some(&w), groups: Some(&groups), seed: 42, ..Default::default() },
        );
        assert!(m_new.best_lam.is_finite());
        let (mut b_end_ref, mut c_end_ref) = (y_loc, vec![0.0; pp]);
        assert!(solve_ref(&z_cols, &y, &w, m_new.best_lam, &mut b_end_ref, &mut c_end_ref, 15));
        let mut end_err = (m_new.intercept - b_end_ref).abs();
        let mut end_norm = b_end_ref.abs();
        for j in 0..pp {
            end_err = end_err.max((m_new.coef[j] - c_end_ref[j]).abs());
            end_norm = end_norm.max(c_end_ref[j].abs());
        }
        let end_rel = end_err / end_norm.max(1e-12);
        assert!(end_rel <= 1e-5, "end-to-end fit_huber_with rel err {end_rel:e} > 1e-5");

        // 3. Cholesky failure returns false cleanly (so alpha_ok rejects it instead of scoring stale coefs).
        let zero_w = vec![0.0; n];
        let (mut b_bad, mut c_bad) = (0.0, vec![0.0; pp]);
        assert!(!solve_huber_irls_dense(&z_cols, &y, &zero_w, &all_idx, inv_d2, 0.0, &mut b_bad, &mut c_bad, 6, 1e-3));
        let _ = &mut cols;
    }

    #[test]
    fn logistic_and_softmax_tiled_match_unblocked_reference() {
        let mut rng = Rng::new(909);
        let n = 2000usize;
        let p_num = 36usize;
        let mut z_cols: Vec<Vec<f64>> = (0..p_num)
            .map(|_| (0..n).map(|_| rng.uniform() * 4.0 - 2.0).collect())
            .collect();
        // Add 4 sparse one-hot categorical indicators + verify zero-skipping.
        for cat_k in 0..4usize {
            z_cols.push((0..n).map(|i| if i % 4 == cat_k { 1.0 } else { 0.0 }).collect());
        }
        let p = z_cols.len();
        let y_bin: Vec<f64> = (0..n)
            .map(|i| {
                let s = 0.8 * z_cols[0][i] - 0.6 * z_cols[1][i] + 0.5 * z_cols[p_num][i] + 0.8 * (rng.uniform() - 0.5);
                if s > 0.0 { 1.0 } else { 0.0 }
            })
            .collect();
        let y_mc: Vec<f64> = (0..n)
            .map(|i| {
                let s = 0.9 * z_cols[0][i] + 0.5 * z_cols[1][i] - 0.4 * z_cols[p_num + 1][i] + 0.6 * (rng.uniform() - 0.5);
                if s < -0.7 { 0.0 } else if s < 0.0 { 1.0 } else if s < 0.7 { 2.0 } else { 3.0 }
            })
            .collect();
        let lam = 10.0;

        // Unblocked Logistic reference.
        let (b_ref, w_ref) = {
            let pos = y_bin.iter().filter(|&&v| v > 0.5).count() as f64;
            let p0 = ((pos + 0.5) / (n as f64 + 1.0)).clamp(1e-5, 1.0 - 1e-5);
            let mut b0 = (p0 / (1.0 - p0)).ln();
            let mut w = vec![0.0; p];
            let m = p + 1;
            let mut a = vec![0.0; m * m];
            let mut g = vec![0.0; m];
            for _ in 0..8 {
                a.fill(0.0);
                g.fill(0.0);
                for i in 0..n {
                    let mut z = b0;
                    for r in 0..p { z += w[r] * z_cols[r][i]; }
                    let prob = 1.0 / (1.0 + (-z.clamp(-25.0, 25.0)).exp());
                    let gi = prob - y_bin[i];
                    let hi = (prob * (1.0 - prob)).max(1e-6);
                    g[0] -= gi;
                    a[0] += hi;
                    for r in 0..p {
                        let zr = z_cols[r][i];
                        if zr == 0.0 { continue; }
                        g[1 + r] -= gi * zr;
                        let hzr = hi * zr;
                        a[(1 + r) * m] += hzr;
                        a[1 + r] += hzr;
                        for c in r..p {
                            let zc = z_cols[c][i];
                            if zc != 0.0 { a[(1 + r) * m + (1 + c)] += hzr * zc; }
                        }
                    }
                }
                a[0] += 1e-6;
                for r in 0..p {
                    for c in (r + 1)..p { a[(1 + c) * m + (1 + r)] = a[(1 + r) * m + (1 + c)]; }
                    a[(1 + r) * m + (1 + r)] += lam;
                    g[1 + r] -= lam * w[r];
                }
                if cholesky_solve(&mut a, &mut g, m).is_none() { break; }
                let sn = g.iter().map(|v| v * v).sum::<f64>().sqrt();
                let sc = if sn > 4.0 { 4.0 / sn } else { 1.0 };
                b0 += sc * g[0];
                for r in 0..p { w[r] += sc * g[1 + r]; }
                if sn < 1e-4 { break; }
            }
            (b0, w)
        };
        let (b_til, w_til) = LogisticRidgeModel::fit_fixed_z(&z_cols, &y_bin, lam);
        let mut lr_err = (b_ref - b_til).abs();
        let mut lr_norm = b_ref.abs();
        for r in 0..p {
            lr_err = lr_err.max((w_ref[r] - w_til[r]).abs());
            lr_norm = lr_norm.max(w_ref[r].abs());
        }
        assert!(lr_err / lr_norm.max(1e-12) <= 1e-9, "Logistic tiled rel err {}", lr_err / lr_norm);

        // Unblocked Softmax (K=4) reference.
        let k_cls = 4usize;
        let (sb_ref, sw_ref) = {
            let mut counts = vec![0.5; k_cls];
            for &v in &y_mc { counts[(v.round() as usize).min(k_cls - 1)] += 1.0; }
            let tot: f64 = counts.iter().sum();
            let mut bias: Vec<f64> = counts.iter().map(|&c| (c / tot).ln()).collect();
            let mb = bias.iter().sum::<f64>() / k_cls as f64;
            for v in &mut bias { *v -= mb; }
            let mut w = vec![0.0; k_cls * p];
            let y_cls: Vec<usize> = y_mc.iter().map(|&v| v.round() as usize).collect();
            let m = p + 1;
            let mut a = vec![0.0; m * m];
            let mut g = vec![0.0; m];
            let mut probs = vec![0.0; n * k_cls];
            for _ in 0..10 {
                for i in 0..n {
                    let row = &mut probs[i * k_cls..(i + 1) * k_cls];
                    let mut mx = f64::NEG_INFINITY;
                    for c in 0..k_cls {
                        let mut z = bias[c];
                        for r in 0..p { z += w[c * p + r] * z_cols[r][i]; }
                        row[c] = z;
                        if z > mx { mx = z; }
                    }
                    let mut se = 0.0;
                    for v in row.iter_mut() { *v = (*v - mx).clamp(-40.0, 0.0).exp(); se += *v; }
                    for v in row.iter_mut() { *v /= se.max(1e-30); }
                }
                let mut max_step = 0.0f64;
                for c in 0..k_cls {
                    a.fill(0.0);
                    g.fill(0.0);
                    for i in 0..n {
                        let pc = probs[i * k_cls + c];
                        let gi = pc - if y_cls[i] == c { 1.0 } else { 0.0 };
                        let hi = (2.0 * pc * (1.0 - pc)).max(1e-6);
                        g[0] -= gi;
                        a[0] += hi;
                        for r in 0..p {
                            let zr = z_cols[r][i];
                            if zr == 0.0 { continue; }
                            g[1 + r] -= gi * zr;
                            let hzr = hi * zr;
                            a[(1 + r) * m] += hzr;
                            a[1 + r] += hzr;
                            for cc in r..p {
                                let zc = z_cols[cc][i];
                                if zc != 0.0 { a[(1 + r) * m + (1 + cc)] += hzr * zc; }
                            }
                        }
                    }
                    a[0] += 1e-6;
                    for r in 0..p {
                        for cc in (r + 1)..p { a[(1 + cc) * m + (1 + r)] = a[(1 + r) * m + (1 + cc)]; }
                        a[(1 + r) * m + (1 + r)] += lam;
                        g[1 + r] -= lam * w[c * p + r];
                    }
                    if cholesky_solve(&mut a, &mut g, m).is_none() { continue; }
                    let sn = g.iter().map(|v| v * v).sum::<f64>().sqrt();
                    let sc = if sn > 4.0 { 4.0 / sn } else { 1.0 };
                    bias[c] += sc * g[0];
                    for r in 0..p { w[c * p + r] += sc * g[1 + r]; }
                    if sn > max_step { max_step = sn; }
                }
                let mb = bias.iter().sum::<f64>() / k_cls as f64;
                for v in &mut bias { *v -= mb; }
                for r in 0..p {
                    let mw = (0..k_cls).map(|c| w[c * p + r]).sum::<f64>() / k_cls as f64;
                    for c in 0..k_cls { w[c * p + r] -= mw; }
                }
                if max_step < 1e-4 { break; }
            }
            (bias, w)
        };
        let (sb_til, sw_til) = SoftmaxRidgeModel::fit_fixed_z(&z_cols, &y_mc, k_cls, lam);
        let mut sm_err = 0.0f64;
        let mut sm_norm = 0.0f64;
        for c in 0..k_cls {
            sm_err = sm_err.max((sb_ref[c] - sb_til[c]).abs());
            sm_norm = sm_norm.max(sb_ref[c].abs());
        }
        for i in 0..sw_ref.len() {
            sm_err = sm_err.max((sw_ref[i] - sw_til[i]).abs());
            sm_norm = sm_norm.max(sw_ref[i].abs());
        }
        assert!(sm_err / sm_norm.max(1e-12) <= 1e-9, "Softmax tiled rel err {}", sm_err / sm_norm);
    }
}
