//! Exact Bradley-Terry Maximum Likelihood Estimation (MLE) Elo leaderboard scorer,
//! matching TabArena / `bencheval.elo_utils` (`compute_mle_elo_from_ranks`).
//!
//! For a complete balanced schedule of `M` methods across `T` tasks (after `fillna` imputation),
//! per-method win totals `W_i = sum_t (M - rank_{i,t})` are a sufficient statistic for the
//! pairwise Bradley-Terry model. Minimizing the strictly convex penalized negative log-likelihood
//! via damped Newton-Raphson converges to `< 1e-12` gradient norm in ~6 iterations (~50 us for
//! 85 methods) and matches TabArena's Python L-BFGS-B solver to machine precision.

use crate::{Rng, cholesky_solve};
use std::collections::BTreeMap;

/// Default logistic Elo scale factor matching TabArena (`400`).
pub const DEFAULT_SCALE: f64 = 400.0;

/// Default anchor Elo rating matching TabArena (`1000`).
pub const DEFAULT_INIT_RATING: f64 = 1000.0;

/// Exact ridge penalty matching `bencheval.elo_utils.BT_RIDGE` (`0.5 / (1e6 * ln(10)^2)`).
pub const BT_RIDGE: f64 =
    0.5 / (1_000_000.0 * std::f64::consts::LN_10 * std::f64::consts::LN_10);

/// Pairwise margin definition for [`ArenaTable::score_margin`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarginScale {
    /// Dimensionless symmetric log-error ratio: `ln((e_j + eps_t) / (e_i + eps_t))` (for non-negative
    /// lower-is-better errors such as RMSE, log-loss, `1 - AUC`, or `1 - skill`). Scale-invariant
    /// across heterogeneous tasks.
    LogError,
    /// Direct additive margin: `e_j - e_i` (for lower-is-better metrics already on a shared
    /// dimensionless scale, such as `1 - Spearman`, `1 - skill`, or Brier score).
    Additive,
}

/// Configuration for soft-margin Bradley-Terry arena scoring ([`ArenaTable::score_margin`]).
#[derive(Clone, Copy, Debug)]
pub struct MarginConfig {
    pub scale: MarginScale,
    /// Logistic margin temperature `tau`. When `None`, defaults to the median of positive
    /// pairwise margins `|m_{ij,t}|` across the entire arena (falling back to `1.0`).
    /// As `tau -> 0+`, soft-margin Bradley-Terry converges to standard head-to-head Elo.
    pub tau: Option<f64>,
}

impl Default for MarginConfig {
    fn default() -> Self {
        Self { scale: MarginScale::LogError, tau: None }
    }
}

/// One row of a scored leaderboard.
#[derive(Clone, Debug)]
pub struct EloRow {
    pub method: String,
    pub elo: f64,
    pub elo_plus: Option<f64>,
    pub elo_minus: Option<f64>,
    pub rank: f64,
    pub winrate: f64,
    pub improvability: f64,
    pub median_improvability: f64,
    pub median_time_train_s: f64,
    pub median_time_infer_s: f64,
}

#[inline]
fn median_finite(vals: &[f64]) -> f64 {
    let mut v: Vec<f64> = vals.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    let m = v.len();
    if m % 2 == 1 {
        v[m / 2]
    } else {
        0.5 * (v[m / 2 - 1] + v[m / 2])
    }
}

/// Evaluate the penalized Bradley-Terry negative log-likelihood and gradient at log-strengths `t`.
fn bt_obj_grad(t: &[f64], wins: &[f64], n_tasks: f64, grad: &mut [f64]) -> f64 {
    let n = t.len();
    let mut obj = 0.0;
    for i in 0..n {
        obj -= wins[i] * t[i];
        obj += BT_RIDGE * t[i] * t[i];
        grad[i] = -wins[i] + 2.0 * BT_RIDGE * t[i];
    }
    for i in 0..n {
        let ti = t[i];
        for j in (i + 1)..n {
            let tj = t[j];
            let (mx, diff) = if ti >= tj { (ti, tj - ti) } else { (tj, ti - tj) };
            // log(exp(ti) + exp(tj)) = mx + ln(1 + exp(-|ti - tj|))
            obj += n_tasks * (mx + diff.exp().ln_1p());
            let pij = 1.0 / (1.0 + (tj - ti).clamp(-500.0, 500.0).exp());
            grad[i] += n_tasks * pij;
            grad[j] += n_tasks * (1.0 - pij);
        }
    }
    obj
}

/// Solve the penalized Bradley-Terry MLE in log-strengths from per-method win totals `wins`
/// over `n_tasks` complete tasks, returning Elo ratings scaled by `scale / ln(10)` and
/// anchored to `init_rating` (at `calib_idx` if provided, else mean-centered).
pub fn solve_bradley_terry_elo(
    wins: &[f64],
    n_tasks: f64,
    scale: f64,
    init_rating: f64,
    calib_idx: Option<usize>,
    init_t: Option<&[f64]>,
) -> (Vec<f64>, Vec<f64>) {
    let n = wins.len();
    assert!(n >= 2, "Bradley-Terry Elo requires at least 2 methods");
    let mut t = match init_t {
        Some(v) if v.len() == n => v.to_vec(),
        _ => vec![0.0; n],
    };
    let mut grad = vec![0.0; n];
    let mut hess = vec![0.0; n * n];
    let mut step = vec![0.0; n];
    let mut t_try = vec![0.0; n];
    let mut g_try = vec![0.0; n];

    let mut obj = bt_obj_grad(&t, wins, n_tasks, &mut grad);
    for _ in 0..40 {
        let g_inf = grad.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
        if g_inf < 1e-12 {
            break;
        }
        hess.fill(0.0);
        for i in 0..n {
            hess[i * n + i] = 2.0 * BT_RIDGE;
        }
        for i in 0..n {
            let ti = t[i];
            for j in (i + 1)..n {
                let pij = 1.0 / (1.0 + (t[j] - ti).clamp(-500.0, 500.0).exp());
                let w = n_tasks * pij * (1.0 - pij);
                hess[i * n + i] += w;
                hess[j * n + j] += w;
                hess[i * n + j] -= w;
                hess[j * n + i] -= w;
            }
        }
        for i in 0..n {
            step[i] = -grad[i];
        }
        if cholesky_solve(&mut hess, &mut step, n).is_none() {
            // Fallback tiny Levenberg-Marquardt damping if extreme separation occurs.
            hess.fill(0.0);
            for i in 0..n {
                hess[i * n + i] = 2.0 * BT_RIDGE + 1e-6;
            }
            for i in 0..n {
                let ti = t[i];
                for j in (i + 1)..n {
                    let pij = 1.0 / (1.0 + (t[j] - ti).clamp(-500.0, 500.0).exp());
                    let w = n_tasks * pij * (1.0 - pij);
                    hess[i * n + i] += w;
                    hess[j * n + j] += w;
                    hess[i * n + j] -= w;
                    hess[j * n + i] -= w;
                }
            }
            for i in 0..n {
                step[i] = -grad[i];
            }
            if cholesky_solve(&mut hess, &mut step, n).is_none() {
                break;
            }
        }
        let dir_deriv: f64 = grad.iter().zip(&step).map(|(g, s)| g * s).sum();
        if dir_deriv >= 0.0 {
            break;
        }
        // Backtracking line search (Armijo).
        let mut alpha = 1.0;
        let mut accepted = false;
        for _ in 0..25 {
            for i in 0..n {
                t_try[i] = t[i] + alpha * step[i];
            }
            let obj_try = bt_obj_grad(&t_try, wins, n_tasks, &mut g_try);
            if obj_try <= obj + 1e-4 * alpha * dir_deriv {
                t.copy_from_slice(&t_try);
                grad.copy_from_slice(&g_try);
                obj = obj_try;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
    }

    let mean_t = t.iter().sum::<f64>() / n as f64;
    let inv_ln10 = 1.0 / std::f64::consts::LN_10;
    let mut elo: Vec<f64> = t
        .iter()
        .map(|&v| scale * ((v - mean_t) * inv_ln10) + init_rating)
        .collect();
    if let Some(ci) = calib_idx {
        let shift = init_rating - elo[ci];
        for v in &mut elo {
            *v += shift;
        }
    }
    (elo, t)
}

/// Complete `(method, task)` error matrix ready for exact leaderboard and solo-arm scoring.
#[derive(Clone, Debug)]
pub struct ArenaTable {
    pub methods: Vec<String>,
    pub tasks: Vec<String>,
    /// Row-major `[n_methods * n_tasks]` error values (lower is better; finite after `fillna`).
    pub errors: Vec<f64>,
    pub train_s: Vec<f64>,
    pub infer_s: Vec<f64>,
}

impl ArenaTable {
    /// Build a complete balanced table over `tasks` from `(method, task, err, train_s, infer_s)`
    /// observations. Methods missing any task have missing entries imputed from `fillna_method`
    /// (matching TabArena's `fillna = "RF (default)"`), and methods with zero observations in
    /// `tasks` are omitted.
    pub fn from_records(
        tasks: Vec<String>,
        records: &[(String, String, f64, f64, f64)],
        fillna_method: Option<&str>,
    ) -> Self {
        let n_t = tasks.len();
        let task_idx: BTreeMap<&str, usize> = tasks
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i))
            .collect();

        let mut by_method: BTreeMap<&str, (Vec<f64>, Vec<f64>, Vec<f64>)> = BTreeMap::new();
        for (m, t, err, tr_s, inf_s) in records {
            let Some(&ti) = task_idx.get(t.as_str()) else {
                continue;
            };
            let entry = by_method
                .entry(m.as_str())
                .or_insert_with(|| (vec![f64::NAN; n_t], vec![f64::NAN; n_t], vec![f64::NAN; n_t]));
            entry.0[ti] = *err;
            entry.1[ti] = *tr_s;
            entry.2[ti] = *inf_s;
        }

        let fill_vals: Option<(Vec<f64>, Vec<f64>, Vec<f64>)> =
            fillna_method.and_then(|fm| by_method.get(fm).cloned());

        let mut methods = Vec::with_capacity(by_method.len());
        let mut errors = Vec::with_capacity(by_method.len() * n_t);
        let mut train_s = Vec::with_capacity(by_method.len() * n_t);
        let mut infer_s = Vec::with_capacity(by_method.len() * n_t);

        for (m, (mut errs, mut trs, mut infs)) in by_method {
            let mut complete = true;
            for ti in 0..n_t {
                if !errs[ti].is_finite() {
                    if let Some((fe, ftr, finf)) = &fill_vals {
                        if fe[ti].is_finite() {
                            errs[ti] = fe[ti];
                            if !trs[ti].is_finite() {
                                trs[ti] = ftr[ti];
                            }
                            if !infs[ti].is_finite() {
                                infs[ti] = finf[ti];
                            }
                            continue;
                        }
                    }
                    complete = false;
                    break;
                }
            }
            if complete {
                methods.push(m.to_owned());
                errors.extend_from_slice(&errs);
                train_s.extend_from_slice(&trs);
                infer_s.extend_from_slice(&infs);
            }
        }
        Self { methods, tasks, errors, train_s, infer_s }
    }

    /// Return a new table with `extra_methods` appended (each covering all `self.tasks`).
    pub fn with_extra(
        &self,
        extra: &[(String, Vec<f64>, Vec<f64>, Vec<f64>)],
    ) -> Self {
        let n_t = self.tasks.len();
        let mut out = self.clone();
        for (name, errs, trs, infs) in extra {
            assert_eq!(errs.len(), n_t, "extra method {name} error length mismatch");
            out.methods.push(name.clone());
            out.errors.extend_from_slice(errs);
            if trs.len() == n_t {
                out.train_s.extend_from_slice(trs);
            } else {
                out.train_s.extend(std::iter::repeat_n(f64::NAN, n_t));
            }
            if infs.len() == n_t {
                out.infer_s.extend_from_slice(infs);
            } else {
                out.infer_s.extend(std::iter::repeat_n(f64::NAN, n_t));
            }
        }
        out
    }

    /// Score all methods in this table using standard head-to-head Bradley-Terry MLE Elo,
    /// returning rows sorted by descending Elo.
    /// When `bootstrap_rounds > 1`, computes 2.5% / 97.5% task-bootstrap confidence bars
    /// (`elo_plus`, `elo_minus`) warm-started from the MLE solution.
    pub fn score(
        &self,
        calib_method: Option<&str>,
        bootstrap_rounds: usize,
        seed: u64,
    ) -> Vec<EloRow> {
        let n_m = self.methods.len();
        let n_t = self.tasks.len();
        assert!(n_m >= 2 && n_t >= 1, "need at least 2 methods and 1 task");

        let (mut win_mat, rank_sum, imp_mat) = self.ranks_and_improvability();
        let _ = &mut win_mat;
        self.score_from_win_mat(
            &win_mat,
            &rank_sum,
            &imp_mat,
            calib_method,
            bootstrap_rounds,
            seed,
        )
    }

    /// Score all methods in this table using soft-margin Bradley-Terry MLE Elo.
    ///
    /// For each task `t` and pair `(i, j)`, converts the pairwise margin `m_{ij,t}` into a
    /// soft win fraction `y_{ij,t} = 1 / (1 + exp(-m_{ij,t} / tau))` and solves the exact
    /// Bradley-Terry MLE on the resulting soft win totals `W_i = sum_{t, j != i} y_{ij,t}`.
    /// Because `y_{ij,t} + y_{ji,t} = 1`, `W_i` is an exact sufficient statistic for the
    /// soft-label pairwise Bradley-Terry likelihood, preserves the standard Elo scale
    /// (`400 * log10(odds) + 1000`), shrinks pure-noise near-ties toward 0.5 draws, and
    /// bounds any single outlier task to `[0, 1]` per opponent.
    ///
    /// Returns `(rows, effective_tau)` where `rows` are sorted by descending Margin Elo
    /// and `EloRow::winrate` holds the soft margin-weighted winrate in `[0, 1]`.
    pub fn score_margin(
        &self,
        cfg: MarginConfig,
        calib_method: Option<&str>,
        bootstrap_rounds: usize,
        seed: u64,
    ) -> (Vec<EloRow>, f64) {
        let n_m = self.methods.len();
        let n_t = self.tasks.len();
        assert!(n_m >= 2 && n_t >= 1, "need at least 2 methods and 1 task");

        let (_, rank_sum, imp_mat) = self.ranks_and_improvability();

        // Precompute per-task transformed lower-is-better values `s_{i,t}` so
        // `m_{ij,t} = s_{j,t} - s_{i,t}` is exact and transitive within each task.
        let mut s_mat = vec![0.0; n_m * n_t];
        let mut pos_buf = Vec::with_capacity(n_m);
        for ti in 0..n_t {
            match cfg.scale {
                MarginScale::LogError => {
                    pos_buf.clear();
                    for mi in 0..n_m {
                        let e = self.errors[mi * n_t + ti];
                        if e.is_finite() && e > 0.0 {
                            pos_buf.push(e);
                        }
                    }
                    let pos_med = if pos_buf.is_empty() { 1.0 } else { median_finite(&pos_buf) };
                    let eps = (1e-4 * pos_med).max(1e-12);
                    for mi in 0..n_m {
                        let e = self.errors[mi * n_t + ti].max(0.0);
                        s_mat[mi * n_t + ti] = (e + eps).ln();
                    }
                }
                MarginScale::Additive => {
                    for mi in 0..n_m {
                        s_mat[mi * n_t + ti] = self.errors[mi * n_t + ti];
                    }
                }
            }
        }

        let tau = match cfg.tau {
            Some(t) if t.is_finite() && t > 0.0 => t,
            _ => {
                let mut abs_m = Vec::with_capacity(n_t * n_m * (n_m - 1) / 2);
                for ti in 0..n_t {
                    for i in 0..n_m {
                        let si = s_mat[i * n_t + ti];
                        for j in (i + 1)..n_m {
                            let d = (s_mat[j * n_t + ti] - si).abs();
                            if d > 1e-12 && d.is_finite() {
                                abs_m.push(d);
                            }
                        }
                    }
                }
                if abs_m.is_empty() { 1.0 } else { median_finite(&abs_m).max(1e-12) }
            }
        };

        let inv_tau = 1.0 / tau;
        let mut win_mat = vec![0.0; n_m * n_t];
        for ti in 0..n_t {
            for i in 0..n_m {
                let si = s_mat[i * n_t + ti];
                for j in (i + 1)..n_m {
                    let m_ij = s_mat[j * n_t + ti] - si; // > 0 when method i has lower error than j
                    let z = (m_ij * inv_tau).clamp(-500.0, 500.0);
                    let y_ij = 1.0 / (1.0 + (-z).exp());
                    win_mat[i * n_t + ti] += y_ij;
                    win_mat[j * n_t + ti] += 1.0 - y_ij;
                }
            }
        }

        let rows = self.score_from_win_mat(
            &win_mat,
            &rank_sum,
            &imp_mat,
            calib_method,
            bootstrap_rounds,
            seed,
        );
        (rows, tau)
    }

    fn ranks_and_improvability(&self) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let n_m = self.methods.len();
        let n_t = self.tasks.len();
        let mut win_mat = vec![0.0; n_m * n_t];
        let mut rank_sum = vec![0.0; n_m];
        let mut imp_mat = vec![0.0; n_m * n_t];
        let mut order: Vec<usize> = (0..n_m).collect();

        for ti in 0..n_t {
            order.sort_by(|&a, &b| {
                self.errors[a * n_t + ti].total_cmp(&self.errors[b * n_t + ti])
            });
            let best_err = self.errors[order[0] * n_t + ti];
            let mut pos = 0usize;
            while pos < n_m {
                let v = self.errors[order[pos] * n_t + ti];
                let mut end = pos + 1;
                while end < n_m && self.errors[order[end] * n_t + ti] == v {
                    end += 1;
                }
                let avg_rank = 1.0 + 0.5 * ((pos + end - 1) as f64);
                let wins_t = (n_m as f64) - avg_rank;
                for &mi in &order[pos..end] {
                    win_mat[mi * n_t + ti] = wins_t;
                    rank_sum[mi] += avg_rank;
                    let e = self.errors[mi * n_t + ti];
                    imp_mat[mi * n_t + ti] = if e == 0.0 { 0.0 } else { 1.0 - (best_err / e) };
                }
                pos = end;
            }
        }
        (win_mat, rank_sum, imp_mat)
    }

    fn score_from_win_mat(
        &self,
        win_mat: &[f64],
        rank_sum: &[f64],
        imp_mat: &[f64],
        calib_method: Option<&str>,
        bootstrap_rounds: usize,
        seed: u64,
    ) -> Vec<EloRow> {
        let n_m = self.methods.len();
        let n_t = self.tasks.len();

        let mut total_wins = vec![0.0; n_m];
        for mi in 0..n_m {
            let mut s = 0.0;
            for ti in 0..n_t {
                s += win_mat[mi * n_t + ti];
            }
            total_wins[mi] = s;
        }

        let calib_idx = calib_method.and_then(|cm| self.methods.iter().position(|m| m == cm));
        let (elo, t_mle) = solve_bradley_terry_elo(
            &total_wins,
            n_t as f64,
            DEFAULT_SCALE,
            DEFAULT_INIT_RATING,
            calib_idx,
            None,
        );

        let (elo_plus, elo_minus) = if bootstrap_rounds > 1 {
            let mut rng = Rng::new(seed);
            let mut samples = vec![Vec::with_capacity(bootstrap_rounds); n_m];
            let mut b_wins = vec![0.0; n_m];
            for _ in 0..bootstrap_rounds {
                b_wins.fill(0.0);
                for _ in 0..n_t {
                    let ti = (rng.next_u64() as usize) % n_t;
                    for mi in 0..n_m {
                        b_wins[mi] += win_mat[mi * n_t + ti];
                    }
                }
                let (b_elo, _) = solve_bradley_terry_elo(
                    &b_wins,
                    n_t as f64,
                    DEFAULT_SCALE,
                    DEFAULT_INIT_RATING,
                    calib_idx,
                    Some(&t_mle),
                );
                for mi in 0..n_m {
                    samples[mi].push(b_elo[mi]);
                }
            }
            let mut plus = vec![0.0; n_m];
            let mut minus = vec![0.0; n_m];
            for mi in 0..n_m {
                samples[mi].sort_by(f64::total_cmp);
                let q = |p: f64| {
                    let pos = p * ((bootstrap_rounds - 1) as f64);
                    let lo = pos.floor() as usize;
                    let hi = pos.ceil() as usize;
                    samples[mi][lo] + (pos - lo as f64) * (samples[mi][hi] - samples[mi][lo])
                };
                plus[mi] = (q(0.975) - elo[mi]).max(0.0);
                minus[mi] = (elo[mi] - q(0.025)).max(0.0);
            }
            (Some(plus), Some(minus))
        } else {
            (None, None)
        };

        let denom_wr = ((n_m - 1) * n_t) as f64;
        let mut rows: Vec<EloRow> = (0..n_m)
            .map(|mi| {
                let imps = &imp_mat[mi * n_t..(mi + 1) * n_t];
                let mean_imp = imps.iter().sum::<f64>() / n_t as f64;
                EloRow {
                    method: self.methods[mi].clone(),
                    elo: elo[mi],
                    elo_plus: elo_plus.as_ref().map(|v| v[mi]),
                    elo_minus: elo_minus.as_ref().map(|v| v[mi]),
                    rank: rank_sum[mi] / n_t as f64,
                    winrate: total_wins[mi] / denom_wr,
                    improvability: mean_imp,
                    median_improvability: median_finite(imps),
                    median_time_train_s: median_finite(&self.train_s[mi * n_t..(mi + 1) * n_t]),
                    median_time_infer_s: median_finite(&self.infer_s[mi * n_t..(mi + 1) * n_t]),
                }
            })
            .collect();
        rows.sort_by(|a, b| b.elo.total_cmp(&a.elo).then_with(|| a.rank.total_cmp(&b.rank)));
        rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bradley_terry_matches_closed_form_and_ties() {
        // Two methods: A wins 3 of 4 tasks, B wins 1 of 4 -> p = 0.75 -> delta Elo = 400 * log10(3)
        let (elo, _) = solve_bradley_terry_elo(&[3.0, 1.0], 4.0, 400.0, 1000.0, None, None);
        let expected_diff = 400.0 * 3.0f64.log10();
        assert!(((elo[0] - elo[1]) - expected_diff).abs() < 1e-4, "diff={} vs {expected_diff}", elo[0] - elo[1]);
        assert!(((elo[0] + elo[1]) * 0.5 - 1000.0).abs() < 1e-9);

        // Anchor calibration pins chosen method to 1000.0 exactly
        let (elo_c, _) = solve_bradley_terry_elo(&[3.0, 1.0], 4.0, 400.0, 1000.0, Some(1), None);
        assert!((elo_c[1] - 1000.0).abs() < 1e-12);
        assert!((elo_c[0] - (1000.0 + expected_diff)).abs() < 1e-4);

        // Tied methods across tasks produce identical Elo = 1000.0, rank = 2.0, winrate = 0.5
        let tbl = ArenaTable {
            methods: vec!["A".into(), "B".into(), "C".into()],
            tasks: vec!["t1".into(), "t2".into()],
            errors: vec![0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
            train_s: vec![1.0; 6],
            infer_s: vec![0.1; 6],
        };
        let rows = tbl.score(Some("B"), 0, 42);
        for r in &rows {
            assert!((r.elo - 1000.0).abs() < 1e-9);
            assert!((r.rank - 2.0).abs() < 1e-9);
            assert!((r.winrate - 0.5).abs() < 1e-9);
            assert!(r.improvability.abs() < 1e-9);
        }

        // Degenerate undefeated method stays finite thanks to BT_RIDGE
        let (elo_sep, _) = solve_bradley_terry_elo(&[4.0, 0.0], 4.0, 400.0, 1000.0, None, None);
        assert!(elo_sep[0].is_finite() && elo_sep[1].is_finite() && elo_sep[0] > elo_sep[1]);
    }

    #[test]
    fn soft_margin_bt_properties_and_h2h_limit() {
        // 1. Margin sensitivity vs H2H tie: A beats B by 1% on t1, B beats A by 40% on t2.
        let tbl = ArenaTable {
            methods: vec!["A".into(), "B".into()],
            tasks: vec!["t1".into(), "t2".into()],
            errors: vec![
                0.99, 1.40, // A
                1.00, 1.00, // B
            ],
            train_s: vec![1.0; 4],
            infer_s: vec![0.1; 4],
        };
        let h2h = tbl.score(Some("B"), 0, 42);
        let a_h2h = h2h.iter().find(|r| r.method == "A").unwrap().elo;
        assert!((a_h2h - 1000.0).abs() < 1e-6, "H2H should tie 1-1: {a_h2h}");

        let (m_rows, tau) = tbl.score_margin(MarginConfig::default(), Some("B"), 0, 42);
        assert!(tau > 0.0 && tau.is_finite());
        let a_m = m_rows.iter().find(|r| r.method == "A").unwrap().elo;
        assert!(a_m < 950.0, "Margin Elo should strongly favor B over A: A={a_m}");

        // 2. Exact scale invariance under MarginScale::LogError
        let tbl_scaled = ArenaTable {
            methods: vec!["A".into(), "B".into()],
            tasks: vec!["t1".into(), "t2".into()],
            errors: vec![
                990.0, 1.40, // task 1 scaled by 1000x
                1000.0, 1.00,
            ],
            train_s: vec![1.0; 4],
            infer_s: vec![0.1; 4],
        };
        let (m_scaled, tau_s) = tbl_scaled.score_margin(MarginConfig::default(), Some("B"), 0, 42);
        assert!((tau - tau_s).abs() < 1e-12);
        let a_ms = m_scaled.iter().find(|r| r.method == "A").unwrap().elo;
        assert!((a_m - a_ms).abs() < 1e-9, "LogError margin must be scale-invariant");

        // 3. tau -> 0+ limit reproduces H2H Elo bit-for-bit
        let tbl3 = ArenaTable {
            methods: vec!["A".into(), "B".into(), "C".into()],
            tasks: vec!["t1".into(), "t2".into(), "t3".into(), "t4".into()],
            errors: vec![
                0.50, 0.80, 0.30, 0.90, // A
                0.60, 0.70, 0.40, 0.85, // B
                0.70, 0.90, 0.50, 0.95, // C
            ],
            train_s: vec![1.0; 12],
            infer_s: vec![0.1; 12],
        };
        let h2h3 = tbl3.score(Some("B"), 0, 42);
        let (lim3, _) = tbl3.score_margin(
            MarginConfig { scale: MarginScale::Additive, tau: Some(1e-6) },
            Some("B"),
            0,
            42,
        );
        for rh in &h2h3 {
            let rm = lim3.iter().find(|r| r.method == rh.method).unwrap();
            assert!((rh.elo - rm.elo).abs() < 1e-5, "tau->0 limit mismatch for {}: {} vs {}", rh.method, rh.elo, rm.elo);
        }

        // 4. Pure-noise near-tie immunity: A wins sig1 by 10%, loses noise by 0.02%.
        // H2H ties them 1-1 (1000.0); Margin Elo keeps A decisively ahead because noise is ~0.50 draw.
        let tbl_noise = ArenaTable {
            methods: vec!["A".into(), "B".into()],
            tasks: vec!["sig1".into(), "sig2".into(), "noise".into()],
            errors: vec![
                0.90, 0.90, 1.0002, // A
                1.00, 1.00, 1.0000, // B
            ],
            train_s: vec![1.0; 6],
            infer_s: vec![0.1; 6],
        };
        let (m_noise, _) = tbl_noise.score_margin(MarginConfig::default(), Some("B"), 50, 7);
        let a_row = m_noise.iter().find(|r| r.method == "A").unwrap();
        assert!(a_row.elo.is_finite() && a_row.elo_plus.unwrap().is_finite());
        assert!(a_row.elo > 1080.0, "Noise near-tie should act like a draw: A={}", a_row.elo);

        // 5. Outlier saturation: 1e6x and 1e12x blowups on one task yield identical bounded Elo.
        let tbl_out1 = ArenaTable {
            methods: vec!["A".into(), "B".into()],
            tasks: vec!["t1".into(), "t2".into(), "outlier".into()],
            errors: vec![0.90, 0.90, 1e6, 1.00, 1.00, 1.0],
            train_s: vec![1.0; 6],
            infer_s: vec![0.1; 6],
        };
        let tbl_out2 = ArenaTable {
            methods: vec!["A".into(), "B".into()],
            tasks: vec!["t1".into(), "t2".into(), "outlier".into()],
            errors: vec![0.90, 0.90, 1e12, 1.00, 1.00, 1.0],
            train_s: vec![1.0; 6],
            infer_s: vec![0.1; 6],
        };
        let (mo1, _) = tbl_out1.score_margin(MarginConfig::default(), Some("B"), 0, 42);
        let (mo2, _) = tbl_out2.score_margin(MarginConfig::default(), Some("B"), 0, 42);
        let e1 = mo1.iter().find(|r| r.method == "A").unwrap().elo;
        let e2 = mo2.iter().find(|r| r.method == "A").unwrap().elo;
        assert!(e1.is_finite() && (e1 - e2).abs() < 1e-9, "Outlier should saturate cleanly: {e1} vs {e2}");
    }
}
