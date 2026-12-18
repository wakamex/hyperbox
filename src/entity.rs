//! Step-0 swappable external entity sufficient-statistic store (`hyperbox::entity`).
//!
//! Separates high-cardinality entity identifiers from `BinnedData` at Step 0 so trees never
//! split on raw entity IDs. Supports:
//! - Scalar empirical-Bayes Newton stores `(G_e, H_e, n_e)` across Regression, Binary, and
//!   Multiclass tasks.
//! - Per-entity linear-basis shift-factor stores `(Phi_e^T Phi_e, Phi_e^T r_e, n_e)` for
//!   regression (`basis_cols` non-empty, `p <= 8`), capturing entity-specific linear
//!   sensitivities to regime/regional covariates in `O(p^2)` floats per entity.
//! - Strict out-of-fold (K-fold or caller-provided day/block) store statistics during training
//!   to eliminate leave-one-out target-inversion leakage.
//! - Cold-start thinning and store dropout (`EntityStoreMode::Step0ThinDrop`) so the entity-blind
//!   tree core learns calibrated few-shot and context-gated store reading.
//! - Zero-retrain `O(k)` cold-start insertion, `O(k)` exponentially decayed drift updates, and
//!   `O(1)` exact store eviction (`remove_entity` / `clear_store`).

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::auto::{AutoConfig, AutoFitOptions, AutoMode, AutoModel, Task};
use crate::{Rng, VgbtError};

const MAX_BASIS_COLS: usize = 7; // p = 1 + basis_cols.len() <= 8

/// Training and inference mode for [`EntityStoreModel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum EntityStoreMode {
    /// Fast additive mode: entity-blind `F_cov(x_cov)` plus swappable empirical-Bayes store
    /// offsets (scalar or shift-factor). Zero Stage-B tree overhead and zero tree fingerprinting.
    AdditiveOnly,
    /// Full Step-0 mode: `F_cov` -> swappable store -> entity-blind `F_cap(x_cov, u_i)` trained
    /// with cold-start support thinning and store dropout on clean out-of-fold validation splits.
    Step0ThinDrop,
}

/// Configuration for [`EntityStoreModel`].
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EntityConfig {
    /// Underlying `AutoModel` configuration (`task`, `mode`, `n_folds`, `seed`, etc.).
    pub auto_cfg: AutoConfig,
    /// `AdditiveOnly` or `Step0ThinDrop` (default: `Step0ThinDrop`).
    pub mode: EntityStoreMode,
    /// Explicit entity column indices in `x_tr`. When empty, auto-selects categorical columns
    /// with training cardinality `> min_entity_cardinality`.
    pub entity_cols: Vec<usize>,
    /// Cardinality threshold for automatic entity column detection (default: `16`).
    pub min_entity_cardinality: usize,
    /// Optional numeric covariate column indices used as linear shift-factor basis
    /// `[1, z_1, ..., z_m]` (`m <= 7`, regression only). Empty uses scalar `(G_e, H_e, n_e)`.
    pub basis_cols: Vec<usize>,
    /// Optional Huber residual clipping multiplier in robust MAD-sigma units for regression
    /// (default: `Some(4.0)`). Protects few-shot windows against extreme target spikes.
    pub huber_clip_mult: Option<f64>,
    /// Store dropout probability in the augmented view (`Step0ThinDrop`, default: `0.20`).
    pub dropout_prob: f64,
    /// Simulated few-shot support sizes for cold-start thinning (default: `[1, 3, 10, 24]`).
    pub thin_counts: Vec<usize>,
    /// Sample weight for the augmented view vs `1.0 - aug_weight` clean view (default: `0.35`).
    pub aug_weight: f64,
}

impl EntityConfig {
    pub fn new(auto_cfg: AutoConfig) -> Self {
        Self {
            auto_cfg,
            mode: EntityStoreMode::Step0ThinDrop,
            entity_cols: Vec::new(),
            min_entity_cardinality: 16,
            basis_cols: Vec::new(),
            huber_clip_mult: Some(4.0),
            dropout_prob: 0.20,
            thin_counts: vec![1, 3, 10, 24],
            aug_weight: 0.35,
        }
    }
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn logit(p: f64) -> f64 {
    let pc = p.clamp(1e-6, 1.0 - 1e-6);
    (pc / (1.0 - pc)).ln()
}

fn task_out_dim(task: Task) -> usize {
    match task {
        Task::Regression | Task::Binary => 1,
        Task::Multiclass { n_classes } => n_classes,
    }
}

fn solve_spd_dyn(a_in: &[f64], b_in: &[f64], p: usize) -> Vec<f64> {
    let mut l = vec![0.0f64; p * p];
    for i in 0..p {
        for j in 0..=i {
            let mut s = a_in[i * p + j];
            for k in 0..j {
                s -= l[i * p + k] * l[j * p + k];
            }
            if i == j {
                if s <= 1e-12 {
                    return vec![0.0; p];
                }
                l[i * p + j] = s.sqrt();
            } else {
                l[i * p + j] = s / l[j * p + j];
            }
        }
    }
    let mut y = vec![0.0f64; p];
    for i in 0..p {
        let mut s = b_in[i];
        for k in 0..i {
            s -= l[i * p + k] * y[k];
        }
        y[i] = s / l[i * p + i];
    }
    let mut x = vec![0.0f64; p];
    for i in (0..p).rev() {
        let mut s = y[i];
        for k in (i + 1)..p {
            s -= l[k * p + i] * x[k];
        }
        x[i] = s / l[i * p + i];
    }
    x
}

fn robust_mad_sigma(vals: &[f64]) -> f64 {
    let mut v: Vec<f64> = vals.iter().copied().filter(|x| x.is_finite()).collect();
    if v.len() < 4 {
        return 1.0;
    }
    v.sort_by(f64::total_cmp);
    let med = v[v.len() / 2];
    let mut dev: Vec<f64> = v.iter().map(|x| (x - med).abs()).collect();
    dev.sort_by(f64::total_cmp);
    let mad = dev[dev.len() / 2] * 1.4826;
    if mad > 1e-6 {
        mad
    } else {
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / v.len() as f64;
        var.sqrt().max(1e-3)
    }
}

/// Additive per-entity sufficient statistics for scalar Newton (`p = 1`, `dim >= 1`) or
/// regression shift-factor basis (`p > 1`, `dim = 1`).
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct EntityStat {
    /// For `p == 1`: `g[dim]` (Newton gradient sum) and `h[dim]` (Hessian sum).
    /// For `p > 1` (regression shift-factor): `g` stores `atr[p] = Phi^T r_clip`,
    /// `h` stores upper-triangle or full `ata[p * p] = Phi^T Phi`.
    g: Vec<f64>,
    h: Vec<f64>,
    n: usize,
}

impl EntityStat {
    fn new_scalar(dim: usize) -> Self {
        Self { g: vec![0.0; dim], h: vec![0.0; dim], n: 0 }
    }
    fn new_basis(p: usize) -> Self {
        Self { g: vec![0.0; p], h: vec![0.0; p * p], n: 0 }
    }
    fn add_scalar(&mut self, gi: &[f64], hi: &[f64]) {
        for d in 0..self.g.len() {
            self.g[d] += gi[d];
            self.h[d] += hi[d].max(1e-6);
        }
        self.n += 1;
    }
    fn add_basis(&mut self, phi: &[f64], r_clip: f64) {
        let p = phi.len();
        for a in 0..p {
            let pa = phi[a];
            self.g[a] += pa * r_clip;
            for b in a..p {
                self.h[a * p + b] += pa * phi[b];
            }
        }
        self.n += 1;
    }
    fn sub(&self, other: &Self) -> Self {
        let mut out = self.clone();
        for (a, b) in out.g.iter_mut().zip(&other.g) {
            *a -= *b;
        }
        for (a, b) in out.h.iter_mut().zip(&other.h) {
            *a -= *b;
        }
        out.n = out.n.saturating_sub(other.n);
        out
    }
    fn solve_basis_weights(&self, p: usize, lam0: f64, lam_slope: f64) -> Vec<f64> {
        if self.n == 0 {
            return vec![0.0; p];
        }
        let mut a = vec![0.0f64; p * p];
        for i in 0..p {
            for j in i..p {
                let v = self.h[i * p + j];
                a[i * p + j] = v;
                a[j * p + i] = v;
            }
        }
        a[0] += lam0;
        for i in 1..p {
            a[i * p + i] += lam_slope;
        }
        solve_spd_dyn(&a, &self.g, p)
    }
}

/// External key-value sufficient-statistic store for one entity column.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EntityColumnStore {
    stats: HashMap<i64, EntityStat>,
    #[cfg_attr(feature = "serde", serde(skip, default))]
    basis_weights: HashMap<i64, Vec<f64>>,
    lam0: f64,
    lam_slope: f64,
    dim: usize,
    basis_p: usize,
    is_logit: bool,
    huber_c: f64,
}

impl EntityColumnStore {
    fn slot_width(&self) -> usize {
        if self.basis_p > 1 {
            4 // [delta_lin, delta_0, log_n, shrink]
        } else if self.dim == 1 {
            3 // [delta_0, log_n, shrink]
        } else {
            self.dim + 2 // [delta[0..C], log_n, shrink_mean]
        }
    }

    fn rebuild_basis_cache(&mut self) {
        self.basis_weights.clear();
        if self.basis_p <= 1 {
            return;
        }
        for (&k, st) in &self.stats {
            self.basis_weights
                .insert(k, st.solve_basis_weights(self.basis_p, self.lam0, self.lam_slope));
        }
    }

    fn pack_scalar(&self, st: &EntityStat, out: &mut [f64]) {
        if st.n == 0 {
            out.fill(0.0);
            return;
        }
        let log_n = (1.0 + st.n as f64).ln();
        if self.dim == 1 {
            let hh = st.h[0].max(0.0);
            if hh <= 1e-9 {
                out.fill(0.0);
                return;
            }
            let mut delta = -st.g[0] / (hh + self.lam0);
            if self.is_logit {
                delta = delta.clamp(-4.0, 4.0);
            }
            out[0] = delta;
            out[1] = log_n;
            out[2] = hh / (hh + self.lam0);
        } else {
            let mut sh_sum = 0.0;
            for d in 0..self.dim {
                let hh = st.h[d].max(0.0);
                let mut delta = if hh > 1e-9 { -st.g[d] / (hh + self.lam0) } else { 0.0 };
                if self.is_logit {
                    delta = delta.clamp(-4.0, 4.0);
                }
                out[d] = delta;
                sh_sum += hh / (hh + self.lam0);
            }
            out[self.dim] = log_n;
            out[self.dim + 1] = sh_sum / self.dim as f64;
        }
    }

    fn eval_basis_stat(&self, st: &EntityStat, w: &[f64], phi: &[f64], out: &mut [f64]) {
        if st.n == 0 {
            out.fill(0.0);
            return;
        }
        let mut dlin = 0.0;
        for a in 0..self.basis_p {
            dlin += w[a] * phi[a];
        }
        let n_eff = st.h[0].max(0.0);
        let d0 = if n_eff > 1e-9 { st.g[0] / (n_eff + self.lam0) } else { 0.0 };
        out[0] = dlin;
        out[1] = d0;
        out[2] = (1.0 + st.n as f64).ln();
        out[3] = n_eff / (n_eff + self.lam0);
    }

    fn slot_infer(&self, key: i64, phi: Option<&[f64]>, out: &mut [f64]) {
        if key == i64::MIN {
            out.fill(0.0);
            return;
        }
        let Some(st) = self.stats.get(&key) else {
            out.fill(0.0);
            return;
        };
        if self.basis_p > 1 {
            let w = self.basis_weights.get(&key).map(Vec::as_slice);
            let fallback;
            let w_sl = match w {
                Some(s) => s,
                None => {
                    fallback = st.solve_basis_weights(self.basis_p, self.lam0, self.lam_slope);
                    &fallback
                }
            };
            self.eval_basis_stat(st, w_sl, phi.unwrap(), out);
        } else {
            self.pack_scalar(st, out);
        }
    }

    /// Number of stored entities in this column store.
    pub fn len(&self) -> usize {
        self.stats.len()
    }

    pub fn is_empty(&self) -> bool {
        self.stats.is_empty()
    }
}

/// Fitted Step-0 swappable entity sufficient-statistic model (`hyperbox::entity`).
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EntityStoreModel {
    #[cfg_attr(
        feature = "serde",
        serde(
            default = "crate::default_format_version",
            with = "crate::serde_util::format_version"
        )
    )]
    pub format_version: u32,
    task: Task,
    mode: EntityStoreMode,
    n_features: usize,
    entity_cols: Vec<usize>,
    cov_cols: Vec<usize>,
    /// Rank maps for low-cardinality non-entity categorical columns kept in `cov_cols`.
    low_card_maps: Vec<Option<HashMap<i64, f64>>>,
    /// Optional shift-factor basis columns and standardization `(mean, inv_sd)`.
    basis_cols: Vec<usize>,
    basis_mean: Vec<f64>,
    basis_inv_sd: Vec<f64>,
    f_cov: Option<AutoModel>,
    const_prior: Vec<f64>,
    f_cap: Option<AutoModel>,
    stores: Vec<EntityColumnStore>,
}

fn compute_margins_and_gh(
    y: &[f64],
    pred: &[f64],
    task: Task,
    huber_c: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = y.len();
    let dim = task_out_dim(task);
    let mut m = vec![0.0; n * dim];
    let mut g = vec![0.0; n * dim];
    let mut h = vec![0.0; n * dim];
    match task {
        Task::Regression => {
            for i in 0..n {
                m[i] = pred[i];
                let r = (y[i] - pred[i]).clamp(-huber_c, huber_c);
                g[i] = -r;
                h[i] = 1.0;
            }
        }
        Task::Binary => {
            for i in 0..n {
                let p = pred[i].clamp(1e-6, 1.0 - 1e-6);
                m[i] = logit(p);
                g[i] = p - y[i];
                h[i] = (p * (1.0 - p)).max(1e-4);
            }
        }
        Task::Multiclass { n_classes } => {
            for i in 0..n {
                let cls = (y[i].round() as usize).min(n_classes - 1);
                let mut mean_lp = 0.0;
                for c in 0..n_classes {
                    let p = pred[i * n_classes + c].clamp(1e-6, 1.0 - 1e-6);
                    let lp = p.ln();
                    m[i * n_classes + c] = lp;
                    mean_lp += lp;
                    g[i * n_classes + c] = p - if c == cls { 1.0 } else { 0.0 };
                    h[i * n_classes + c] = (p * (1.0 - p)).max(1e-4);
                }
                mean_lp /= n_classes as f64;
                for c in 0..n_classes {
                    m[i * n_classes + c] -= mean_lp;
                }
            }
        }
    }
    (m, g, h)
}

fn constant_prior_pred(y: &[f64], task: Task) -> Vec<f64> {
    let n = y.len();
    match task {
        Task::Regression => {
            let mu = y.iter().sum::<f64>() / n.max(1) as f64;
            vec![mu; n]
        }
        Task::Binary => {
            let p = (y.iter().sum::<f64>() / n.max(1) as f64).clamp(1e-5, 1.0 - 1e-5);
            vec![p; n]
        }
        Task::Multiclass { n_classes } => {
            let mut cnt = vec![1.0; n_classes];
            for &v in y {
                cnt[(v.round() as usize).min(n_classes - 1)] += 1.0;
            }
            let tot: f64 = cnt.iter().sum();
            let probs: Vec<f64> = cnt.into_iter().map(|c| c / tot).collect();
            let mut out = Vec::with_capacity(n * n_classes);
            for _ in 0..n {
                out.extend_from_slice(&probs);
            }
            out
        }
    }
}

fn build_row_folds(n: usize, opts: &AutoFitOptions<'_>, n_folds_cfg: usize, seed: u64) -> (Vec<usize>, usize) {
    if let Some(custom) = opts.folds {
        let nf = custom.len().max(2);
        let mut rf = vec![0usize; n];
        for (f, (_, va)) in custom.iter().enumerate() {
            for &i in va {
                if i < n {
                    rf[i] = f;
                }
            }
        }
        return (rf, nf);
    }
    let nf = n_folds_cfg.clamp(2, n.max(2));
    if let Some(grps) = opts.groups {
        let mut uniq: Vec<u64> = grps.to_vec();
        uniq.sort_unstable();
        uniq.dedup();
        let mut rng = Rng::new(seed ^ 0x243f_6a88_85a3_08d3);
        for i in (1..uniq.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            uniq.swap(i, j);
        }
        let gmap: HashMap<u64, usize> = uniq.into_iter().enumerate().map(|(k, g)| (g, k % nf)).collect();
        let rf = grps.iter().map(|g| gmap[g]).collect();
        return (rf, nf);
    }
    let mut perm: Vec<usize> = (0..n).collect();
    let mut rng = Rng::new(seed ^ 0x243f_6a88_85a3_08d3);
    for i in (1..n).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        perm.swap(i, j);
    }
    let mut rf = vec![0usize; n];
    for (pos, &ri) in perm.iter().enumerate() {
        rf[ri] = pos % nf;
    }
    (rf, nf)
}

fn eval_basis_into(
    x: &[Vec<f64>],
    basis_cols: &[usize],
    basis_mean: &[f64],
    basis_inv_sd: &[f64],
    i: usize,
    out: &mut [f64],
) {
    out[0] = 1.0;
    for (b, &ci) in basis_cols.iter().enumerate() {
        let v = x[ci][i];
        out[1 + b] = if v.is_finite() {
            ((v - basis_mean[b]) * basis_inv_sd[b]).clamp(-6.0, 6.0)
        } else {
            0.0
        };
    }
}

fn fit_column_store_oof(
    entities: &[i64],
    g: &[f64],
    h: &[f64],
    y: &[f64],
    m_cov: &[f64],
    row_fold: &[usize],
    n_folds: usize,
    task: Task,
    huber_c: f64,
    basis_ctx: Option<(&[Vec<f64>], &[usize], &[f64], &[f64])>,
) -> (EntityColumnStore, Vec<HashMap<i64, EntityStat>>) {
    let n = entities.len();
    let dim = task_out_dim(task);
    let is_logit = !matches!(task, Task::Regression);

    if let Some((x_tr, bcols, bmean, binvsd)) = basis_ctx {
        let p = 1 + bcols.len();
        let mut full: HashMap<i64, EntityStat> = HashMap::new();
        let mut by_fold: Vec<HashMap<i64, EntityStat>> = (0..n_folds).map(|_| HashMap::new()).collect();
        let mut phi = vec![0.0; p];
        for i in 0..n {
            let key = entities[i];
            if key == i64::MIN {
                continue;
            }
            eval_basis_into(x_tr, bcols, bmean, binvsd, i, &mut phi);
            let r_clip = -g[i];
            full.entry(key).or_insert_with(|| EntityStat::new_basis(p)).add_basis(&phi, r_clip);
            by_fold[row_fold[i]]
                .entry(key)
                .or_insert_with(|| EntityStat::new_basis(p))
                .add_basis(&phi, r_clip);
        }
        let mut best_l0 = 10.0;
        let mut best_ls = 20.0;
        let mut best_mse = f64::INFINITY;
        for &l0 in &[2.0, 10.0, 30.0] {
            for &ls in &[5.0, 20.0, 80.0] {
                let mut wf: Vec<HashMap<i64, Vec<f64>>> = Vec::with_capacity(n_folds);
                for f in 0..n_folds {
                    let mut hm = HashMap::with_capacity(full.len());
                    for (&k, st_all) in &full {
                        let st_oof = if let Some(sf) = by_fold[f].get(&k) {
                            st_all.sub(sf)
                        } else {
                            st_all.clone()
                        };
                        hm.insert(k, st_oof.solve_basis_weights(p, l0, ls));
                    }
                    wf.push(hm);
                }
                let mut sq = 0.0;
                for i in 0..n {
                    let key = entities[i];
                    let pred = if key == i64::MIN {
                        0.0
                    } else if let Some(w) = wf[row_fold[i]].get(&key) {
                        eval_basis_into(x_tr, bcols, bmean, binvsd, i, &mut phi);
                        w.iter().zip(&phi).map(|(a, b)| a * b).sum()
                    } else {
                        0.0
                    };
                    let err = (y[i] - m_cov[i]) - pred;
                    sq += err * err;
                }
                if sq < best_mse {
                    best_mse = sq;
                    best_l0 = l0;
                    best_ls = ls;
                }
            }
        }
        let mut st = EntityColumnStore {
            stats: full,
            basis_weights: HashMap::new(),
            lam0: best_l0,
            lam_slope: best_ls,
            dim: 1,
            basis_p: p,
            is_logit: false,
            huber_c,
        };
        st.rebuild_basis_cache();
        return (st, by_fold);
    }

    // Scalar (or multiclass vector) Newton store
    let mut full: HashMap<i64, EntityStat> = HashMap::new();
    let mut by_fold: Vec<HashMap<i64, EntityStat>> = (0..n_folds).map(|_| HashMap::new()).collect();
    for i in 0..n {
        let key = entities[i];
        if key == i64::MIN {
            continue;
        }
        let gi = &g[i * dim..(i + 1) * dim];
        let hi = &h[i * dim..(i + 1) * dim];
        full.entry(key).or_insert_with(|| EntityStat::new_scalar(dim)).add_scalar(gi, hi);
        by_fold[row_fold[i]]
            .entry(key)
            .or_insert_with(|| EntityStat::new_scalar(dim))
            .add_scalar(gi, hi);
    }
    let grid = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 250.0];
    let mut best_lam = 10.0;
    let mut best_loss = f64::INFINITY;
    let mut logits_tmp = vec![0.0; dim];
    for &lam in &grid {
        let mut loss = 0.0;
        for i in 0..n {
            let key = entities[i];
            let st_oof = if key == i64::MIN {
                None
            } else {
                full.get(&key).map(|st_all| {
                    if let Some(sf) = by_fold[row_fold[i]].get(&key) {
                        st_all.sub(sf)
                    } else {
                        st_all.clone()
                    }
                })
            };
            match task {
                Task::Regression => {
                    let delta = st_oof
                        .as_ref()
                        .filter(|s| s.n > 0 && s.h[0] > 1e-9)
                        .map_or(0.0, |s| -s.g[0] / (s.h[0] + lam));
                    let err = y[i] - (m_cov[i] + delta);
                    loss += err * err;
                }
                Task::Binary => {
                    let delta = st_oof
                        .as_ref()
                        .filter(|s| s.n > 0 && s.h[0] > 1e-9)
                        .map_or(0.0, |s| (-s.g[0] / (s.h[0] + lam)).clamp(-4.0, 4.0));
                    let p = sigmoid(m_cov[i] + delta).clamp(1e-7, 1.0 - 1e-7);
                    loss += -(y[i] * p.ln() + (1.0 - y[i]) * (1.0 - p).ln());
                }
                Task::Multiclass { n_classes } => {
                    let mut mx = f64::NEG_INFINITY;
                    for c in 0..n_classes {
                        let delta = st_oof
                            .as_ref()
                            .filter(|s| s.n > 0 && s.h[c] > 1e-9)
                            .map_or(0.0, |s| (-s.g[c] / (s.h[c] + lam)).clamp(-4.0, 4.0));
                        let v = m_cov[i * n_classes + c] + delta;
                        logits_tmp[c] = v;
                        if v > mx {
                            mx = v;
                        }
                    }
                    let sum_e: f64 = logits_tmp.iter().map(|v| (v - mx).exp()).sum();
                    let cls = (y[i].round() as usize).min(n_classes - 1);
                    loss += -(logits_tmp[cls] - mx - sum_e.ln());
                }
            }
        }
        if loss < best_loss {
            best_loss = loss;
            best_lam = lam;
        }
    }
    let st = EntityColumnStore {
        stats: full,
        basis_weights: HashMap::new(),
        lam0: best_lam,
        lam_slope: best_lam,
        dim,
        basis_p: 1,
        is_logit,
        huber_c,
    };
    (st, by_fold)
}

impl EntityStoreModel {
    /// Fit a Step-0 swappable entity store model with default `AutoFitOptions`.
    pub fn fit(
        x_tr: &[Vec<f64>],
        is_cat: &[bool],
        y_tr: &[f64],
        cfg: &EntityConfig,
    ) -> Result<Self, VgbtError> {
        Self::fit_with(x_tr, is_cat, y_tr, AutoFitOptions::default(), cfg)
    }

    /// Fit a Step-0 swappable entity store model with custom folds or group splits.
    pub fn fit_with(
        x_tr: &[Vec<f64>],
        is_cat: &[bool],
        y_tr: &[f64],
        opts: AutoFitOptions<'_>,
        cfg: &EntityConfig,
    ) -> Result<Self, VgbtError> {
        let k = x_tr.len();
        if k == 0 {
            return Err(VgbtError::EmptyInput("x_tr must have at least 1 feature"));
        }
        if is_cat.len() != k {
            return Err(VgbtError::DimensionMismatch {
                context: "is_cat",
                expected: k,
                got: is_cat.len(),
            });
        }
        let n = y_tr.len();
        if n < 8 {
            return Err(VgbtError::InvalidInput("EntityStoreModel requires at least 8 rows".into()));
        }
        for col in x_tr {
            if col.len() != n {
                return Err(VgbtError::DimensionMismatch {
                    context: "x_tr column length",
                    expected: n,
                    got: col.len(),
                });
            }
        }
        if cfg.basis_cols.len() > MAX_BASIS_COLS {
            return Err(VgbtError::InvalidInput(format!(
                "basis_cols length {} exceeds maximum {MAX_BASIS_COLS}",
                cfg.basis_cols.len()
            )));
        }
        let task = cfg.auto_cfg.task;
        let dim = task_out_dim(task);
        let use_basis = task == Task::Regression && !cfg.basis_cols.is_empty();

        // Step 0: partition columns into external entity columns vs covariate columns.
        let ent_set: HashSet<usize> = if !cfg.entity_cols.is_empty() {
            for &ci in &cfg.entity_cols {
                if ci >= k {
                    return Err(VgbtError::InvalidInput(format!("entity_cols index {ci} >= {k}")));
                }
            }
            cfg.entity_cols.iter().copied().collect()
        } else {
            let mut s = HashSet::new();
            for (ci, col) in x_tr.iter().enumerate() {
                if is_cat[ci] {
                    let mut uniq: HashSet<i64> = HashSet::new();
                    for &v in col {
                        if v.is_finite() {
                            uniq.insert(v.round() as i64);
                        }
                    }
                    if uniq.len() > cfg.min_entity_cardinality {
                        s.insert(ci);
                    }
                }
            }
            s
        };
        let mut entity_cols: Vec<usize> = ent_set.iter().copied().collect();
        entity_cols.sort_unstable();
        let mut cov_cols = Vec::new();
        let mut is_cat_cov = Vec::new();
        let mut low_card_maps: Vec<Option<HashMap<i64, f64>>> = Vec::new();
        for ci in 0..k {
            if ent_set.contains(&ci) {
                continue;
            }
            cov_cols.push(ci);
            is_cat_cov.push(is_cat[ci]);
            if is_cat[ci] {
                let mut uniq: Vec<i64> = x_tr[ci]
                    .iter()
                    .filter(|v| v.is_finite())
                    .map(|v| v.round() as i64)
                    .collect();
                uniq.sort_unstable();
                uniq.dedup();
                let cmap: HashMap<i64, f64> =
                    uniq.into_iter().enumerate().map(|(r, id)| (id, r as f64)).collect();
                low_card_maps.push(Some(cmap));
            } else {
                low_card_maps.push(None);
            }
        }

        // Standardize optional shift-factor basis columns on training data.
        let mut basis_cols = Vec::new();
        let mut basis_mean = Vec::new();
        let mut basis_inv_sd = Vec::new();
        if use_basis {
            for &ci in &cfg.basis_cols {
                if ci >= k || is_cat[ci] {
                    return Err(VgbtError::InvalidInput(format!(
                        "basis_cols index {ci} must be a valid numeric column"
                    )));
                }
                let mut cnt = 0usize;
                let mut sum = 0.0;
                for &v in &x_tr[ci] {
                    if v.is_finite() {
                        sum += v;
                        cnt += 1;
                    }
                }
                let mean = if cnt > 0 { sum / cnt as f64 } else { 0.0 };
                let mut var = 0.0;
                for &v in &x_tr[ci] {
                    if v.is_finite() {
                        let d = v - mean;
                        var += d * d;
                    }
                }
                let sd = if cnt > 1 { (var / cnt as f64).sqrt() } else { 1.0 };
                basis_cols.push(ci);
                basis_mean.push(mean);
                basis_inv_sd.push(if sd > 1e-9 { 1.0 / sd } else { 1.0 });
            }
        }

        let encode_cov = |x_in: &[Vec<f64>]| -> Vec<Vec<f64>> {
            cov_cols
                .iter()
                .zip(&low_card_maps)
                .map(|(&ci, cmap_opt)| {
                    if let Some(cmap) = cmap_opt {
                        x_in[ci]
                            .iter()
                            .map(|&v| {
                                if v.is_finite() {
                                    cmap.get(&(v.round() as i64)).copied().unwrap_or(f64::NAN)
                                } else {
                                    f64::NAN
                                }
                            })
                            .collect()
                    } else {
                        x_in[ci].clone()
                    }
                })
                .collect()
        };

        let x_cov = encode_cov(x_tr);
        let ent_cols_raw: Vec<Vec<i64>> = entity_cols
            .iter()
            .map(|&ci| {
                x_tr[ci]
                    .iter()
                    .map(|&v| if v.is_finite() { v.round() as i64 } else { i64::MIN })
                    .collect()
            })
            .collect();

        // Build deterministic OOF fold indices (honoring caller folds/groups).
        let (row_fold, n_oof_folds) =
            build_row_folds(n, &opts, cfg.auto_cfg.n_folds, cfg.auto_cfg.seed);
        let mut fold_splits: Vec<(Vec<usize>, Vec<usize>)> = Vec::with_capacity(n_oof_folds);
        for f in 0..n_oof_folds {
            let mut tr = Vec::new();
            let mut va = Vec::new();
            for (i, &rf) in row_fold.iter().enumerate() {
                if rf == f {
                    va.push(i);
                } else {
                    tr.push(i);
                }
            }
            fold_splits.push((tr, va));
        }

        // Stage A: entity-blind covariate base F_cov(x_cov) using exact same OOF folds.
        let (f_cov, const_prior, pred_cov_oof) = if !x_cov.is_empty() {
            let mut cfg_cov = cfg.auto_cfg.clone();
            cfg_cov.mode = AutoMode::Fast;
            let opts_cov = AutoFitOptions {
                groups: opts.groups,
                folds: Some(&fold_splits),
                sample_weight: opts.sample_weight,
                ..Default::default()
            };
            let out = AutoModel::fit_with(&x_cov, &is_cat_cov, y_tr, opts_cov, &cfg_cov)?;
            (Some(out.model), Vec::new(), out.oof)
        } else {
            let cp = constant_prior_pred(y_tr, task);
            let first = cp[..dim].to_vec();
            (None, first, cp)
        };

        let huber_c = if task == Task::Regression {
            if let Some(mult) = cfg.huber_clip_mult {
                let res: Vec<f64> = y_tr.iter().zip(&pred_cov_oof).map(|(y, p)| y - p).collect();
                (mult * robust_mad_sigma(&res)).max(1e-3)
            } else {
                f64::INFINITY
            }
        } else {
            f64::INFINITY
        };

        let (m_cov_oof, g, h) = compute_margins_and_gh(y_tr, &pred_cov_oof, task, huber_c);

        let basis_ctx = if use_basis {
            Some((x_tr, basis_cols.as_slice(), basis_mean.as_slice(), basis_inv_sd.as_slice()))
        } else {
            None
        };
        let mut stores = Vec::with_capacity(entity_cols.len());
        let mut by_fold_all = Vec::with_capacity(entity_cols.len());
        for ec in &ent_cols_raw {
            let (st, bf) = fit_column_store_oof(
                ec,
                &g,
                &h,
                y_tr,
                &m_cov_oof,
                &row_fold,
                n_oof_folds,
                task,
                huber_c,
                basis_ctx,
            );
            stores.push(st);
            by_fold_all.push(bf);
        }

        if cfg.mode == EntityStoreMode::AdditiveOnly || stores.is_empty() {
            return Ok(Self {
                format_version: crate::ARTIFACT_FORMAT_VERSION,
                task,
                mode: cfg.mode,
                n_features: k,
                entity_cols,
                cov_cols,
                low_card_maps,
                basis_cols,
                basis_mean,
                basis_inv_sd,
                f_cov,
                const_prior,
                f_cap: None,
                stores,
            });
        }

        // Stage B: build strictly out-of-fold clean slot features + thinned/dropped augmented view.
        let slot_w = stores[0].slot_width();
        let total_u = stores.len() * slot_w;
        let mut u_clean: Vec<Vec<f64>> = vec![vec![0.0; n]; total_u];
        let mut tmp_slot = vec![0.0; slot_w];
        let mut phi = vec![0.0; 1 + basis_cols.len()];

        for (ei, st) in stores.iter().enumerate() {
            let ec = &ent_cols_raw[ei];
            let base_c = ei * slot_w;
            if st.basis_p > 1 {
                let mut wf: Vec<HashMap<i64, (EntityStat, Vec<f64>)>> = Vec::with_capacity(n_oof_folds);
                for f in 0..n_oof_folds {
                    let mut hm = HashMap::with_capacity(st.stats.len());
                    for (&key, st_all) in &st.stats {
                        let st_oof = if let Some(sf) = by_fold_all[ei][f].get(&key) {
                            st_all.sub(sf)
                        } else {
                            st_all.clone()
                        };
                        let w = st_oof.solve_basis_weights(st.basis_p, st.lam0, st.lam_slope);
                        hm.insert(key, (st_oof, w));
                    }
                    wf.push(hm);
                }
                for i in 0..n {
                    let key = ec[i];
                    if key != i64::MIN {
                        if let Some((st_oof, w)) = wf[row_fold[i]].get(&key) {
                            eval_basis_into(x_tr, &basis_cols, &basis_mean, &basis_inv_sd, i, &mut phi);
                            st.eval_basis_stat(st_oof, w, &phi, &mut tmp_slot);
                            for s in 0..slot_w {
                                u_clean[base_c + s][i] = tmp_slot[s];
                            }
                        }
                    }
                }
            } else {
                for i in 0..n {
                    let key = ec[i];
                    if key != i64::MIN {
                        if let Some(st_all) = st.stats.get(&key) {
                            let st_oof = if let Some(sf) = by_fold_all[ei][row_fold[i]].get(&key) {
                                st_all.sub(sf)
                            } else {
                                st_all.clone()
                            };
                            st.pack_scalar(&st_oof, &mut tmp_slot);
                            for s in 0..slot_w {
                                u_clean[base_c + s][i] = tmp_slot[s];
                            }
                        }
                    }
                }
            }
        }

        // Build 2-view training matrix: View 0 = clean OOF, View 1 = thinned/dropped OOF.
        // Validation splits evaluate strictly on clean View 0 rows!
        let n2 = 2 * n;
        let mut x_cap: Vec<Vec<f64>> = Vec::with_capacity(x_cov.len() + total_u);
        for col in &x_cov {
            let mut c2 = Vec::with_capacity(n2);
            c2.extend_from_slice(col);
            c2.extend_from_slice(col);
            x_cap.push(c2);
        }
        let mut u_aug: Vec<Vec<f64>> = u_clean
            .iter()
            .map(|c| {
                let mut v = Vec::with_capacity(n2);
                v.extend_from_slice(c);
                v.resize(n2, 0.0);
                v
            })
            .collect();

        let mut by_ent_rows: Vec<HashMap<i64, Vec<usize>>> = Vec::with_capacity(stores.len());
        for ec in &ent_cols_raw {
            let mut hm: HashMap<i64, Vec<usize>> = HashMap::new();
            for (i, &key) in ec.iter().enumerate() {
                if key != i64::MIN {
                    hm.entry(key).or_default().push(i);
                }
            }
            by_ent_rows.push(hm);
        }

        let mut rng = Rng::new(cfg.auto_cfg.seed ^ 0x517c_c1b7_2722_0a95);
        let k_choices: &[usize] = if cfg.thin_counts.is_empty() { &[1, 3, 10] } else { &cfg.thin_counts };
        let drop_p = cfg.dropout_prob.clamp(0.0, 0.9);
        let mut phi_r = vec![0.0; 1 + basis_cols.len()];

        for i in 0..n {
            if rng.uniform() < drop_p {
                continue; // store dropout -> 0.0
            }
            let my_fold = row_fold[i];
            for (ei, st) in stores.iter().enumerate() {
                let key = ent_cols_raw[ei][i];
                if key == i64::MIN {
                    continue;
                }
                let Some(rows_e) = by_ent_rows[ei].get(&key) else {
                    continue;
                };
                if rows_e.len() <= 1 {
                    continue;
                }
                let k_take = k_choices[(rng.next_u64() as usize) % k_choices.len()];
                let base_c = ei * slot_w;
                if st.basis_p > 1 {
                    let mut st_tmp = EntityStat::new_basis(st.basis_p);
                    let mut tries = 0usize;
                    while st_tmp.n < k_take && tries < k_take * 6 + 8 {
                        tries += 1;
                        let ri = rows_e[(rng.next_u64() as usize) % rows_e.len()];
                        if row_fold[ri] == my_fold {
                            continue;
                        }
                        eval_basis_into(x_tr, &basis_cols, &basis_mean, &basis_inv_sd, ri, &mut phi_r);
                        st_tmp.add_basis(&phi_r, -g[ri]);
                    }
                    if st_tmp.n > 0 {
                        let w = st_tmp.solve_basis_weights(st.basis_p, st.lam0, st.lam_slope);
                        eval_basis_into(x_tr, &basis_cols, &basis_mean, &basis_inv_sd, i, &mut phi);
                        st.eval_basis_stat(&st_tmp, &w, &phi, &mut tmp_slot);
                        for s in 0..slot_w {
                            u_aug[base_c + s][n + i] = tmp_slot[s];
                        }
                    }
                } else {
                    let mut st_tmp = EntityStat::new_scalar(dim);
                    let mut tries = 0usize;
                    while st_tmp.n < k_take && tries < k_take * 6 + 8 {
                        tries += 1;
                        let ri = rows_e[(rng.next_u64() as usize) % rows_e.len()];
                        if row_fold[ri] == my_fold {
                            continue;
                        }
                        st_tmp.add_scalar(&g[ri * dim..(ri + 1) * dim], &h[ri * dim..(ri + 1) * dim]);
                    }
                    if st_tmp.n > 0 {
                        st.pack_scalar(&st_tmp, &mut tmp_slot);
                        for s in 0..slot_w {
                            u_aug[base_c + s][n + i] = tmp_slot[s];
                        }
                    }
                }
            }
        }
        x_cap.extend(u_aug);

        let mut y_aug = Vec::with_capacity(n2);
        y_aug.extend_from_slice(y_tr);
        y_aug.extend_from_slice(y_tr);
        let aw = cfg.aug_weight.clamp(0.05, 0.95);
        let cw = 1.0 - aw;
        let mut w_aug = Vec::with_capacity(n2);
        if let Some(sw) = opts.sample_weight {
            for &wi in sw {
                w_aug.push(wi * cw);
            }
            for &wi in sw {
                w_aug.push(wi * aw);
            }
        } else {
            w_aug.resize(n, cw);
            w_aug.resize(n2, aw);
        }

        let mut cap_splits: Vec<(Vec<usize>, Vec<usize>)> = Vec::with_capacity(n_oof_folds);
        for f in 0..n_oof_folds {
            let mut tr = Vec::new();
            let mut va = Vec::new();
            for (i, &rf) in row_fold.iter().enumerate() {
                if rf == f {
                    va.push(i);
                } else {
                    tr.push(i);
                    tr.push(n + i);
                }
            }
            cap_splits.push((tr, va));
        }

        let mut is_cat_cap = is_cat_cov;
        is_cat_cap.resize(is_cat_cap.len() + total_u, false);
        let mut cfg_cap = cfg.auto_cfg.clone();
        cfg_cap.seed = cfg.auto_cfg.seed.wrapping_add(17);
        let groups_aug: Option<Vec<u64>> = opts.groups.map(|g| {
            let mut v = Vec::with_capacity(n2);
            v.extend_from_slice(g);
            v.extend_from_slice(g);
            v
        });
        let opts_cap = AutoFitOptions {
            groups: groups_aug.as_deref(),
            folds: Some(&cap_splits),
            sample_weight: Some(&w_aug),
            ..Default::default()
        };
        let f_cap = AutoModel::fit_with(&x_cap, &is_cat_cap, &y_aug, opts_cap, &cfg_cap)?.model;

        Ok(Self {
            format_version: crate::ARTIFACT_FORMAT_VERSION,
            task,
            mode: cfg.mode,
            n_features: k,
            entity_cols,
            cov_cols,
            low_card_maps,
            basis_cols,
            basis_mean,
            basis_inv_sd,
            f_cov,
            const_prior,
            f_cap: Some(f_cap),
            stores,
        })
    }

    fn encode_cov_infer(&self, x: &[Vec<f64>]) -> Vec<Vec<f64>> {
        self.cov_cols
            .iter()
            .zip(&self.low_card_maps)
            .map(|(&ci, cmap_opt)| {
                if let Some(cmap) = cmap_opt {
                    x[ci]
                        .iter()
                        .map(|&v| {
                            if v.is_finite() {
                                cmap.get(&(v.round() as i64)).copied().unwrap_or(f64::NAN)
                            } else {
                                f64::NAN
                            }
                        })
                        .collect()
                } else {
                    x[ci].clone()
                }
            })
            .collect()
    }

    fn predict_cov_raw(&self, x: &[Vec<f64>]) -> Result<Vec<f64>, VgbtError> {
        let n = x[0].len();
        if let Some(ref fc) = self.f_cov {
            let xc = self.encode_cov_infer(x);
            match self.task {
                Task::Multiclass { .. } => Ok(fc.predict_proba(&xc)?.0),
                _ => fc.predict(&xc),
            }
        } else {
            let mut out = Vec::with_capacity(n * self.const_prior.len());
            for _ in 0..n {
                out.extend_from_slice(&self.const_prior);
            }
            Ok(out)
        }
    }

    fn validate_x(&self, x: &[Vec<f64>]) -> Result<usize, VgbtError> {
        if x.len() != self.n_features {
            return Err(VgbtError::DimensionMismatch {
                context: "EntityStoreModel::x",
                expected: self.n_features,
                got: x.len(),
            });
        }
        let n = x[0].len();
        for col in x {
            if col.len() != n {
                return Err(VgbtError::DimensionMismatch {
                    context: "EntityStoreModel::x column length",
                    expected: n,
                    got: col.len(),
                });
            }
        }
        Ok(n)
    }

    /// Predict scalar targets (Regression), positive probabilities (Binary), or argmax class IDs (Multiclass).
    pub fn predict(&self, x: &[Vec<f64>]) -> Result<Vec<f64>, VgbtError> {
        let n = self.validate_x(x)?;
        if n == 0 {
            return Ok(Vec::new());
        }
        if let Some(ref f_cap) = self.f_cap {
            let x_cap = self.build_cap_input(x, n);
            return f_cap.predict(&x_cap);
        }
        let p_cov = self.predict_cov_raw(x)?;
        Ok(self.apply_additive_store(x, &p_cov, n, false))
    }

    /// Predict class probability distributions (`Binary` -> 2 cols or `Multiclass` -> C cols).
    pub fn predict_proba(&self, x: &[Vec<f64>]) -> Result<(Vec<f64>, usize), VgbtError> {
        let n = self.validate_x(x)?;
        let n_classes = match self.task {
            Task::Binary => 2,
            Task::Multiclass { n_classes } => n_classes,
            Task::Regression => {
                return Err(VgbtError::InvalidInput(
                    "predict_proba is only valid for Binary or Multiclass tasks".into(),
                ));
            }
        };
        if n == 0 {
            return Ok((Vec::new(), n_classes));
        }
        if let Some(ref f_cap) = self.f_cap {
            let x_cap = self.build_cap_input(x, n);
            return f_cap.predict_proba(&x_cap);
        }
        let p_cov = self.predict_cov_raw(x)?;
        let probs = self.apply_additive_store(x, &p_cov, n, true);
        Ok((probs, n_classes))
    }

    fn build_cap_input(&self, x: &[Vec<f64>], n: usize) -> Vec<Vec<f64>> {
        let mut x_cap = self.encode_cov_infer(x);
        let mut phi = vec![0.0; 1 + self.basis_cols.len()];
        for (ei, &ci) in self.entity_cols.iter().enumerate() {
            let st = &self.stores[ei];
            let sw = st.slot_width();
            let mut u_cols = vec![vec![0.0; n]; sw];
            let mut tmp = vec![0.0; sw];
            for i in 0..n {
                let v = x[ci][i];
                let key = if v.is_finite() { v.round() as i64 } else { i64::MIN };
                let phi_opt = if st.basis_p > 1 {
                    eval_basis_into(x, &self.basis_cols, &self.basis_mean, &self.basis_inv_sd, i, &mut phi);
                    Some(phi.as_slice())
                } else {
                    None
                };
                st.slot_infer(key, phi_opt, &mut tmp);
                for s in 0..sw {
                    u_cols[s][i] = tmp[s];
                }
            }
            x_cap.extend(u_cols);
        }
        x_cap
    }

    fn apply_additive_store(&self, x: &[Vec<f64>], p_cov: &[f64], n: usize, want_proba: bool) -> Vec<f64> {
        let m_ent = self.stores.len().max(1) as f64;
        let mut phi = vec![0.0; 1 + self.basis_cols.len()];
        match self.task {
            Task::Regression => {
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let mut delta_sum = 0.0;
                    for (ei, &ci) in self.entity_cols.iter().enumerate() {
                        let st = &self.stores[ei];
                        let v = x[ci][i];
                        let key = if v.is_finite() { v.round() as i64 } else { i64::MIN };
                        let mut tmp = vec![0.0; st.slot_width()];
                        let phi_opt = if st.basis_p > 1 {
                            eval_basis_into(x, &self.basis_cols, &self.basis_mean, &self.basis_inv_sd, i, &mut phi);
                            Some(phi.as_slice())
                        } else {
                            None
                        };
                        st.slot_infer(key, phi_opt, &mut tmp);
                        delta_sum += tmp[0];
                    }
                    out.push(p_cov[i] + delta_sum / m_ent);
                }
                out
            }
            Task::Binary => {
                let mut out = Vec::with_capacity(if want_proba { 2 * n } else { n });
                for i in 0..n {
                    let mut delta_sum = 0.0;
                    for (ei, &ci) in self.entity_cols.iter().enumerate() {
                        let st = &self.stores[ei];
                        let v = x[ci][i];
                        let key = if v.is_finite() { v.round() as i64 } else { i64::MIN };
                        let mut tmp = [0.0; 3];
                        st.slot_infer(key, None, &mut tmp);
                        delta_sum += tmp[0];
                    }
                    let p = sigmoid(logit(p_cov[i]) + delta_sum / m_ent);
                    if want_proba {
                        out.push(1.0 - p);
                        out.push(p);
                    } else {
                        out.push(p);
                    }
                }
                out
            }
            Task::Multiclass { n_classes } => {
                let mut out = Vec::with_capacity(if want_proba { n * n_classes } else { n });
                let mut logits = vec![0.0; n_classes];
                let mut tmp = vec![0.0; n_classes + 2];
                for i in 0..n {
                    for c in 0..n_classes {
                        logits[c] = p_cov[i * n_classes + c].clamp(1e-6, 1.0 - 1e-6).ln();
                    }
                    for (ei, &ci) in self.entity_cols.iter().enumerate() {
                        let st = &self.stores[ei];
                        let v = x[ci][i];
                        let key = if v.is_finite() { v.round() as i64 } else { i64::MIN };
                        st.slot_infer(key, None, &mut tmp);
                        for c in 0..n_classes {
                            logits[c] += tmp[c] / m_ent;
                        }
                    }
                    let mx = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let sum_e: f64 = logits.iter().map(|v| (v - mx).exp()).sum();
                    if want_proba {
                        for c in 0..n_classes {
                            out.push((logits[c] - mx).exp() / sum_e);
                        }
                    } else {
                        let best_c = logits
                            .iter()
                            .enumerate()
                            .max_by(|a, b| a.1.total_cmp(b.1))
                            .map_or(0, |(c, _)| c);
                        out.push(best_c as f64);
                    }
                }
                out
            }
        }
    }

    /// Zero-retrain `O(k)` cold-start insertion or exponentially decayed drift update from labeled
    /// support rows `(x_sup, y_sup)`.
    ///
    /// For each entity present in `x_sup`, replaces its stored sufficient statistics with
    /// `decay_old * old_stats + new_stats` (`decay_old = 0.0` overwrites/inserts cleanly;
    /// `decay_old in (0.0, 1.0)` blends historical stats with recent post-drift observations).
    pub fn update_entities(
        &mut self,
        x_sup: &[Vec<f64>],
        y_sup: &[f64],
        decay_old: f64,
    ) -> Result<(), VgbtError> {
        let n = self.validate_x(x_sup)?;
        if y_sup.len() != n {
            return Err(VgbtError::DimensionMismatch {
                context: "update_entities::y_sup",
                expected: n,
                got: y_sup.len(),
            });
        }
        if n == 0 || self.stores.is_empty() {
            return Ok(());
        }
        let decay = decay_old.clamp(0.0, 1.0);
        let p_cov = self.predict_cov_raw(x_sup)?;
        let huber_c = self.stores[0].huber_c;
        let dim = task_out_dim(self.task);
        let (_, g, h) = compute_margins_and_gh(y_sup, &p_cov, self.task, huber_c);
        let mut phi = vec![0.0; 1 + self.basis_cols.len()];

        for (ei, &ci) in self.entity_cols.iter().enumerate() {
            let st = &mut self.stores[ei];
            let mut sup: BTreeMap<i64, EntityStat> = BTreeMap::new();
            for i in 0..n {
                let v = x_sup[ci][i];
                if !v.is_finite() {
                    continue;
                }
                let key = v.round() as i64;
                if st.basis_p > 1 {
                    eval_basis_into(x_sup, &self.basis_cols, &self.basis_mean, &self.basis_inv_sd, i, &mut phi);
                    sup.entry(key)
                        .or_insert_with(|| EntityStat::new_basis(st.basis_p))
                        .add_basis(&phi, -g[i]);
                } else {
                    sup.entry(key)
                        .or_insert_with(|| EntityStat::new_scalar(dim))
                        .add_scalar(&g[i * dim..(i + 1) * dim], &h[i * dim..(i + 1) * dim]);
                }
            }
            for (key, new_s) in sup {
                if decay > 0.0 {
                    if let Some(old_s) = st.stats.get(&key) {
                        let mut comb = new_s.clone();
                        for (a, b) in comb.g.iter_mut().zip(&old_s.g) {
                            *a += decay * *b;
                        }
                        for (a, b) in comb.h.iter_mut().zip(&old_s.h) {
                            *a += decay * *b;
                        }
                        comb.n = ((old_s.n as f64) * decay).round() as usize + new_s.n;
                        st.stats.insert(key, comb);
                        continue;
                    }
                }
                st.stats.insert(key, new_s);
            }
            st.rebuild_basis_cache();
        }
        Ok(())
    }

    /// `O(1)` exact eviction of one entity from the external store for `entity_col_idx`
    /// (index in `x_tr`). Returns `true` if the entity was present.
    pub fn remove_entity(&mut self, entity_col_idx: usize, entity_id: i64) -> bool {
        let Some(pos) = self.entity_cols.iter().position(|&c| c == entity_col_idx) else {
            return false;
        };
        self.stores[pos].basis_weights.remove(&entity_id);
        self.stores[pos].stats.remove(&entity_id).is_some()
    }

    /// `O(1)` eviction of all stored entity statistics (resets all entities to unseen `k = 0`).
    pub fn clear_store(&mut self) {
        for st in &mut self.stores {
            st.stats.clear();
            st.basis_weights.clear();
        }
    }

    /// Training and inference mode (`AdditiveOnly` or `Step0ThinDrop`).
    pub fn mode(&self) -> EntityStoreMode {
        self.mode
    }

    /// Column indices separated into the external entity store.
    pub fn entity_cols(&self) -> &[usize] {
        &self.entity_cols
    }

    /// Number of stored entities per entity column.
    pub fn n_stored_entities(&self) -> Vec<usize> {
        self.stores.iter().map(EntityColumnStore::len).collect()
    }

    /// Rebuild internal predict-only caches (`AutoModel` compiled flat tables, active feature
    /// masks, and shift-factor basis weights) in place after raw `serde::Deserialize` (e.g.
    /// `bincode`). [`EntityStoreModel::from_json`] calls this automatically.
    pub fn compile(&mut self) {
        if let Some(ref mut fc) = self.f_cov {
            fc.compile();
        }
        if let Some(ref mut fcap) = self.f_cap {
            fcap.compile();
        }
        for st in &mut self.stores {
            st.rebuild_basis_cache();
        }
    }

    #[cfg(feature = "serde")]
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }

    #[cfg(feature = "serde")]
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        let mut m: Self = serde_json::from_str(json)?;
        m.compile();
        Ok(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary_log_loss;

    fn randn(rng: &mut Rng) -> f64 {
        let u1 = rng.uniform().max(1e-12);
        let u2 = rng.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    fn rmse(y: &[f64], p: &[f64]) -> f64 {
        (y.iter().zip(p).map(|(a, b)| (a - b) * (a - b)).sum::<f64>() / y.len().max(1) as f64).sqrt()
    }

    #[test]
    fn entity_store_shift_factor_cold_start_drift_and_eviction() {
        let mut rng = Rng::new(20261211);
        let n_warm = 60usize;
        let n_cold = 20usize;
        let n_tot = n_warm + n_cold;
        // Each entity has intercept a0 and shift-factor slope a1 on x0!
        let a0: Vec<f64> = (0..n_tot).map(|_| randn(&mut rng) * 1.5).collect();
        let a1: Vec<f64> = (0..n_tot).map(|_| randn(&mut rng) * 2.5).collect();

        let mut make_data = |ents: &[usize], per_ent: usize, shift_b: f64| -> (Vec<Vec<f64>>, Vec<f64>) {
            let n = ents.len() * per_ent;
            let mut x = vec![vec![0.0; n]; 4]; // 3 numeric + 1 entity col
            let mut y = vec![0.0; n];
            let mut idx = 0;
            for &e in ents {
                for _ in 0..per_ent {
                    let x0 = randn(&mut rng);
                    let x1 = randn(&mut rng);
                    let x2 = randn(&mut rng);
                    x[0][idx] = x0;
                    x[1][idx] = x1;
                    x[2][idx] = x2;
                    x[3][idx] = e as f64;
                    y[idx] = 0.8 * x1 * x1 - 0.6 * x2 + (a0[e] + shift_b) + a1[e] * x0 + 0.3 * randn(&mut rng);
                    idx += 1;
                }
            }
            (x, y)
        };
        let warm_ids: Vec<usize> = (0..n_warm).collect();
        let cold_ids: Vec<usize> = (n_warm..n_tot).collect();
        let (x_tr, y_tr) = make_data(&warm_ids, 25, 0.0);
        let (x_sup_cold, y_sup_cold) = make_data(&cold_ids, 12, 0.0);
        let (x_te_cold, y_te_cold) = make_data(&cold_ids, 15, 0.0);
        let (x_sup_drift, y_sup_drift) = make_data(&warm_ids, 10, 3.0);
        let (x_te_drift, y_te_drift) = make_data(&warm_ids, 10, 3.0);

        let is_cat = [false, false, false, true];
        let mut cfg = EntityConfig::new(AutoConfig::regression(AutoMode::Fast));
        cfg.entity_cols = vec![3];
        cfg.basis_cols = vec![0];
        cfg.mode = EntityStoreMode::Step0ThinDrop;
        cfg.auto_cfg.n_folds = 4;

        let mut model = EntityStoreModel::fit(&x_tr, &is_cat, &y_tr, &cfg).unwrap();
        assert_eq!(model.entity_cols(), &[3]);
        assert_eq!(model.n_stored_entities(), vec![n_warm]);

        // Cold-start before insert vs after O(k) zero-retrain insert
        let r_cold_before = rmse(&y_te_cold, &model.predict(&x_te_cold).unwrap());
        model.update_entities(&x_sup_cold, &y_sup_cold, 0.0).unwrap();
        let r_cold_after = rmse(&y_te_cold, &model.predict(&x_te_cold).unwrap());
        assert!(
            r_cold_after < r_cold_before * 0.45,
            "O(k) shift-factor insert must slash cold-start RMSE: {r_cold_after:.3} vs {r_cold_before:.3}"
        );

        // Warm drift update (zero retrain, decay_old = 0.0)
        let r_drift_before = rmse(&y_te_drift, &model.predict(&x_te_drift).unwrap());
        model.update_entities(&x_sup_drift, &y_sup_drift, 0.0).unwrap();
        let r_drift_after = rmse(&y_te_drift, &model.predict(&x_te_drift).unwrap());
        assert!(
            r_drift_after < r_drift_before * 0.40,
            "O(k) drift update must slash drifted warm RMSE: {r_drift_after:.3} vs {r_drift_before:.3}"
        );

        // O(1) exact eviction: removing cold entity returns exact unseen (k=0) prediction
        let p_evict_target = {
            let mut m2 = model.clone();
            assert!(m2.remove_entity(3, n_warm as i64));
            assert!(!m2.remove_entity(3, n_warm as i64));
            m2.predict(&x_te_cold).unwrap()[0]
        };
        let mut x_unseen = x_te_cold.clone();
        x_unseen[3][0] = 999_999.0;
        let p_unseen = model.predict(&x_unseen).unwrap()[0];
        assert!(
            (p_evict_target - p_unseen).abs() < 1e-12,
            "evicted entity must match unseen entity bit-for-bit: {p_evict_target} vs {p_unseen}"
        );

        #[cfg(feature = "serde")]
        {
            let json = model.to_json().unwrap();
            let loaded = EntityStoreModel::from_json(&json).unwrap();
            let p1 = model.predict(&x_te_cold).unwrap();
            let p2 = loaded.predict(&x_te_cold).unwrap();
            for (a, b) in p1.iter().zip(&p2) {
                assert!((a - b).abs() < 1e-10, "serde mismatch: {a} vs {b}");
            }
        }
    }

    #[test]
    fn entity_store_binary_cold_start_and_additive_mode() {
        let mut rng = Rng::new(777);
        let n_warm = 50usize;
        let n_cold = 20usize;
        let eff: Vec<f64> = (0..(n_warm + n_cold)).map(|_| randn(&mut rng) * 1.8).collect();
        let mut make_bin = |ents: &[usize], per: usize| -> (Vec<Vec<f64>>, Vec<f64>) {
            let n = ents.len() * per;
            let mut x = vec![vec![0.0; n]; 3];
            let mut y = vec![0.0; n];
            let mut i = 0;
            for &e in ents {
                for _ in 0..per {
                    let x0 = randn(&mut rng);
                    let x1 = randn(&mut rng);
                    x[0][i] = x0;
                    x[1][i] = x1;
                    x[2][i] = e as f64;
                    let p = sigmoid(0.7 * x0 - 0.5 * x1 + eff[e]);
                    y[i] = if rng.uniform() < p { 1.0 } else { 0.0 };
                    i += 1;
                }
            }
            (x, y)
        };
        let warm: Vec<usize> = (0..n_warm).collect();
        let cold: Vec<usize> = (n_warm..(n_warm + n_cold)).collect();
        let (x_tr, y_tr) = make_bin(&warm, 20);
        let (x_sup, y_sup) = make_bin(&cold, 10);
        let (x_te, y_te) = make_bin(&cold, 15);
        let is_cat = [false, false, true];

        for mode in [EntityStoreMode::AdditiveOnly, EntityStoreMode::Step0ThinDrop] {
            let mut cfg = EntityConfig::new(AutoConfig::binary(AutoMode::Fast));
            cfg.mode = mode;
            cfg.auto_cfg.n_folds = 4;
            let mut m = EntityStoreModel::fit(&x_tr, &is_cat, &y_tr, &cfg).unwrap();
            let ll0 = binary_log_loss(&y_te, &m.predict(&x_te).unwrap());
            m.update_entities(&x_sup, &y_sup, 0.0).unwrap();
            let ll10 = binary_log_loss(&y_te, &m.predict(&x_te).unwrap());
            assert!(
                ll10 < ll0 * 0.90,
                "binary mode {:?} must improve cold-start logloss: {ll10:.4} vs {ll0:.4}",
                mode
            );
            let (probs, nc) = m.predict_proba(&x_te).unwrap();
            assert_eq!(nc, 2);
            assert_eq!(probs.len(), 2 * y_te.len());
        }
    }

    #[test]
    fn entity_store_multiclass_cold_start_and_clear() {
        let mut rng = Rng::new(20261212);
        let n_classes = 3usize;
        let n_warm = 45usize;
        let n_cold = 18usize;
        let n_tot = n_warm + n_cold;
        let pref: Vec<usize> = (0..n_tot).map(|e| e % n_classes).collect();
        let mut make_mc = |ents: &[usize], per: usize| -> (Vec<Vec<f64>>, Vec<f64>) {
            let n = ents.len() * per;
            let mut x = vec![vec![0.0; n]; 3];
            let mut y = vec![0.0; n];
            let mut i = 0;
            for &e in ents {
                for _ in 0..per {
                    let x0 = randn(&mut rng);
                    let x1 = randn(&mut rng);
                    x[0][i] = x0;
                    x[1][i] = x1;
                    x[2][i] = e as f64;
                    let mut logits = [0.6 * x0, -0.5 * x1, 0.4 * (x1 - x0)];
                    logits[pref[e]] += 2.2;
                    let mx = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let exps: Vec<f64> = logits.iter().map(|v| (v - mx).exp()).collect();
                    let s: f64 = exps.iter().sum();
                    let u = rng.uniform() * s;
                    let mut acc = 0.0;
                    let mut cls = 0usize;
                    for (c, &ev) in exps.iter().enumerate() {
                        acc += ev;
                        if u <= acc {
                            cls = c;
                            break;
                        }
                    }
                    y[i] = cls as f64;
                    i += 1;
                }
            }
            (x, y)
        };
        let warm: Vec<usize> = (0..n_warm).collect();
        let cold: Vec<usize> = (n_warm..n_tot).collect();
        let (x_tr, y_tr) = make_mc(&warm, 20);
        let (x_sup, y_sup) = make_mc(&cold, 12);
        let (x_te, y_te) = make_mc(&cold, 15);
        let is_cat = [false, false, true];

        for mode in [EntityStoreMode::AdditiveOnly, EntityStoreMode::Step0ThinDrop] {
            let mut cfg = EntityConfig::new(AutoConfig::multiclass(n_classes, AutoMode::Fast));
            cfg.mode = mode;
            cfg.auto_cfg.n_folds = 4;
            let mut m = EntityStoreModel::fit(&x_tr, &is_cat, &y_tr, &cfg).unwrap();
            let (p0, nc0) = m.predict_proba(&x_te).unwrap();
            assert_eq!(nc0, n_classes);
            let ll0 = crate::multiclass_log_loss(&y_te, &p0, n_classes);

            m.update_entities(&x_sup, &y_sup, 0.0).unwrap();
            let (p1, _) = m.predict_proba(&x_te).unwrap();
            let ll1 = crate::multiclass_log_loss(&y_te, &p1, n_classes);
            assert!(
                ll1 < ll0 * 0.80,
                "multiclass mode {:?} must improve cold-start logloss: {ll1:.4} vs {ll0:.4}",
                mode
            );
            let cls_preds = m.predict(&x_te).unwrap();
            assert_eq!(cls_preds.len(), y_te.len());
            for &c in &cls_preds {
                assert!(c == 0.0 || c == 1.0 || c == 2.0);
            }

            m.clear_store();
            assert_eq!(m.n_stored_entities(), vec![0]);
            let (p_clr, _) = m.predict_proba(&x_te).unwrap();
            for (a, b) in p0.iter().zip(&p_clr) {
                assert!(
                    (a - b).abs() < 1e-12,
                    "clear_store must restore exact unseen k=0 probs: {a} vs {b}"
                );
            }
        }
    }
}
