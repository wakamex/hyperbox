//! Adaptive zero-HPO vector-leaf boosting (`hyperbox::auto`).
//!
//! Combines structural priors with shared-memory K-fold multi-family ensembles:
//! - Smooth global trend base models (`F_0`): n-scaled GCV/CV ridge (`RidgeModel`) and top-M
//!   univariate-screened 12-knot penalized additive spline (`SplineGamModel`) for regression,
//!   and score-screened L2 logistic/softmax ridge (`LogisticRidgeModel`, `SoftmaxRidgeModel`)
//!   for classification via `Model::fit_with` init margins (with no hard feature-count cliffs).
//! - Hardened linear leaves (`linear_safe = true`) paired with `PiecewiseLinear` and
//!   `ContinuousHinge` histogram-native split gains.
//! - Tail-focused asymmetric ordinal + Generalized Pareto tail extrapolation (`OrdinalGpd`)
//!   and scale-normalized log-link Tweedie chains for non-negative regression targets.
//! - Three modes ordered by speed/capacity: `AutoMode::Fast` (single chain), `AutoMode::Standard`
//!   (multi-family default: 5-6 reg / 4 bin / 4 mc chains), and `AutoMode::Best` (full portfolio:
//!   15-17 reg / 12 bin / 12 mc chains), blended via Option B residual-GPD stabilized simplex QP
//!   (regression) or Caruana greedy stacking (binary / logit-space multiclass + OOF temperature).

use rayon::prelude::*;
use std::collections::BTreeMap;
use std::time::Instant;

use crate::smooth::{
    LogisticRidgeModel, RidgeModel, SmoothOptions, SoftmaxRidgeModel, SplineGamModel,
    canonical_bits, pseudo_huber_val, weighted_huber_location, weighted_mad_sigma,
    weighted_pseudo_huber_loss,
};
use crate::{
    Binner, Config, FitOptions, Loss, Model, Rng, SplitGainMode, TailExtrapolatedModel,
    TargetBins, TreeType, VgbtError, binary_log_loss, multiclass_log_loss, roc_auc,
};

const ASYM_PROBS: [f64; 11] = [0.01, 0.03, 0.06, 0.12, 0.25, 0.50, 0.75, 0.88, 0.94, 0.97, 0.99];
const HIGH_CARD_OTE_THRESH: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Task {
    Regression,
    Binary,
    Multiclass { n_classes: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BinaryMetric {
    RocAuc,
    LogLoss,
}

/// Quality/speed preset for `hyperbox::auto`, ordered from fastest to heaviest.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AutoMode {
    /// Single fixed fast chain per fold for predictable speed (Ridge F0 + ContinuousHinge L2 for
    /// regression); for extreme heavy-tailed targets use `AutoMode::Standard`.
    Fast,
    /// Multi-family default portfolio per fold (5-6 reg / 4 bin / 4 mc chains) + OOF stacking.
    #[default]
    Standard,
    /// Full multi-family portfolio per fold (15-17 reg / 12 bin / 12 mc chains) + OOF stacking.
    Best,
}

/// Optional per-call data options for [`AutoModel::fit_with`] (kept out of serializable [`AutoConfig`]).
///
/// Notes:
/// - `groups` may be supplied together with custom `folds`: outer CV uses `folds`, while `groups`
///   controls inner group-blocked `F_0` (`RidgeModel`/`SplineGamModel`) lambda selection.
/// - Combining recency `sample_weight` with default random or grouped K-fold leaks future regimes
///   into earlier validation folds; pair recency weights with custom temporal `folds`.
/// - `F_0` models are always fitted strictly on each fold's training rows (never including the
///   validation holdout). When `sample_weight` is supplied, training gradients, validation early
///   stopping, pooled prefix truncation, and OOF stacking all respect `sample_weight`.
#[derive(Clone, Copy, Debug, Default)]
pub struct AutoFitOptions<'a> {
    pub groups: Option<&'a [u64]>,
    pub sample_weight: Option<&'a [f64]>,
    pub folds: Option<&'a [(Vec<usize>, Vec<usize>)]>,
    /// Optional caller-supplied base predictions (`n` elements, `Task::Regression` only).
    /// When set, `AutoModel` fits on `y - init` so `oof` and `predict` return the additive residual.
    pub init: Option<&'a [f64]>,
    /// Optional per-column mask (`true` = exclude from smooth `F_0` models, e.g. raw epoch timestamps).
    pub skip_smooth_cols: Option<&'a [bool]>,
    /// Optional per-fold values for the last `e` numeric columns of `x`, one `(train_cols, val_cols)`
    /// pair per custom fold (requires `folds`). Inside fold `fi`, column `k - e + c` takes
    /// `train_cols[c]` (`tr_idx.len()` values) on training rows and `val_cols[c]` (`va_idx.len()` values)
    /// on validation rows; `predict` (and any full refit) uses the columns in `x`. Use it for stacked
    /// features computed out of fold, so a fold never sees values fitted on its own validation rows.
    pub fold_cols: Option<&'a [(Vec<Vec<f64>>, Vec<Vec<f64>>)]>,
    /// Optional per-fold base predictions `(init_tr, init_va)`, one pair per custom fold (requires
    /// `folds` and `init`, `Task::Regression` only). Fold `fi` fits on `y - init_tr` and is scored
    /// against `y - init_va`, so `oof` holds residuals of the per-fold base; any full refit uses
    /// `y - init`, and `predict` returns the residual to add to the caller's full-model base.
    pub fold_init: Option<&'a [(Vec<f64>, Vec<f64>)]>,
}

/// Training cells (`rows * columns`) held by concurrently fitted folds, about 6 GB of fold copies and histograms.
const MAX_FOLD_CELLS_IN_FLIGHT: usize = 160_000_000;

/// Folds to fit at once: all of them when they fit the memory budget, otherwise equal-sized batches.
fn folds_per_batch(n: usize, k: usize, n_folds: usize) -> usize {
    if k > 4096 {
        return 1;
    }
    let fit = (MAX_FOLD_CELLS_IN_FLIGHT / n.saturating_mul(k).max(1)).clamp(1, n_folds.max(1));
    n_folds.div_ceil(n_folds.div_ceil(fit).max(1)).max(1)
}

/// Map `f(index, item, batch_deadline)` over `items` in order, `per_batch` at a time.
/// Each batch gets an equal share of the time left, so late folds are not starved by early ones.
fn map_fold_batches<I: Send, T: Send>(
    items: impl IntoIterator<Item = I>,
    per_batch: usize,
    deadline: Option<Instant>,
    f: impl Fn(usize, I, Option<Instant>) -> T + Sync,
) -> Vec<T> {
    let items: Vec<(usize, I)> = items.into_iter().enumerate().collect();
    let n_batches = items.len().div_ceil(per_batch);
    let mut out = Vec::with_capacity(items.len());
    let mut rest = items.into_iter();
    for b in 0..n_batches {
        let batch: Vec<(usize, I)> = rest.by_ref().take(per_batch).collect();
        let batch_deadline = deadline.map(|dl| {
            let now = Instant::now();
            now + dl.saturating_duration_since(now) / (n_batches - b) as u32
        });
        out.par_extend(batch.into_par_iter().map(|(i, item)| f(i, item, batch_deadline)));
    }
    out
}

fn resolve_skip_smooth(skip: Option<&[bool]>, total_cols: usize) -> Option<Vec<bool>> {
    skip.map(|s| {
        let mut out = Vec::with_capacity(total_cols);
        out.extend_from_slice(&s[..s.len().min(total_cols)]);
        out.resize(total_cols, false);
        out
    })
}

/// Output of [`AutoModel::fit_with`], including an explicit OOF coverage mask for custom partial-coverage folds.
///
/// Uncovered rows (`oof_covered[i] == false`) hold `0.0` in `oof` (never `NaN`) and are excluded
/// from OOF stacking and `model.oof_error`.
pub struct AutoFitOutput {
    pub model: AutoModel,
    pub oof: Vec<f64>,
    pub oof_covered: Vec<bool>,
}

/// Regression training and OOF stacking objective for [`AutoConfig`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RegressionLoss {
    /// Squared error (L2) everywhere (with Ordinal+GPD and Tweedie specialists in Standard/Best).
    L2,
    /// Smooth Pseudo-Huber loss through `F_0` (Huber-IRLS ridge), trees, early stopping, and OOF
    /// stacking. `delta = None` scales automatically as `1.5 * 1.4826 * MAD(y)`.
    PseudoHuber { delta: Option<f64> },
    /// Hands-off default: preserves standard L2 / Tweedie / Ordinal+GPD on thin-tailed, high-SNR,
    /// and non-negative tables, and activates Pseudo-Huber + signal-adaptive low-SNR regularization
    /// on signed low-SNR / heavy-tailed panels.
    #[default]
    Auto,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
enum F0Kind {
    None,
    Gam,
    Ridge,
    HuberRidge,
    LogisticRidge,
    SoftmaxRidge,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AutoConfig {
    pub task: Task,
    pub mode: AutoMode,
    pub n_folds: usize,
    pub binary_metric: BinaryMetric,
    pub ensemble_steps: usize,
    pub seed: u64,
    /// Optional post-fit cost-aware chain pruning tolerance (relative OOF error rise budget,
    /// anchored to at most 1.5% of lift over the trivial null predictor). Enabled by default
    /// only in `AutoMode::Standard` (`Some(0.001)`); `None` in `AutoMode::Fast` and `AutoMode::Best`.
    #[cfg_attr(feature = "serde", serde(default))]
    pub prune_oof_rel_tol: Option<f64>,
    /// Regression objective (`Auto` by default; `L2` or `PseudoHuber { delta }` for explicit control).
    #[cfg_attr(feature = "serde", serde(default))]
    pub regression_loss: RegressionLoss,
    /// Optional wall-clock fit budget in seconds (checked between rounds and chains).
    #[cfg_attr(feature = "serde", serde(default))]
    pub time_limit: Option<f64>,
}

impl AutoConfig {
    fn default_prune_tol(mode: AutoMode) -> Option<f64> {
        match mode {
            AutoMode::Standard => Some(0.001),
            AutoMode::Fast | AutoMode::Best => None,
        }
    }

    pub fn regression(mode: AutoMode) -> Self {
        Self {
            task: Task::Regression,
            mode,
            n_folds: 8,
            binary_metric: BinaryMetric::RocAuc,
            ensemble_steps: 40,
            seed: 42,
            prune_oof_rel_tol: Self::default_prune_tol(mode),
            regression_loss: RegressionLoss::Auto,
            time_limit: None,
        }
    }
    pub fn binary(mode: AutoMode) -> Self {
        Self {
            task: Task::Binary,
            mode,
            n_folds: 8,
            binary_metric: BinaryMetric::RocAuc,
            ensemble_steps: 40,
            seed: 42,
            prune_oof_rel_tol: Self::default_prune_tol(mode),
            regression_loss: RegressionLoss::Auto,
            time_limit: None,
        }
    }
    pub fn multiclass(n_classes: usize, mode: AutoMode) -> Self {
        Self {
            task: Task::Multiclass { n_classes },
            mode,
            n_folds: 8,
            binary_metric: BinaryMetric::LogLoss,
            ensemble_steps: 40,
            seed: 42,
            prune_oof_rel_tol: Self::default_prune_tol(mode),
            regression_loss: RegressionLoss::Auto,
            time_limit: None,
        }
    }
}

/// Zero-cost Stage 0 structural summary derived strictly from `(X_tr, y_tr)`.
#[derive(Clone, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct DatasetProfile {
    pub n: usize,
    pub k: usize,
    pub n_num: usize,
    pub n_cat: usize,
    pub skewness: f64,
    pub excess_kurtosis: f64,
    pub tail_ratio: f64,
    pub two_sided_tail_ratio: f64,
    pub robust_sigma: f64,
    pub sd_over_rob: f64,
    pub gpd_xi: f64,
    pub f0_r2_oof: Option<f64>,
    pub frac_neg: f64,
    pub is_nonnegative: bool,
    pub is_heavy_tail: bool,
    pub base_min_leaf: usize,
    pub cs_wide: f64,
    pub cs_mid: f64,
    pub deep_leaves: usize,
}

impl DatasetProfile {
    pub fn from_data(n: usize, k: usize, is_cat: &[bool], y: &[f64], task: Task) -> Self {
        let n_cat = is_cat.iter().filter(|&&c| c).count();
        let n_num = k.saturating_sub(n_cat);
        let (skewness, excess_kurtosis, tail_ratio, two_sided_tail_ratio, robust_sigma, sd_over_rob, gpd_xi) =
            if task == Task::Regression && y.len() >= 20 {
                let nf = y.len() as f64;
                let mean = y.iter().sum::<f64>() / nf;
                let mut m2 = 0.0;
                let mut m3 = 0.0;
                let mut m4 = 0.0;
                for &v in y {
                    let d = v - mean;
                    let d2 = d * d;
                    m2 += d2;
                    m3 += d2 * d;
                    m4 += d2 * d2;
                }
                m2 /= nf;
                m3 /= nf;
                m4 /= nf;
                let sd = m2.sqrt();
                let (sk, ek) = if sd > 1e-12 {
                    (m3 / (sd * sd * sd), m4 / (m2 * m2) - 3.0)
                } else {
                    (0.0, 0.0)
                };
                let mut ys = y.to_vec();
                ys.sort_by(f64::total_cmp);
                let q = |p: f64| ys[((ys.len() - 1) as f64 * p).round() as usize];
                let q01 = q(0.01);
                let q10 = q(0.10);
                let q50 = q(0.50);
                let q90 = q(0.90);
                let q99 = q(0.99);
                let tr_hi = (q99 - q50) / (q90 - q50).abs().max(1e-9);
                let tr_lo = (q50 - q01) / (q50 - q10).abs().max(1e-9);
                let tr2 = tr_hi.max(tr_lo);
                let rob_sig = weighted_mad_sigma(y, None);
                let sd_rob = if rob_sig > 1e-12 { sd / rob_sig } else { 1.0 };
                let xi_sh = if ys.len() >= 100 {
                    let k_fit = (ys.len() / 50).clamp(30, 500).min(ys.len() / 3);
                    let u0 = ys[ys.len() - k_fit - 1];
                    let exc: Vec<f64> = ys[ys.len() - k_fit..].iter().map(|&v| v - u0).collect();
                    if exc.iter().any(|&v| v > 1e-12) {
                        let (xi_raw, _) = fit_gpd_mle(&exc);
                        xi_raw.clamp(-0.5, 1.5) * (k_fit as f64 / (k_fit as f64 + 20.0))
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                (sk, ek, tr_hi, tr2, rob_sig, sd_rob, xi_sh)
            } else {
                let rob_sig = if task == Task::Regression { weighted_mad_sigma(y, None) } else { 1.0 };
                (0.0, 0.0, 1.0, 1.0, rob_sig, 1.0, 0.0)
            };

        let n_fin = y.iter().filter(|&&v| v.is_finite()).count();
        let n_neg = y.iter().filter(|&&v| v.is_finite() && v < 0.0).count();
        let frac_neg = if n_fin > 0 { n_neg as f64 / n_fin as f64 } else { 0.0 };
        let is_nonnegative = task == Task::Regression
            && !y.is_empty()
            && y.iter().all(|&v| v.is_finite() && v >= 0.0)
            && y.iter().any(|&v| v > 0.0);
        // Robust quantile + right-tail GPD heavy-tail trigger (immune to a single outlier).
        let is_heavy_tail = task == Task::Regression
            && n >= 500
            && gpd_xi > 0.30
            && tail_ratio > 2.5;

        let base_min_leaf = ((n as f64).sqrt() * 0.35).round().clamp(5.0, 20.0) as usize;
        let cs_wide = (4.5 / (k.max(1) as f64).sqrt()).clamp(0.22, 1.0);
        let cs_mid = (0.75 * cs_wide).max(0.18);
        let deep_leaves = (255.0 * (128.0 / (k.max(128) as f64)).sqrt())
            .round()
            .clamp(31.0, 255.0) as usize;

        Self {
            n,
            k,
            n_num,
            n_cat,
            skewness,
            excess_kurtosis,
            tail_ratio,
            two_sided_tail_ratio,
            robust_sigma,
            sd_over_rob,
            gpd_xi,
            f0_r2_oof: None,
            frac_neg,
            is_nonnegative,
            is_heavy_tail,
            base_min_leaf,
            cs_wide,
            cs_mid,
            deep_leaves,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum RegHead {
    L2,
    PseudoHuber { delta: f64, recenter_mean: bool },
    OrdinalGpd,
    /// Log-link Tweedie with variance power `power_tenths as f64 / 10.0` (e.g. `15` -> `1.5`).
    Tweedie(u8),
}

impl RegHead {
    fn family(self) -> &'static str {
        match self {
            RegHead::L2 => "l2",
            RegHead::PseudoHuber { .. } => "pseudo_huber",
            RegHead::OrdinalGpd => "ord_gpd",
            RegHead::Tweedie(_) => "tweedie",
        }
    }
}

/// Logged configuration and fitted round counts for one selected chain in [`AutoFitSummary`].
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ChainSummary {
    pub name: String,
    pub family: String,
    pub weight: f64,
    pub f0: String,
    pub loss: String,
    pub max_leaves: usize,
    pub max_depth: usize,
    pub lr: f64,
    pub lambda_l2: f64,
    pub min_child_weight: f64,
    pub min_data_in_leaf: usize,
    pub mean_rounds: f64,
    pub min_rounds: usize,
    pub max_rounds: usize,
    pub f0_mean_lam: Option<f64>,
}

/// Structured per-fit audit summary of chosen chains, rounds, penalties, and target diagnostics.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AutoFitSummary {
    pub mode: String,
    pub task: String,
    pub regression_loss: String,
    pub resolved_huber_delta: Option<f64>,
    pub n_train: usize,
    pub n_features: usize,
    pub n_folds: usize,
    pub weighted: bool,
    pub custom_folds: bool,
    pub f0_r2_oof: Option<f64>,
    pub sd_over_rob: f64,
    pub two_sided_tail_ratio: f64,
    pub oof_error: f64,
    #[cfg_attr(feature = "serde", serde(default))]
    pub oof_cal_slope: Option<f64>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub full_refit_discarded: bool,
    pub train_s: f64,
    pub total_trees: usize,
    pub total_nodes: usize,
    pub compiled_ram_bytes: usize,
    pub selected_chains: Vec<ChainSummary>,
}

#[derive(Clone, Debug)]
struct ChainSpec {
    name: &'static str,
    f0: F0Kind,
    cfg: Config,
    head: RegHead,
}

/// Fitted high-cardinality ordered target encoder (for binary categorical columns with card > 16),
/// pairing ordered smoothed target mean with `log1p(train_count)` frequency encoding.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct HighCardOteEncoder {
    prior_mean: f64,
    m_smooth: f64,
    /// `(col_idx, map[value_bits -> (smoothed_target_mean, log1p_count)])` for each encoded column.
    cols: Vec<(usize, BTreeMap<u64, (f64, f64)>)>,
}

impl HighCardOteEncoder {
    fn detect_high_card_mask(x: &[&[f64]], is_cat: &[bool]) -> Vec<bool> {
        let mut high_mask = vec![false; is_cat.len()];
        for (j, &cat) in is_cat.iter().enumerate() {
            if !cat {
                continue;
            }
            let mut uniq: Vec<u64> = x[j]
                .iter()
                .filter(|v| v.is_finite())
                .map(|&v| canonical_bits(v))
                .collect();
            uniq.sort_unstable();
            uniq.dedup();
            if uniq.len() > HIGH_CARD_OTE_THRESH {
                high_mask[j] = true;
            }
        }
        high_mask
    }

    fn fit_transform(
        x_tr: Vec<Vec<f64>>,
        x_va: Vec<Vec<f64>>,
        is_cat: &[bool],
        high_mask: &[bool],
        y_tr: &[f64],
        seed: u64,
    ) -> (Option<Self>, Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<bool>) {
        let n_tr = y_tr.len();
        let n_va = x_va.first().map_or(0, Vec::len);
        if !high_mask.iter().any(|&h| h) {
            return (None, x_tr, x_va, is_cat.to_vec());
        }

        let prior_mean = y_tr.iter().sum::<f64>() / n_tr.max(1) as f64;
        let m_smooth = 10.0;
        let n_perms = 4usize;

        let mut perms = Vec::with_capacity(n_perms);
        let mut st = seed ^ 0x9E37_79B9_7F4A_7C15;
        for _ in 0..n_perms {
            let mut p: Vec<usize> = (0..n_tr).collect();
            for i in (1..n_tr).rev() {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                let j = (st as usize) % (i + 1);
                p.swap(i, j);
            }
            perms.push(p);
        }

        let mut out_tr = Vec::with_capacity(x_tr.len());
        let mut out_va = Vec::with_capacity(x_tr.len());
        let mut out_cat = Vec::with_capacity(x_tr.len());
        let mut enc_cols = Vec::new();

        for (j, (col_tr, col_va)) in x_tr.into_iter().zip(x_va).enumerate() {
            if !high_mask[j] {
                out_tr.push(col_tr);
                out_va.push(col_va);
                out_cat.push(is_cat[j]);
                continue;
            }
            let mut enc_tr = vec![0.0; n_tr];
            for perm in &perms {
                let mut map: BTreeMap<u64, (f64, usize)> = BTreeMap::new();
                for &i in perm {
                    let v = col_tr[i];
                    if !v.is_finite() {
                        enc_tr[i] += prior_mean / n_perms as f64;
                        continue;
                    }
                    let e = map.entry(canonical_bits(v)).or_insert((0.0, 0));
                    enc_tr[i] += ((e.0 + m_smooth * prior_mean) / (e.1 as f64 + m_smooth)) / n_perms as f64;
                    e.0 += y_tr[i];
                    e.1 += 1;
                }
            }
            let mut full_counts: BTreeMap<u64, (f64, usize)> = BTreeMap::new();
            for i in 0..n_tr {
                let v = col_tr[i];
                if v.is_finite() {
                    let e = full_counts.entry(canonical_bits(v)).or_insert((0.0, 0));
                    e.0 += y_tr[i];
                    e.1 += 1;
                }
            }
            let full_map: BTreeMap<u64, (f64, f64)> = full_counts
                .into_iter()
                .map(|(k, (s, c))| (k, ((s + m_smooth * prior_mean) / (c as f64 + m_smooth), (c as f64).ln_1p())))
                .collect();
            let enc_va: Vec<f64> = (0..n_va)
                .map(|i| {
                    let v = col_va[i];
                    if !v.is_finite() {
                        prior_mean
                    } else {
                        full_map.get(&canonical_bits(v)).map_or(prior_mean, |x| x.0)
                    }
                })
                .collect();
            let freq_tr: Vec<f64> = (0..n_tr)
                .map(|i| {
                    let v = col_tr[i];
                    if !v.is_finite() { 0.0 } else { full_map.get(&canonical_bits(v)).map_or(0.0, |x| x.1) }
                })
                .collect();
            let freq_va: Vec<f64> = (0..n_va)
                .map(|i| {
                    let v = col_va[i];
                    if !v.is_finite() { 0.0 } else { full_map.get(&canonical_bits(v)).map_or(0.0, |x| x.1) }
                })
                .collect();
            enc_cols.push((j, full_map));
            out_tr.push(enc_tr);
            out_va.push(enc_va);
            out_cat.push(false);
            out_tr.push(freq_tr);
            out_va.push(freq_va);
            out_cat.push(false);
        }
        (
            Some(Self { prior_mean, m_smooth, cols: enc_cols }),
            out_tr,
            out_va,
            out_cat,
        )
    }

    fn transform_cols<'a>(&self, x: &[&'a [f64]]) -> Vec<std::borrow::Cow<'a, [f64]>> {
        let mut out = Vec::with_capacity(x.len() + self.cols.len());
        let _ = self.m_smooth;
        let mut pos = 0usize;
        for (j, &col) in x.iter().enumerate() {
            if pos < self.cols.len() && self.cols[pos].0 == j {
                let map = &self.cols[pos].1;
                pos += 1;
                out.push(std::borrow::Cow::Owned(
                    col.iter()
                        .map(|&v| {
                            if !v.is_finite() {
                                self.prior_mean
                            } else {
                                map.get(&canonical_bits(v)).map_or(self.prior_mean, |x| x.0)
                            }
                        })
                        .collect(),
                ));
                out.push(std::borrow::Cow::Owned(
                    col.iter()
                        .map(|&v| if !v.is_finite() { 0.0 } else { map.get(&canonical_bits(v)).map_or(0.0, |x| x.1) })
                        .collect(),
                ));
            } else {
                out.push(std::borrow::Cow::Borrowed(col));
            }
        }
        out
    }
}

/// Shared per-fold artifacts: one `Binner`, optional smooth `F_0` bases, and all nonzero-weight models.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct FoldGroup {
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "Option::is_none"))]
    ote: Option<HighCardOteEncoder>,
    binner: Binner,
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "Option::is_none"))]
    gam: Option<SplineGamModel>,
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "Option::is_none"))]
    ridge: Option<RidgeModel>,
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "Option::is_none"))]
    huber_ridge: Option<RidgeModel>,
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "Option::is_none"))]
    logreg: Option<LogisticRidgeModel>,
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "Option::is_none"))]
    softmax_ridge: Option<SoftmaxRidgeModel>,
    /// `(weight, f0_kind, output_scale, model)` for each selected nonzero-weight chain in this fold.
    models: Vec<(f64, F0Kind, f64, TailExtrapolatedModel)>,
    /// Feature indices referenced by any split or linear leaf in this fold's kept models (predict-only cache).
    #[cfg_attr(feature = "serde", serde(skip))]
    used_mask: Vec<bool>,
    /// Feature indices referenced by any linear leaf in this fold's kept models (predict-only cache).
    #[cfg_attr(feature = "serde", serde(skip))]
    lin_used_mask: Vec<bool>,
}

impl FoldGroup {
    fn refresh_compiled_and_masks(&mut self) {
        let k = self.binner.n_features;
        let mut umask = vec![false; k];
        let mut lmask = vec![false; k];
        for (_, _, _, m) in &mut self.models {
            m.compile_in_place();
            m.collect_feature_masks(&mut umask, &mut lmask);
        }
        self.used_mask = umask;
        self.lin_used_mask = lmask;
    }

    #[inline]
    fn used_mask_opt(&self) -> Option<&[bool]> {
        if self.used_mask.len() == self.binner.n_features {
            Some(&self.used_mask)
        } else {
            None
        }
    }

    #[inline]
    fn lin_mask_opt(&self) -> Option<&[bool]> {
        if self.lin_used_mask.len() == self.binner.n_features {
            Some(&self.lin_used_mask)
        } else {
            None
        }
    }
}

/// Complete fitted auto-selected model (shared-memory K-fold ensemble).
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AutoModel {
    #[cfg_attr(
        feature = "serde",
        serde(
            default = "crate::default_format_version",
            with = "crate::serde_util::format_version"
        )
    )]
    pub format_version: u32,
    pub task: Task,
    #[cfg_attr(feature = "serde", serde(default))]
    pub profile: DatasetProfile,
    #[cfg_attr(feature = "serde", serde(default))]
    pub selected_configs: Vec<(String, f64)>,
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_util::f64_nonfinite"))]
    pub oof_error: f64,
    #[cfg_attr(feature = "serde", serde(default))]
    pub oof_cal_slope: Option<f64>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub train_s: f64,
    /// OOF-calibrated softmax temperature (`>= 1.0`, `1.0` for regression/binary).
    pub temp: f64,
    #[cfg_attr(feature = "serde", serde(default))]
    mode_tag: String,
    #[cfg_attr(feature = "serde", serde(default))]
    regression_loss_tag: String,
    #[cfg_attr(feature = "serde", serde(default))]
    resolved_huber_delta: Option<f64>,
    #[cfg_attr(feature = "serde", serde(default))]
    weighted: bool,
    #[cfg_attr(feature = "serde", serde(default))]
    custom_folds: bool,
    #[cfg_attr(feature = "serde", serde(default))]
    full_refit_discarded: bool,
    #[cfg_attr(feature = "serde", serde(default))]
    chain_summaries: Vec<ChainSummary>,
    folds: Vec<FoldGroup>,
}

#[inline]
fn refit_commit_allowed(planned_and_actual: &[(usize, usize)]) -> bool {
    planned_and_actual.iter().all(|&(planned, actual)| actual >= planned)
}

impl AutoModel {
    /// Structured summary of chosen chains, kept rounds, penalties, and data diagnostics.
    pub fn fit_summary(&self) -> AutoFitSummary {
        let task_s = match self.task {
            Task::Regression => "regression".to_owned(),
            Task::Binary => "binary".to_owned(),
            Task::Multiclass { n_classes } => format!("multiclass({n_classes})"),
        };
        AutoFitSummary {
            mode: self.mode_tag.clone(),
            task: task_s,
            regression_loss: self.regression_loss_tag.clone(),
            resolved_huber_delta: self.resolved_huber_delta,
            n_train: self.profile.n,
            n_features: self.profile.k,
            n_folds: self.folds.len(),
            weighted: self.weighted,
            custom_folds: self.custom_folds,
            f0_r2_oof: self.profile.f0_r2_oof,
            sd_over_rob: self.profile.sd_over_rob,
            two_sided_tail_ratio: self.profile.two_sided_tail_ratio,
            oof_error: self.oof_error,
            oof_cal_slope: self.oof_cal_slope,
            full_refit_discarded: self.full_refit_discarded,
            train_s: self.train_s,
            total_trees: self.total_trees(),
            total_nodes: self.total_nodes(),
            compiled_ram_bytes: self.compiled_ram_bytes(),
            selected_chains: self.chain_summaries.clone(),
        }
    }
    /// Rebuild internal predict-only caches (compiled flat tree tables and active feature masks)
    /// in place across all folds.
    ///
    /// Call this once after deserializing an `AutoModel` through a raw `serde::Deserialize`
    /// format such as `bincode` or `postcard` (which skip `#[serde(skip)]` fields).
    /// [`AutoModel::from_json`] calls this automatically.
    pub fn compile(&mut self) {
        self.folds.par_iter_mut().for_each(FoldGroup::refresh_compiled_and_masks);
    }
}

#[cfg(feature = "serde")]
impl AutoModel {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }

    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        let mut am: Self = serde_json::from_str(json)?;
        am.compile();
        Ok(am)
    }

    /// Serialize [`AutoModel::fit_summary`] as JSON for experiment and benchmark logging.
    pub fn fit_summary_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(&self.fit_summary())
    }
}

fn slice_cols(cols: &[&[f64]], idx: &[usize]) -> Vec<Vec<f64>> {
    cols.iter().map(|c| idx.iter().map(|&i| c[i]).collect()).collect()
}

fn slice_vec(v: &[f64], idx: &[usize]) -> Vec<f64> {
    idx.iter().map(|&i| v[i]).collect()
}

/// Deterministic K-fold splitter (stratified by class for binary/multiclass, shuffled for regression).
pub fn make_folds(y: &[f64], k: usize, task: Task, seed: u64) -> Vec<(Vec<usize>, Vec<usize>)> {
    let n = y.len();
    let k = k.clamp(2, n.max(2));
    let mut rng = Rng::new(seed);
    let mut fold_of = vec![0usize; n];
    match task {
        Task::Regression => {
            let mut perm: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                perm.swap(i, j);
            }
            for (pos, &idx) in perm.iter().enumerate() {
                fold_of[idx] = pos % k;
            }
        }
        Task::Binary | Task::Multiclass { .. } => {
            let n_cls = match task {
                Task::Binary => 2,
                Task::Multiclass { n_classes } => n_classes,
                Task::Regression => unreachable!(),
            };
            let mut by_cls: Vec<Vec<usize>> = vec![Vec::new(); n_cls];
            for (i, &v) in y.iter().enumerate() {
                let c = match task {
                    Task::Binary => usize::from(v > 0.5),
                    Task::Multiclass { .. } => (v.round() as isize).clamp(0, (n_cls - 1) as isize) as usize,
                    Task::Regression => unreachable!(),
                };
                by_cls[c].push(i);
            }
            let mut cursor = 0usize;
            for bucket in &mut by_cls {
                for i in (1..bucket.len()).rev() {
                    let j = (rng.next_u64() as usize) % (i + 1);
                    bucket.swap(i, j);
                }
                for &idx in bucket.iter() {
                    fold_of[idx] = cursor % k;
                    cursor += 1;
                }
            }
        }
    }
    let mut folds = Vec::with_capacity(k);
    for f in 0..k {
        let mut tr = Vec::with_capacity(n * (k - 1) / k + 1);
        let mut va = Vec::with_capacity(n / k + 1);
        for (i, &fi) in fold_of.iter().enumerate() {
            if fi == f {
                va.push(i);
            } else {
                tr.push(i);
            }
        }
        folds.push((tr, va));
    }
    folds
}

/// Deterministic grouped K-fold splitter: keeps every row sharing the same `groups[i]` ID in the
/// same validation fold while balancing total row counts across folds.
pub fn make_grouped_folds(
    groups: &[u64],
    k: usize,
    seed: u64,
) -> Result<Vec<(Vec<usize>, Vec<usize>)>, VgbtError> {
    let n = groups.len();
    let mut by_group: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    for (i, &g) in groups.iter().enumerate() {
        by_group.entry(g).or_default().push(i);
    }
    let mut group_rows: Vec<Vec<usize>> = by_group.into_values().collect();
    if group_rows.len() < 2 {
        return Err(VgbtError::InvalidInput(format!(
            "grouped CV requires at least 2 distinct groups (got {})",
            group_rows.len()
        )));
    }
    let k_eff = k.clamp(2, group_rows.len());
    let mut rng = Rng::new(seed);
    for i in (1..group_rows.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        group_rows.swap(i, j);
    }
    let mut fold_of = vec![0usize; n];
    let mut fold_sizes = vec![0usize; k_eff];
    for rows in group_rows {
        let mut best_f = 0usize;
        for f in 1..k_eff {
            if fold_sizes[f] < fold_sizes[best_f] {
                best_f = f;
            }
        }
        for &ri in &rows {
            fold_of[ri] = best_f;
        }
        fold_sizes[best_f] += rows.len();
    }
    let mut folds = Vec::with_capacity(k_eff);
    for f in 0..k_eff {
        let mut tr = Vec::with_capacity(n - fold_sizes[f]);
        let mut va = Vec::with_capacity(fold_sizes[f]);
        for (i, &fi) in fold_of.iter().enumerate() {
            if fi == f {
                va.push(i);
            } else {
                tr.push(i);
            }
        }
        folds.push((tr, va));
    }
    Ok(folds)
}

/// Deterministic expanding-window temporal splitter: orders rows chronologically by `time[i]`,
/// keeps equal timestamps in the same block, and builds up to `k` forward-chaining folds where
/// each fold trains strictly on earlier blocks and validates on the next contiguous block.
pub fn make_temporal_folds(
    time: &[f64],
    k: usize,
) -> Result<Vec<(Vec<usize>, Vec<usize>)>, VgbtError> {
    let n = time.len();
    if k < 2 {
        return Err(VgbtError::InvalidInput(format!(
            "temporal CV requires k >= 2 (got {k})"
        )));
    }
    if time.iter().any(|t| !t.is_finite()) {
        return Err(VgbtError::InvalidInput(
            "temporal CV requires finite time values (no NaN or Inf)".into(),
        ));
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| time[a].total_cmp(&time[b]));

    let mut blocks: Vec<Vec<usize>> = Vec::new();
    for idx in order {
        match blocks.last_mut() {
            Some(last) if time[last[0]] == time[idx] => last.push(idx),
            _ => blocks.push(vec![idx]),
        }
    }
    if blocks.len() < 2 {
        return Err(VgbtError::InvalidInput(format!(
            "temporal CV requires at least 2 distinct timestamps (got {})",
            blocks.len()
        )));
    }

    let n_chunks = (k + 1).min(blocks.len());
    let target_size = n as f64 / n_chunks as f64;
    let mut chunks: Vec<Vec<usize>> = Vec::with_capacity(n_chunks);
    let mut cur: Vec<usize> = Vec::new();
    for (i, blk) in blocks.iter().enumerate() {
        cur.extend_from_slice(blk);
        let remaining_blocks = blocks.len() - 1 - i;
        let remaining_chunks = n_chunks - chunks.len() - 1;
        if remaining_chunks > 0
            && (cur.len() as f64 >= target_size || remaining_blocks <= remaining_chunks)
        {
            chunks.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }

    let mut folds = Vec::with_capacity(chunks.len() - 1);
    let mut train_acc = chunks[0].clone();
    for va in chunks.into_iter().skip(1) {
        folds.push((train_acc.clone(), va.clone()));
        train_acc.extend(va);
    }
    Ok(folds)
}

fn validate_train_inputs(
    x_tr: &[&[f64]],
    is_cat: &[bool],
    y_tr: &[f64],
    groups: Option<&[u64]>,
    cfg: &AutoConfig,
) -> Result<(usize, usize), VgbtError> {
    let k = x_tr.len();
    if k == 0 {
        return Err(VgbtError::EmptyInput("x_tr must have at least 1 feature column"));
    }
    if k > u16::MAX as usize {
        return Err(VgbtError::FeatureLimitExceeded { got: k, max: u16::MAX as usize });
    }
    if is_cat.len() != k {
        return Err(VgbtError::DimensionMismatch {
            context: "is_cat",
            expected: k,
            got: is_cat.len(),
        });
    }
    let n = x_tr[0].len();
    if n < 2 {
        return Err(VgbtError::InvalidInput(format!(
            "training requires at least 2 rows (got {n})"
        )));
    }
    for col in x_tr.iter().skip(1) {
        if col.len() != n {
            return Err(VgbtError::DimensionMismatch {
                context: "x_tr column length",
                expected: n,
                got: col.len(),
            });
        }
    }
    if y_tr.len() != n {
        return Err(VgbtError::DimensionMismatch {
            context: "y_tr",
            expected: n,
            got: y_tr.len(),
        });
    }
    if let Some(g) = groups {
        if g.len() != n {
            return Err(VgbtError::DimensionMismatch {
                context: "groups",
                expected: n,
                got: g.len(),
            });
        }
    }
    match cfg.task {
        Task::Regression => {
            if let Some((idx, &v)) = y_tr.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                return Err(VgbtError::InvalidInput(format!(
                    "non-finite regression target {v} at row {idx}"
                )));
            }
            if let RegressionLoss::PseudoHuber { delta: Some(d) } = cfg.regression_loss {
                if !d.is_finite() || !(d > 0.0) {
                    return Err(VgbtError::InvalidInput(format!(
                        "PseudoHuber delta must be finite and > 0 (got {d})"
                    )));
                }
            }
        }
        Task::Binary => {
            for (idx, &v) in y_tr.iter().enumerate() {
                if !v.is_finite() || (v != 0.0 && v != 1.0) {
                    return Err(VgbtError::InvalidInput(format!(
                        "binary target must be 0.0 or 1.0 (got {v} at row {idx})"
                    )));
                }
            }
        }
        Task::Multiclass { n_classes } => {
            if n_classes < 2 {
                return Err(VgbtError::InvalidInput(format!(
                    "multiclass requires n_classes >= 2 (got {n_classes})"
                )));
            }
            for (idx, &v) in y_tr.iter().enumerate() {
                if !v.is_finite() || v.fract() != 0.0 || v < 0.0 || v >= n_classes as f64 {
                    return Err(VgbtError::InvalidInput(format!(
                        "multiclass target must be an integer in 0..{n_classes} (got {v} at row {idx})"
                    )));
                }
            }
        }
    }
    Ok((n, k))
}

fn validate_fit_options(
    n: usize,
    opts: &AutoFitOptions<'_>,
    folds: &[(Vec<usize>, Vec<usize>)],
    custom_folds: bool,
) -> Result<Vec<bool>, VgbtError> {
    if let Some(sw) = opts.sample_weight {
        if sw.len() != n {
            return Err(VgbtError::DimensionMismatch {
                context: "sample_weight",
                expected: n,
                got: sw.len(),
            });
        }
        for (idx, &v) in sw.iter().enumerate() {
            if !v.is_finite() || v < 0.0 {
                return Err(VgbtError::InvalidInput(format!(
                    "sample_weight must be finite and >= 0.0 (got {v} at row {idx})"
                )));
            }
        }
    }

    if folds.is_empty() {
        return Err(VgbtError::InvalidInput("folds must be non-empty".into()));
    }

    let mut oof_covered = vec![false; n];
    if custom_folds {
        let mut tr_stamp = vec![0usize; n];
        for (fi, (tr, va)) in folds.iter().enumerate() {
            if tr.is_empty() {
                return Err(VgbtError::InvalidInput(format!(
                    "fold {fi} has empty training indices"
                )));
            }
            if va.is_empty() {
                return Err(VgbtError::InvalidInput(format!(
                    "fold {fi} has empty validation indices"
                )));
            }
            let stamp = fi + 1;
            for &idx in tr {
                if idx >= n {
                    return Err(VgbtError::InvalidInput(format!(
                        "fold {fi} training index {idx} out of bounds (n={n})"
                    )));
                }
                tr_stamp[idx] = stamp;
            }
            for &idx in va {
                if idx >= n {
                    return Err(VgbtError::InvalidInput(format!(
                        "fold {fi} validation index {idx} out of bounds (n={n})"
                    )));
                }
                if tr_stamp[idx] == stamp {
                    return Err(VgbtError::InvalidInput(format!(
                        "fold {fi} row {idx} appears in both train and validation"
                    )));
                }
                if oof_covered[idx] {
                    return Err(VgbtError::InvalidInput(format!(
                        "validation row {idx} appears in multiple folds (fold {fi})"
                    )));
                }
                oof_covered[idx] = true;
            }
        }
    } else {
        oof_covered.fill(true);
    }

    if let Some(sw) = opts.sample_weight {
        for (fi, (tr, _)) in folds.iter().enumerate() {
            let w_sum: f64 = tr.iter().map(|&i| sw[i]).sum();
            if !(w_sum > 0.0) {
                return Err(VgbtError::InvalidInput(format!(
                    "fold {fi} training sample_weight sums to {w_sum} (must be > 0)"
                )));
            }
        }
    }

    if !oof_covered.iter().any(|&c| c) {
        return Err(VgbtError::InvalidInput(
            "custom folds must cover at least one validation row".into(),
        ));
    }
    Ok(oof_covered)
}

/// Check `fold_cols` and `fold_init` against the custom folds; returns the number of per-fold columns.
fn validate_fold_inputs(
    k: usize,
    is_cat: &[bool],
    opts: &AutoFitOptions<'_>,
    folds: &[(Vec<usize>, Vec<usize>)],
    custom_folds: bool,
    task: Task,
) -> Result<usize, VgbtError> {
    let bad = |m: String| Err(VgbtError::InvalidInput(m));
    if (opts.fold_cols.is_some() || opts.fold_init.is_some()) && !custom_folds {
        return bad("fold_cols and fold_init require custom folds".into());
    }
    let mut e = 0;
    if let Some(fc) = opts.fold_cols {
        if fc.len() != folds.len() {
            return Err(VgbtError::DimensionMismatch { context: "fold_cols", expected: folds.len(), got: fc.len() });
        }
        e = fc[0].0.len();
        if e == 0 || e > k {
            return bad(format!("fold_cols must replace between 1 and {k} columns (got {e})"));
        }
        if is_cat[k - e..].iter().any(|&c| c) {
            return bad("fold_cols columns must be numeric".into());
        }
        for (fi, ((tr, va), (ctr, cva))) in folds.iter().zip(fc).enumerate() {
            if ctr.len() != e || cva.len() != e {
                return bad(format!("fold {fi} fold_cols must have {e} train and {e} validation columns"));
            }
            if ctr.iter().any(|c| c.len() != tr.len()) || cva.iter().any(|c| c.len() != va.len()) {
                return bad(format!("fold {fi} fold_cols lengths must match its training and validation rows"));
            }
        }
    }
    if let Some(fi_init) = opts.fold_init {
        if task != Task::Regression || opts.init.is_none() {
            return bad("fold_init requires Task::Regression and init".into());
        }
        if fi_init.len() != folds.len() {
            return Err(VgbtError::DimensionMismatch { context: "fold_init", expected: folds.len(), got: fi_init.len() });
        }
        for (fi, ((tr, va), (itr, iva))) in folds.iter().zip(fi_init).enumerate() {
            if itr.len() != tr.len() || iva.len() != va.len() {
                return bad(format!("fold {fi} fold_init lengths must match its training and validation rows"));
            }
            if itr.iter().chain(iva).any(|v| !v.is_finite()) {
                return bad(format!("fold {fi} fold_init must be finite"));
            }
        }
    }
    Ok(e)
}

fn validate_predict_inputs(x: &[&[f64]], expected_k: usize) -> Result<usize, VgbtError> {
    if x.len() != expected_k {
        return Err(VgbtError::DimensionMismatch {
            context: "predict feature count",
            expected: expected_k,
            got: x.len(),
        });
    }
    let n = x.first().map_or(0, |c| c.len());
    for col in x.iter().skip(1) {
        if col.len() != n {
            return Err(VgbtError::DimensionMismatch {
                context: "predict column length",
                expected: n,
                got: col.len(),
            });
        }
    }
    Ok(n)
}

/// Scalar error metric to minimize on validation / OOF predictions (`lower is better`).
pub fn eval_task_error(y: &[f64], preds: &[f64], cfg: &AutoConfig) -> f64 {
    eval_task_error_weighted(y, preds, cfg, None, None)
}

fn weighted_roc_auc(y: &[f64], preds: &[f64], weights: &[f64]) -> f64 {
    let n = y.len();
    let mut order: Vec<usize> = (0..n).filter(|&i| weights[i] > 0.0).collect();
    if order.is_empty() {
        return 0.5;
    }
    order.sort_by(|&a, &b| preds[b].total_cmp(&preds[a]));
    let mut pos_total = 0.0;
    let mut neg_total = 0.0;
    for &i in &order {
        if y[i] > 0.5 {
            pos_total += weights[i];
        } else {
            neg_total += weights[i];
        }
    }
    if pos_total <= 1e-12 || neg_total <= 1e-12 {
        return 0.5;
    }
    let mut auc = 0.0;
    let mut pos_cum = 0.0;
    let mut k = 0usize;
    while k < order.len() {
        let mut j = k + 1;
        while j < order.len() && preds[order[j]] == preds[order[k]] {
            j += 1;
        }
        let mut p_grp = 0.0;
        let mut n_grp = 0.0;
        for &i in &order[k..j] {
            if y[i] > 0.5 {
                p_grp += weights[i];
            } else {
                n_grp += weights[i];
            }
        }
        auc += n_grp * (pos_cum + 0.5 * p_grp);
        pos_cum += p_grp;
        k = j;
    }
    auc / (pos_total * neg_total)
}

fn weighted_binary_log_loss(y: &[f64], preds: &[f64], weights: &[f64]) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for i in 0..y.len() {
        let wi = weights[i].max(0.0);
        if wi > 0.0 {
            let p = preds[i].clamp(1e-15, 1.0 - 1e-15);
            num += wi * -(y[i] * p.ln() + (1.0 - y[i]) * (1.0 - p).ln());
            den += wi;
        }
    }
    if den > 1e-12 { num / den } else { 0.0 }
}

fn weighted_multiclass_log_loss(y: &[f64], probs: &[f64], n_classes: usize, weights: Option<&[f64]>) -> f64 {
    let Some(ws) = weights else {
        return multiclass_log_loss(y, probs, n_classes);
    };
    let mut num = 0.0;
    let mut den = 0.0;
    for (i, &yi) in y.iter().enumerate() {
        let wi = ws[i].max(0.0);
        if wi > 0.0 {
            let c = (yi.round() as isize).clamp(0, n_classes as isize - 1) as usize;
            let p = probs[i * n_classes + c].clamp(1e-15, 1.0);
            num -= wi * p.ln();
            den += wi;
        }
    }
    if den > 1e-12 { num / den } else { 0.0 }
}

fn eval_task_error_weighted(
    y: &[f64],
    preds: &[f64],
    cfg: &AutoConfig,
    weights: Option<&[f64]>,
    ph_delta: Option<f64>,
) -> f64 {
    match cfg.task {
        Task::Regression => {
            if let Some(delta) = ph_delta {
                return weighted_pseudo_huber_loss(y, preds, weights, delta);
            }
            if let Some(ws) = weights {
                let mut num = 0.0;
                let mut den = 0.0;
                for i in 0..y.len() {
                    let wi = ws[i].max(0.0);
                    if wi > 0.0 {
                        let d = y[i] - preds[i];
                        num += wi * d * d;
                        den += wi;
                    }
                }
                if den > 1e-12 { (num / den).sqrt() } else { 0.0 }
            } else {
                let mse = y.iter().zip(preds).map(|(a, b)| (a - b).powi(2)).sum::<f64>()
                    / y.len().max(1) as f64;
                mse.sqrt()
            }
        }
        Task::Binary => match cfg.binary_metric {
            BinaryMetric::RocAuc => match weights {
                Some(ws) => 1.0 - weighted_roc_auc(y, preds, ws),
                None => 1.0 - roc_auc(y, preds),
            },
            BinaryMetric::LogLoss => match weights {
                Some(ws) => weighted_binary_log_loss(y, preds, ws),
                None => binary_log_loss(y, preds),
            },
        },
        Task::Multiclass { n_classes } => weighted_multiclass_log_loss(y, preds, n_classes, weights),
    }
}

fn pred_width(task: Task) -> usize {
    match task {
        Task::Regression | Task::Binary => 1,
        Task::Multiclass { n_classes } => n_classes,
    }
}

fn obliv_depth(max_d: usize, k: usize, n_classes: usize) -> usize {
    let mut d = max_d;
    while d > 5 && ((1usize << d).saturating_mul(k.max(1)).saturating_mul(n_classes.max(1)) > 32_768) {
        d -= 1;
    }
    d
}

fn resolved_chain_name(spec: &ChainSpec) -> String {
    let f0_tag = match spec.f0 {
        F0Kind::None => "raw",
        F0Kind::Gam => "gam",
        F0Kind::Ridge => "ridge",
        F0Kind::HuberRidge => "hridge",
        F0Kind::LogisticRidge => "logreg",
        F0Kind::SoftmaxRidge => "softmax",
    };
    let tree_tag = if spec.cfg.max_rounds == 0 {
        "f0".to_owned()
    } else {
        match spec.cfg.tree_type {
            TreeType::Oblivious { depth } => format!("ob{depth}"),
            TreeType::LeafWise { max_leaves, .. } => format!("l{max_leaves}"),
        }
    };
    format!("{f0_tag}_{tree_tag}_{}", spec.name)
}

/// Raise `AutoMode::Standard` chains to flat `lr = 0.06` while holding `lr * max_rounds`
/// constant and scaling patience inversely (`>= 30`). Low-SNR / Pseudo-Huber chains keep their
/// conservative `lr` and capacity; `Fast` and `Best` are untouched.
fn scale_standard_lr(specs: &mut [ChainSpec]) {
    const TARGET_LR: f64 = 0.06;
    for s in specs {
        if matches!(s.head, RegHead::PseudoHuber { .. }) || s.cfg.max_rounds == 0 {
            continue;
        }
        if s.cfg.lr < TARGET_LR {
            let ratio = TARGET_LR / s.cfg.lr;
            s.cfg.lr = TARGET_LR;
            s.cfg.max_rounds = ((s.cfg.max_rounds as f64) / ratio).round().max(100.0) as usize;
            s.cfg.patience = ((s.cfg.patience as f64) / ratio).round().max(30.0) as usize;
        }
    }
}

fn is_signed_heavy_profile(p: &DatasetProfile) -> bool {
    p.frac_neg > 0.01 && (p.sd_over_rob > 1.25 || p.two_sided_tail_ratio > 2.25)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BestLowSnrBand {
    /// Nonlinear base OOF SNR < 0.05: replace Best's l2=3 TabArena chains with 5 Huber-only chains.
    LowSnrHuberOnly,
    /// 0.05 <= nonlinear base OOF SNR < 0.15: keep normal Best chains plus huber_d5_reg.
    MidSnrBridge,
    /// High SNR (>= 0.15) or non-signed-heavy: unchanged Best TabArena portfolio.
    NormalBest,
}

fn build_best_regression_extra_specs(
    p: &DatasetProfile,
    huber_delta: f64,
    band: BestLowSnrBand,
) -> Vec<ChainSpec> {
    let allow_lin_scalar = p.n_num > 0;
    let lin_pair = |lam: f64, allow: bool, sg: SplitGainMode| -> (Option<f64>, SplitGainMode) {
        if allow {
            (Some(lam), sg)
        } else {
            (None, SplitGainMode::Constant)
        }
    };
    let base_c = |max_r: usize, pat: usize| Config {
        tree_type: TreeType::LeafWise { max_leaves: 31, max_depth: 6 },
        lr: 0.03,
        max_rounds: max_r,
        patience: pat,
        lambda_l2: 5.0,
        min_child_weight: 1.0,
        min_data_in_leaf: p.base_min_leaf,
        subsample: 0.85,
        colsample: p.cs_wide,
        linear_lambda: None,
        linear_raw_scale: false,
        linear_safe: true,
        min_linear_hessian: (p.base_min_leaf as f64).clamp(4.0, 10.0),
        use_spin_pool: false,
        seed: 42,
        ..Config::default()
    };
    let fine_ml = (p.base_min_leaf / 2).max(3);
    let sm_mr = 3500usize;
    let f0_ridge = if p.n_num > 0 { F0Kind::Ridge } else { F0Kind::None };
    let f0_hridge = if p.n_num > 0 { F0Kind::HuberRidge } else { F0Kind::None };
    let f0_gam = if p.n_num > 0 { F0Kind::Gam } else { F0Kind::None };
    let deep_l = p.deep_leaves;
    let mid_l = (p.deep_leaves / 2).clamp(31, 127);
    let mcw_hi = (0.006 * p.n as f64).clamp(25.0, 250.0);
    let leaf_hi = ((0.006 * p.n as f64).round() as usize).clamp(20, 200);
    let recenter_skew = p.skewness.abs() > 1.0;

    let make_huber_d5 = || ChainSpec {
        name: "huber_d5_reg",
        f0: f0_hridge,
        cfg: Config {
            tree_type: TreeType::Oblivious { depth: obliv_depth(5, p.k, 1) },
            lr: 0.02,
            max_rounds: 600,
            patience: 40,
            lambda_l2: 60.0,
            min_child_weight: (0.75 * mcw_hi).max(20.0),
            min_data_in_leaf: (leaf_hi * 3 / 4).max(15),
            subsample: 0.75,
            colsample: p.cs_wide.min(0.70),
            linear_lambda: None,
            ..base_c(600, 40)
        },
        head: RegHead::PseudoHuber { delta: huber_delta, recenter_mean: recenter_skew },
    };

    if band == BestLowSnrBand::LowSnrHuberOnly {
        let ph_main = RegHead::PseudoHuber { delta: huber_delta, recenter_mean: recenter_skew };
        let ph_tight = RegHead::PseudoHuber {
            delta: (0.7 * huber_delta).max(1e-6),
            recenter_mean: recenter_skew,
        };
        let ph_wide = RegHead::PseudoHuber {
            delta: 1.6 * huber_delta,
            recenter_mean: recenter_skew,
        };
        return vec![
            ChainSpec {
                name: "huber_tight_obliv",
                f0: f0_hridge,
                cfg: Config {
                    tree_type: TreeType::Oblivious { depth: obliv_depth(4, p.k, 1) },
                    lr: 0.02,
                    max_rounds: 600,
                    patience: 40,
                    lambda_l2: 40.0,
                    min_child_weight: (0.8 * mcw_hi).max(20.0),
                    min_data_in_leaf: (leaf_hi * 4 / 5).max(15),
                    subsample: 0.75,
                    colsample: p.cs_wide.min(0.70),
                    linear_lambda: None,
                    ..base_c(600, 40)
                },
                head: ph_tight,
            },
            ChainSpec {
                name: "huber_wide_obliv",
                f0: f0_hridge,
                cfg: Config {
                    tree_type: TreeType::Oblivious { depth: obliv_depth(4, p.k, 1) },
                    lr: 0.025,
                    max_rounds: 600,
                    patience: 40,
                    lambda_l2: 30.0,
                    min_child_weight: (0.6 * mcw_hi).max(15.0),
                    min_data_in_leaf: (leaf_hi * 3 / 5).max(15),
                    subsample: 0.75,
                    colsample: p.cs_wide.min(0.75),
                    linear_lambda: None,
                    ..base_c(600, 40)
                },
                head: ph_wide,
            },
            make_huber_d5(),
            ChainSpec {
                name: "huber_l15_reg",
                f0: f0_hridge,
                cfg: Config {
                    tree_type: TreeType::LeafWise { max_leaves: 15, max_depth: 5 },
                    lr: 0.025,
                    max_rounds: 600,
                    patience: 40,
                    lambda_l2: 40.0,
                    min_child_weight: (0.6 * mcw_hi).max(15.0),
                    min_data_in_leaf: (leaf_hi * 3 / 5).max(15),
                    subsample: 0.75,
                    colsample: p.cs_wide.min(0.75),
                    linear_lambda: None,
                    ..base_c(600, 40)
                },
                head: ph_main,
            },
            ChainSpec {
                name: "huber_med_obliv_s2",
                f0: f0_hridge,
                cfg: Config {
                    tree_type: TreeType::Oblivious { depth: obliv_depth(4, p.k, 1) },
                    lr: 0.025,
                    max_rounds: 600,
                    patience: 40,
                    lambda_l2: 30.0,
                    min_child_weight: (0.6 * mcw_hi).max(15.0),
                    min_data_in_leaf: (leaf_hi * 3 / 5).max(15),
                    subsample: 0.70,
                    colsample: p.cs_wide.min(0.65),
                    linear_lambda: None,
                    seed: 1051,
                    ..base_c(600, 40)
                },
                head: ph_main,
            },
        ];
    }

    let ob_d7_rounds = 4500usize;
    let (ll5, _) = lin_pair(
        5.0,
        allow_lin_scalar,
        SplitGainMode::PiecewiseLinear { lin_lambda: 15.0, pen: 0.0 },
    );
    let (ll5_h, sg_h15) = lin_pair(
        5.0,
        allow_lin_scalar,
        SplitGainMode::ContinuousHinge { lin_lambda: 15.0, pen: 0.0 },
    );
    let (ll2_h, sg_h10) = lin_pair(
        2.0,
        allow_lin_scalar,
        SplitGainMode::ContinuousHinge { lin_lambda: 10.0, pen: 0.0 },
    );
    let (ll2_p, sg_p10) = lin_pair(
        2.0,
        allow_lin_scalar,
        SplitGainMode::PiecewiseLinear { lin_lambda: 10.0, pen: 0.0 },
    );
    let (ll25_ord, _) = lin_pair(25.0, allow_lin_scalar, SplitGainMode::Constant);

    let mut extra = vec![
        ChainSpec {
            name: "wide_hinge_safelin",
            f0: F0Kind::None,
            cfg: Config {
                tree_type: TreeType::LeafWise { max_leaves: 63, max_depth: 8 },
                linear_lambda: ll5_h,
                split_gain: sg_h15,
                min_data_in_leaf: fine_ml.max(8),
                colsample: p.cs_mid,
                ..base_c(sm_mr, 120)
            },
            head: RegHead::L2,
        },
        ChainSpec {
            name: "fine_safelin",
            f0: f0_gam,
            cfg: Config {
                tree_type: TreeType::Oblivious { depth: obliv_depth(7, p.k, 1) },
                linear_lambda: ll5,
                min_data_in_leaf: fine_ml,
                max_rounds: ob_d7_rounds,
                lr: 0.025,
                patience: 150,
                ..base_c(ob_d7_rounds, 150)
            },
            head: RegHead::L2,
        },
        ChainSpec {
            name: "fine_safelin",
            f0: f0_ridge,
            cfg: Config {
                tree_type: TreeType::Oblivious { depth: obliv_depth(7, p.k, 1) },
                linear_lambda: ll5,
                min_data_in_leaf: fine_ml,
                max_rounds: ob_d7_rounds,
                lr: 0.025,
                patience: 150,
                ..base_c(ob_d7_rounds, 150)
            },
            head: RegHead::L2,
        },
        ChainSpec {
            name: "hinge_lam2",
            f0: f0_gam,
            cfg: Config {
                tree_type: TreeType::LeafWise { max_leaves: 63, max_depth: 8 },
                linear_lambda: ll2_h,
                split_gain: sg_h10,
                min_data_in_leaf: fine_ml,
                max_rounds: sm_mr,
                ..base_c(sm_mr, 120)
            },
            head: RegHead::L2,
        },
        ChainSpec {
            name: "pwlin_lam2",
            f0: f0_ridge,
            cfg: Config {
                linear_lambda: ll2_p,
                split_gain: sg_p10,
                min_data_in_leaf: fine_ml,
                max_rounds: sm_mr,
                ..base_c(sm_mr, 120)
            },
            head: RegHead::L2,
        },
        ChainSpec {
            name: "deep_const_fine",
            f0: F0Kind::None,
            cfg: Config {
                tree_type: TreeType::LeafWise { max_leaves: deep_l, max_depth: 12 },
                linear_lambda: None,
                lr: 0.02,
                min_data_in_leaf: 3,
                colsample: p.cs_mid,
                lambda_l2: 3.0,
                max_rounds: 4000,
                patience: 150,
                ..base_c(4000, 150)
            },
            head: RegHead::L2,
        },
        ChainSpec {
            name: "deep_const_ps10",
            f0: F0Kind::None,
            cfg: Config {
                tree_type: TreeType::LeafWise { max_leaves: mid_l, max_depth: 10 },
                linear_lambda: None,
                min_data_in_leaf: fine_ml.min(5),
                path_smooth: 10.0,
                colsample: p.cs_wide,
                max_rounds: sm_mr,
                ..base_c(sm_mr, 120)
            },
            head: RegHead::L2,
        },
        ChainSpec {
            name: "reg_const_ps5",
            f0: F0Kind::None,
            cfg: Config {
                tree_type: TreeType::LeafWise { max_leaves: 31, max_depth: 6 },
                linear_lambda: None,
                lambda_l2: 15.0,
                path_smooth: 5.0,
                colsample: p.cs_mid,
                ..base_c(sm_mr, 120)
            },
            head: RegHead::L2,
        },
        ChainSpec {
            name: "const_fine",
            f0: F0Kind::None,
            cfg: Config {
                tree_type: TreeType::Oblivious { depth: obliv_depth(8, p.k, 1) },
                linear_lambda: None,
                min_data_in_leaf: fine_ml,
                max_rounds: ob_d7_rounds,
                lr: 0.03,
                lambda_l2: 3.0,
                ..base_c(ob_d7_rounds, 120)
            },
            head: RegHead::L2,
        },
        ChainSpec {
            name: "ord12_gpd_reg",
            f0: F0Kind::None,
            cfg: Config {
                tree_type: TreeType::LeafWise { max_leaves: 31, max_depth: 7 },
                lr: 0.025,
                max_rounds: 1500,
                patience: 80,
                lambda_l2: 8.0,
                min_data_in_leaf: (p.base_min_leaf).clamp(10, 20),
                subsample: 0.80,
                colsample: p.cs_mid,
                linear_lambda: ll25_ord,
                ..base_c(1500, 80)
            },
            head: RegHead::OrdinalGpd,
        },
    ];
    if p.is_nonnegative {
        let tw_min_leaf = (p.base_min_leaf * 2).clamp(10, 50);
        extra.push(ChainSpec {
            name: "tweedie_p18",
            f0: F0Kind::None,
            cfg: Config {
                tree_type: TreeType::LeafWise { max_leaves: 31, max_depth: 6 },
                lr: 0.03,
                max_rounds: 2000,
                patience: 100,
                lambda_l2: 5.0,
                min_child_weight: 1.0,
                min_data_in_leaf: tw_min_leaf,
                subsample: 0.85,
                colsample: p.cs_wide,
                linear_lambda: None,
                ..base_c(2000, 100)
            },
            head: RegHead::Tweedie(18),
        });
    }
    if band == BestLowSnrBand::MidSnrBridge {
        extra.push(make_huber_d5());
    }
    extra
}

#[cfg(test)]
fn build_chain_specs(p: &DatasetProfile, task: Task, mode: AutoMode) -> Vec<ChainSpec> {
    build_chain_specs_for_fit(p, task, mode, RegressionLoss::L2, 1.0, (1.5 * p.robust_sigma).max(1e-6), false)
}

fn build_chain_specs_for_fit(
    p: &DatasetProfile,
    task: Task,
    mode: AutoMode,
    reg_loss: RegressionLoss,
    snr_est: f64,
    huber_delta: f64,
    huber_f0_wins_ph: bool,
) -> Vec<ChainSpec> {
    let n_classes = match task {
        Task::Multiclass { n_classes } => n_classes,
        _ => 1,
    };
    let allow_lin_scalar = p.n_num > 0;
    let allow_lin_vec = p.n_num > 0 && n_classes <= 8;
    let lin_pair = |lam: f64, allow: bool, sg: SplitGainMode| -> (Option<f64>, SplitGainMode) {
        if allow {
            (Some(lam), sg)
        } else {
            (None, SplitGainMode::Constant)
        }
    };
    let base_c = |max_r: usize, pat: usize| Config {
        tree_type: TreeType::LeafWise { max_leaves: 31, max_depth: 6 },
        lr: 0.03,
        max_rounds: max_r,
        patience: pat,
        lambda_l2: 5.0,
        min_child_weight: 1.0,
        min_data_in_leaf: p.base_min_leaf,
        subsample: 0.85,
        colsample: p.cs_wide,
        linear_lambda: None,
        linear_raw_scale: false,
        linear_safe: true,
        min_linear_hessian: (p.base_min_leaf as f64).clamp(4.0, 10.0),
        use_spin_pool: false,
        seed: 42,
        ..Config::default()
    };

    match task {
        Task::Regression => {
            let sm_ml = p.base_min_leaf;
            let fine_ml = (p.base_min_leaf / 2).max(3);
            let sm_mr = 3500usize;
            let f0_ridge = if p.n_num > 0 { F0Kind::Ridge } else { F0Kind::None };
            let f0_hridge = if p.n_num > 0 { F0Kind::HuberRidge } else { F0Kind::None };
            let f0_gam = if p.n_num > 0 { F0Kind::Gam } else { F0Kind::None };
            let deep_l = p.deep_leaves;
            let mid_l = (p.deep_leaves / 2).clamp(31, 127);

            let is_signed_heavy = is_signed_heavy_profile(p);
            let low_snr_t = ((0.08 - snr_est) / 0.06).clamp(0.0, 1.0);
            let mcw_hi = (0.006 * p.n as f64).clamp(25.0, 250.0);
            let leaf_hi = ((0.006 * p.n as f64).round() as usize).clamp(20, 200);
            let recenter_skew = p.skewness.abs() > 1.0;

            let make_low_snr_block = |recenter: bool| -> Vec<ChainSpec> {
                let ph_head = RegHead::PseudoHuber { delta: huber_delta, recenter_mean: recenter };
                let mut v = Vec::new();
                if p.n_num > 0 {
                    v.push(ChainSpec {
                        name: "huber_f0",
                        f0: f0_hridge,
                        cfg: Config {
                            tree_type: TreeType::LeafWise { max_leaves: 2, max_depth: 1 },
                            max_rounds: 0,
                            patience: 1,
                            linear_lambda: None,
                            ..base_c(0, 1)
                        },
                        head: ph_head,
                    });
                }
                v.push(ChainSpec {
                    name: "huber_shallow_const",
                    f0: f0_hridge,
                    cfg: Config {
                        tree_type: TreeType::LeafWise { max_leaves: 6, max_depth: 3 },
                        lr: 0.02,
                        max_rounds: 400,
                        patience: 30,
                        lambda_l2: 50.0,
                        min_child_weight: mcw_hi,
                        min_data_in_leaf: leaf_hi,
                        subsample: 0.70,
                        colsample: p.cs_wide.min(0.70),
                        linear_lambda: None,
                        ..base_c(400, 30)
                    },
                    head: ph_head,
                });
                v.push(ChainSpec {
                    name: "huber_med_obliv",
                    f0: f0_hridge,
                    cfg: Config {
                        tree_type: TreeType::Oblivious { depth: 4 },
                        lr: 0.025,
                        max_rounds: 600,
                        patience: 40,
                        lambda_l2: 30.0,
                        min_child_weight: (0.6 * mcw_hi).max(15.0),
                        min_data_in_leaf: (leaf_hi * 3 / 5).max(15),
                        subsample: 0.75,
                        colsample: p.cs_wide.min(0.75),
                        linear_lambda: None,
                        ..base_c(600, 40)
                    },
                    head: ph_head,
                });
                v
            };

            let make_full_huber_pair = || -> Vec<ChainSpec> {
                let ph_head = RegHead::PseudoHuber { delta: huber_delta, recenter_mean: false };
                let (ll10_full, sg_h15_full) = lin_pair(
                    10.0,
                    allow_lin_scalar,
                    SplitGainMode::ContinuousHinge { lin_lambda: 15.0, pen: 0.0 },
                );
                vec![
                    ChainSpec {
                        name: "huber_hinge",
                        f0: f0_hridge,
                        cfg: Config {
                            tree_type: TreeType::LeafWise { max_leaves: 31, max_depth: 6 },
                            lr: 0.04,
                            max_rounds: 1800,
                            patience: 60,
                            lambda_l2: 10.0,
                            min_data_in_leaf: sm_ml,
                            linear_lambda: ll10_full,
                            split_gain: sg_h15_full,
                            ..base_c(1800, 60)
                        },
                        head: ph_head,
                    },
                    ChainSpec {
                        name: "huber_deep_const",
                        f0: F0Kind::None,
                        cfg: Config {
                            tree_type: TreeType::LeafWise { max_leaves: mid_l, max_depth: 8 },
                            lr: 0.04,
                            max_rounds: 1800,
                            patience: 60,
                            lambda_l2: 10.0,
                            min_data_in_leaf: fine_ml.max(5),
                            linear_lambda: None,
                            ..base_c(1800, 60)
                        },
                        head: ph_head,
                    },
                ]
            };

            // Explicit Pseudo-Huber objective: every chain uses PseudoHuber + HuberRidge F_0.
            if matches!(reg_loss, RegressionLoss::PseudoHuber { .. }) {
                let ph_head = RegHead::PseudoHuber { delta: huber_delta, recenter_mean: false };
                let (ll10, sg_hinge15) = lin_pair(
                    10.0,
                    allow_lin_scalar && low_snr_t < 0.35,
                    SplitGainMode::ContinuousHinge { lin_lambda: 15.0, pen: 0.0 },
                );
                if mode == AutoMode::Fast {
                    let leaves = (31.0 * (1.0 - low_snr_t) + 6.0 * low_snr_t).round() as usize;
                    let depth = (6.0 * (1.0 - low_snr_t) + 3.0 * low_snr_t).round() as usize;
                    let lr = 0.06 * (1.0 - low_snr_t) + 0.02 * low_snr_t;
                    let max_r = (1750.0 * (1.0 - low_snr_t) + 400.0 * low_snr_t).round() as usize;
                    let pat = (60.0 * (1.0 - low_snr_t) + 30.0 * low_snr_t).round() as usize;
                    let l2 = 5.0 * (1.0 - low_snr_t) + 50.0 * low_snr_t;
                    let mcw = 1.0 * (1.0 - low_snr_t) + mcw_hi * low_snr_t;
                    let ml = ((sm_ml as f64) * (1.0 - low_snr_t) + (leaf_hi as f64) * low_snr_t).round() as usize;
                    let sub = 0.85 - 0.15 * low_snr_t;
                    let col = p.cs_wide.min(1.0 - 0.30 * low_snr_t);
                    return vec![ChainSpec {
                        name: "huber_adaptive",
                        f0: f0_hridge,
                        cfg: Config {
                            tree_type: TreeType::LeafWise { max_leaves: leaves, max_depth: depth },
                            lr,
                            max_rounds: max_r,
                            patience: pat,
                            lambda_l2: l2,
                            min_child_weight: mcw,
                            min_data_in_leaf: ml.max(sm_ml),
                            subsample: sub,
                            colsample: col,
                            linear_lambda: ll10,
                            split_gain: sg_hinge15,
                            ..base_c(max_r, pat)
                        },
                        head: ph_head,
                    }];
                }
                let mut specs = make_low_snr_block(false);
                specs.extend(make_full_huber_pair());
                let (ll10_full, _) = lin_pair(
                    10.0,
                    allow_lin_scalar,
                    SplitGainMode::ContinuousHinge { lin_lambda: 15.0, pen: 0.0 },
                );
                if mode == AutoMode::Best {
                    specs.push(ChainSpec {
                        name: "huber_ultra_reg",
                        f0: f0_hridge,
                        cfg: Config {
                            tree_type: TreeType::LeafWise { max_leaves: 4, max_depth: 2 },
                            lr: 0.02,
                            max_rounds: 350,
                            patience: 25,
                            lambda_l2: 100.0,
                            min_child_weight: mcw_hi,
                            min_data_in_leaf: leaf_hi,
                            subsample: 0.70,
                            colsample: p.cs_wide.min(0.65),
                            linear_lambda: None,
                            ..base_c(350, 25)
                        },
                        head: ph_head,
                    });
                    specs.push(ChainSpec {
                        name: "huber_ob6_safelin",
                        f0: f0_hridge,
                        cfg: Config {
                            tree_type: TreeType::Oblivious { depth: obliv_depth(6, p.k, 1) },
                            lr: 0.03,
                            max_rounds: 2000,
                            patience: 80,
                            lambda_l2: 10.0,
                            min_data_in_leaf: sm_ml,
                            linear_lambda: ll10_full,
                            ..base_c(2000, 80)
                        },
                        head: ph_head,
                    });
                }
                return specs;
            }

            if mode == AutoMode::Fast {
                if reg_loss == RegressionLoss::Auto && is_signed_heavy && low_snr_t == 0.0 && huber_f0_wins_ph {
                    let (ll, sg) = lin_pair(
                        10.0,
                        allow_lin_scalar,
                        SplitGainMode::ContinuousHinge { lin_lambda: 15.0, pen: 0.0 },
                    );
                    return vec![ChainSpec {
                        name: "huber_adaptive",
                        f0: f0_hridge,
                        cfg: Config {
                            tree_type: TreeType::LeafWise { max_leaves: 31, max_depth: 6 },
                            lr: 0.06,
                            max_rounds: 1750,
                            patience: 60,
                            lambda_l2: 5.0,
                            min_child_weight: 1.0,
                            min_data_in_leaf: sm_ml,
                            subsample: 0.85,
                            colsample: p.cs_wide,
                            linear_lambda: ll,
                            split_gain: sg,
                            ..base_c(1750, 60)
                        },
                        head: RegHead::PseudoHuber { delta: huber_delta, recenter_mean: false },
                    }];
                }
                if reg_loss == RegressionLoss::Auto && p.frac_neg > 0.01 && low_snr_t > 0.0 {
                    let use_ph = is_signed_heavy;
                    let leaves = (31.0 * (1.0 - low_snr_t) + 6.0 * low_snr_t).round() as usize;
                    let depth = (6.0 * (1.0 - low_snr_t) + 3.0 * low_snr_t).round() as usize;
                    let lr = 0.06 * (1.0 - low_snr_t) + 0.02 * low_snr_t;
                    let max_r = (1750.0 * (1.0 - low_snr_t) + 400.0 * low_snr_t).round() as usize;
                    let pat = (60.0 * (1.0 - low_snr_t) + 30.0 * low_snr_t).round() as usize;
                    let l2 = 5.0 * (1.0 - low_snr_t) + 50.0 * low_snr_t;
                    let mcw = 1.0 * (1.0 - low_snr_t) + mcw_hi * low_snr_t;
                    let ml = ((sm_ml as f64) * (1.0 - low_snr_t) + (leaf_hi as f64) * low_snr_t).round() as usize;
                    let sub = 0.85 - 0.15 * low_snr_t;
                    let col = p.cs_wide.min(1.0 - 0.30 * low_snr_t);
                    let (ll, sg) = lin_pair(
                        10.0,
                        allow_lin_scalar && low_snr_t < 0.35,
                        SplitGainMode::ContinuousHinge { lin_lambda: 15.0, pen: 0.0 },
                    );
                    return vec![ChainSpec {
                        name: if use_ph { "huber_adaptive" } else { "l2_adaptive" },
                        f0: if use_ph { f0_hridge } else { f0_ridge },
                        cfg: Config {
                            tree_type: TreeType::LeafWise { max_leaves: leaves, max_depth: depth },
                            lr,
                            max_rounds: max_r,
                            patience: pat,
                            lambda_l2: l2,
                            min_child_weight: mcw,
                            min_data_in_leaf: ml.max(sm_ml),
                            subsample: sub,
                            colsample: col,
                            linear_lambda: ll,
                            split_gain: sg,
                            ..base_c(max_r, pat)
                        },
                        head: if use_ph {
                            RegHead::PseudoHuber { delta: huber_delta, recenter_mean: recenter_skew }
                        } else {
                            RegHead::L2
                        },
                    }];
                }
                let (ll, sg) = lin_pair(
                    10.0,
                    allow_lin_scalar,
                    SplitGainMode::ContinuousHinge { lin_lambda: 15.0, pen: 0.0 },
                );
                let mut specs = vec![ChainSpec {
                    name: "hinge_safelin",
                    f0: f0_ridge,
                    cfg: Config {
                        linear_lambda: ll,
                        split_gain: sg,
                        min_data_in_leaf: sm_ml,
                        max_rounds: sm_mr,
                        ..base_c(sm_mr, 120)
                    },
                    head: RegHead::L2,
                }];
                scale_standard_lr(&mut specs);
                return specs;
            }

            let tw_min_leaf = (p.base_min_leaf * 2).clamp(10, 50);
            let make_tweedie = |name: &'static str, power_tenths: u8| ChainSpec {
                name,
                f0: F0Kind::None,
                cfg: Config {
                    tree_type: TreeType::LeafWise { max_leaves: 31, max_depth: 6 },
                    lr: 0.03,
                    max_rounds: 2000,
                    patience: 100,
                    lambda_l2: 5.0,
                    min_child_weight: 1.0,
                    min_data_in_leaf: tw_min_leaf,
                    subsample: 0.85,
                    colsample: p.cs_wide,
                    linear_lambda: None,
                    ..base_c(2000, 100)
                },
                head: RegHead::Tweedie(power_tenths),
            };

            let (ll10, sg_hinge15) = lin_pair(
                10.0,
                allow_lin_scalar,
                SplitGainMode::ContinuousHinge { lin_lambda: 15.0, pen: 0.0 },
            );
            let (ll5, sg_pw15) = lin_pair(
                5.0,
                allow_lin_scalar,
                SplitGainMode::PiecewiseLinear { lin_lambda: 15.0, pen: 0.0 },
            );
            let (ll20_ord, sg_ord) = lin_pair(20.0, allow_lin_scalar, SplitGainMode::Constant);

            // Standard multi-family default portfolio (5 signed / 6 non-negative chains; zero k-cliff).
            let mut specs = vec![
                ChainSpec {
                    name: "safelin",
                    f0: f0_gam,
                    cfg: Config {
                        tree_type: TreeType::Oblivious { depth: obliv_depth(6, p.k, 1) },
                        linear_lambda: ll10,
                        min_data_in_leaf: sm_ml,
                        max_rounds: sm_mr,
                        ..base_c(sm_mr, 120)
                    },
                    head: RegHead::L2,
                },
                ChainSpec {
                    name: "hinge_safelin",
                    f0: f0_ridge,
                    cfg: Config {
                        linear_lambda: ll10,
                        split_gain: sg_hinge15,
                        min_data_in_leaf: sm_ml,
                        max_rounds: sm_mr,
                        ..base_c(sm_mr, 120)
                    },
                    head: RegHead::L2,
                },
                ChainSpec {
                    name: "deep_const",
                    f0: F0Kind::None,
                    cfg: Config {
                        tree_type: TreeType::LeafWise { max_leaves: deep_l, max_depth: 12 },
                        linear_lambda: None,
                        min_data_in_leaf: fine_ml.min(5),
                        colsample: p.cs_wide,
                        max_rounds: sm_mr,
                        ..base_c(sm_mr, 120)
                    },
                    head: RegHead::L2,
                },
                ChainSpec {
                    name: "pwlin_safelin",
                    f0: f0_gam,
                    cfg: Config {
                        linear_lambda: ll5,
                        split_gain: sg_pw15,
                        min_data_in_leaf: sm_ml,
                        max_rounds: sm_mr,
                        ..base_c(sm_mr, 120)
                    },
                    head: RegHead::L2,
                },
                ChainSpec {
                    name: "ord12_gpd",
                    f0: F0Kind::None,
                    cfg: Config {
                        tree_type: TreeType::LeafWise { max_leaves: 15, max_depth: 6 },
                        lr: 0.03,
                        max_rounds: 1500,
                        patience: 80,
                        min_data_in_leaf: (p.base_min_leaf).clamp(8, 15),
                        linear_lambda: ll20_ord,
                        split_gain: sg_ord,
                        ..base_c(1500, 80)
                    },
                    head: RegHead::OrdinalGpd,
                },
            ];
            if p.is_nonnegative {
                specs.push(make_tweedie("tweedie_p15", 15));
            }
            if reg_loss == RegressionLoss::Auto && p.frac_neg > 0.01 && (snr_est < 0.15 || is_signed_heavy) {
                if is_signed_heavy && low_snr_t == 0.0 {
                    specs.extend(make_full_huber_pair());
                } else {
                    specs.extend(make_low_snr_block(recenter_skew));
                }
            }

            if mode == AutoMode::Standard {
                // Constant-leaf ord12_gpd compiles into the multi-output constant engine
                // (+2.5 reg Elo, 2.1x faster on houses, 3.9x faster on fremtpl2_sev).
                for s in &mut specs {
                    if s.head == RegHead::OrdinalGpd {
                        s.cfg.linear_lambda = None;
                    }
                }
                scale_standard_lr(&mut specs);
                return specs;
            }

            specs.extend(build_best_regression_extra_specs(
                p,
                huber_delta,
                BestLowSnrBand::NormalBest,
            ));
            specs
        }
        Task::Binary => {
            let max_r = 2500usize;
            let pat = 100usize;
            let fine_leaf = (p.base_min_leaf / 2).clamp(2, 10);
            let sharp_leaf = (p.base_min_leaf / 3).clamp(2, 8);
            let mid_l = (p.deep_leaves / 2).clamp(31, 127);
            let f0_b = F0Kind::LogisticRidge;

            if mode == AutoMode::Fast {
                return vec![ChainSpec {
                    name: "sharp",
                    f0: f0_b,
                    cfg: Config {
                        tree_type: TreeType::Oblivious { depth: obliv_depth(6, p.k, 1) },
                        lr: 0.05,
                        lambda_l2: 1.0,
                        min_child_weight: 1e-3,
                        min_data_in_leaf: sharp_leaf,
                        subsample: 0.95,
                        linear_lambda: None,
                        cat_l2: 0.5,
                        cat_l2_per_level: 0.0,
                        cat_smooth: 2.0,
                        ..base_c(max_r, pat)
                    },
                    head: RegHead::L2,
                }];
            }

            let (ll12, _) = lin_pair(12.0, allow_lin_scalar, SplitGainMode::Constant);
            let (ll12_pw, sg_pw15) = lin_pair(
                12.0,
                allow_lin_scalar,
                SplitGainMode::PiecewiseLinear { lin_lambda: 15.0, pen: 0.0 },
            );

            // Standard 4-chain binary default portfolio (no k <= 100 cliff).
            let mut specs = vec![
                ChainSpec {
                    name: "safelin",
                    f0: f0_b,
                    cfg: Config {
                        tree_type: TreeType::Oblivious { depth: obliv_depth(6, p.k, 1) },
                        lambda_l2: 3.0,
                        min_child_weight: 1e-3,
                        min_data_in_leaf: fine_leaf,
                        linear_lambda: ll12,
                        cat_l2: 1.0,
                        cat_l2_per_level: 0.0,
                        cat_smooth: 5.0,
                        ..base_c(max_r, pat)
                    },
                    head: RegHead::L2,
                },
                ChainSpec {
                    name: "pwlin_safelin",
                    f0: f0_b,
                    cfg: Config {
                        lambda_l2: 3.0,
                        min_child_weight: 1e-3,
                        min_data_in_leaf: fine_leaf,
                        linear_lambda: ll12_pw,
                        split_gain: sg_pw15,
                        cat_l2: 1.0,
                        cat_l2_per_level: 0.0,
                        cat_smooth: 5.0,
                        ..base_c(max_r, pat)
                    },
                    head: RegHead::L2,
                },
                ChainSpec {
                    name: "deep_const_low",
                    f0: F0Kind::None,
                    cfg: Config {
                        tree_type: TreeType::LeafWise { max_leaves: mid_l, max_depth: 10 },
                        linear_lambda: None,
                        lambda_l2: 1.5,
                        min_child_weight: 1e-3,
                        min_data_in_leaf: sharp_leaf,
                        subsample: 0.90,
                        colsample: p.cs_wide,
                        cat_l2: 0.5,
                        cat_l2_per_level: 0.0,
                        cat_smooth: 2.0,
                        ..base_c(max_r, pat)
                    },
                    head: RegHead::L2,
                },
                ChainSpec {
                    name: "reg_const_ps5",
                    f0: F0Kind::None,
                    cfg: Config {
                        tree_type: TreeType::LeafWise { max_leaves: 31, max_depth: 6 },
                        linear_lambda: None,
                        lambda_l2: 12.0,
                        min_child_weight: 1e-2,
                        path_smooth: 5.0,
                        colsample: p.cs_mid,
                        cat_l2: 3.0,
                        cat_l2_per_level: 0.5,
                        cat_smooth: 10.0,
                        ..base_c(max_r, pat)
                    },
                    head: RegHead::L2,
                },
            ];

            if mode == AutoMode::Standard {
                scale_standard_lr(&mut specs);
                return specs;
            }

            let (ll5_h, sg_h10) = lin_pair(
                5.0,
                allow_lin_scalar,
                SplitGainMode::ContinuousHinge { lin_lambda: 10.0, pen: 0.0 },
            );
            let (ll10_pw, sg_pw12) = lin_pair(
                10.0,
                allow_lin_scalar,
                SplitGainMode::PiecewiseLinear { lin_lambda: 12.0, pen: 0.0 },
            );

            // Best 12-chain binary portfolio.
            specs.extend([
                ChainSpec {
                    name: "sharp",
                    f0: f0_b,
                    cfg: Config {
                        tree_type: TreeType::Oblivious { depth: obliv_depth(7, p.k, 1) },
                        linear_lambda: None,
                        lr: 0.05,
                        lambda_l2: 0.5,
                        min_child_weight: 1e-3,
                        min_data_in_leaf: sharp_leaf.min(6),
                        subsample: 0.95,
                        cat_l2: 0.5,
                        cat_l2_per_level: 0.0,
                        cat_smooth: 2.0,
                        ..base_c(max_r, pat)
                    },
                    head: RegHead::L2,
                },
                ChainSpec {
                    name: "const_low",
                    f0: F0Kind::None,
                    cfg: Config {
                        tree_type: TreeType::Oblivious { depth: obliv_depth(7, p.k, 1) },
                        linear_lambda: None,
                        lr: 0.025,
                        lambda_l2: 2.0,
                        min_child_weight: 1e-3,
                        min_data_in_leaf: fine_leaf,
                        cat_l2: 1.0,
                        cat_l2_per_level: 0.0,
                        cat_smooth: 5.0,
                        ..base_c(max_r, pat)
                    },
                    head: RegHead::L2,
                },
                ChainSpec {
                    name: "hinge_lam5",
                    f0: f0_b,
                    cfg: Config {
                        tree_type: TreeType::LeafWise { max_leaves: 63, max_depth: 8 },
                        linear_lambda: ll5_h,
                        lambda_l2: 2.0,
                        min_child_weight: 1e-3,
                        split_gain: sg_h10,
                        min_data_in_leaf: fine_leaf,
                        cat_l2: 1.0,
                        cat_l2_per_level: 0.0,
                        cat_smooth: 5.0,
                        ..base_c(max_r, pat)
                    },
                    head: RegHead::L2,
                },
                ChainSpec {
                    name: "deep_const_fine",
                    f0: F0Kind::None,
                    cfg: Config {
                        tree_type: TreeType::LeafWise { max_leaves: p.deep_leaves, max_depth: 12 },
                        linear_lambda: None,
                        lr: 0.02,
                        min_data_in_leaf: sharp_leaf.min(6),
                        min_child_weight: 1e-3,
                        lambda_l2: 1.0,
                        subsample: 0.90,
                        colsample: p.cs_mid,
                        cat_l2: 0.5,
                        cat_l2_per_level: 0.0,
                        cat_smooth: 2.0,
                        ..base_c(max_r, pat)
                    },
                    head: RegHead::L2,
                },
                ChainSpec {
                    name: "pwlin_safelin",
                    f0: F0Kind::None,
                    cfg: Config {
                        linear_lambda: ll10_pw,
                        split_gain: sg_pw12,
                        lambda_l2: 5.0,
                        min_child_weight: 1e-3,
                        min_data_in_leaf: fine_leaf,
                        cat_l2: 1.0,
                        cat_l2_per_level: 0.0,
                        cat_smooth: 5.0,
                        ..base_c(max_r, pat)
                    },
                    head: RegHead::L2,
                },
                ChainSpec {
                    name: "reg_ps10",
                    f0: f0_b,
                    cfg: Config {
                        tree_type: TreeType::LeafWise { max_leaves: 15, max_depth: 5 },
                        linear_lambda: None,
                        lr: 0.02,
                        lambda_l2: 10.0,
                        min_child_weight: 1e-2,
                        path_smooth: 10.0,
                        subsample: 0.75,
                        colsample: p.cs_mid,
                        cat_l2: 3.0,
                        cat_l2_per_level: 0.5,
                        cat_smooth: 10.0,
                        ..base_c(max_r, pat)
                    },
                    head: RegHead::L2,
                },
                ChainSpec {
                    name: "reg_const",
                    f0: f0_b,
                    cfg: Config {
                        tree_type: TreeType::Oblivious { depth: 5 },
                        linear_lambda: None,
                        lr: 0.025,
                        lambda_l2: 8.0,
                        min_child_weight: 1e-2,
                        min_data_in_leaf: fine_leaf,
                        colsample: p.cs_mid,
                        cat_l2: 2.0,
                        cat_l2_per_level: 0.0,
                        cat_smooth: 5.0,
                        ..base_c(max_r, pat)
                    },
                    head: RegHead::L2,
                },
                ChainSpec {
                    name: "sharp_min2",
                    f0: F0Kind::None,
                    cfg: Config {
                        tree_type: TreeType::LeafWise { max_leaves: (mid_l / 2).clamp(31, 63), max_depth: 8 },
                        linear_lambda: None,
                        lr: 0.06,
                        lambda_l2: 0.5,
                        min_child_weight: 1e-3,
                        min_data_in_leaf: 2,
                        subsample: 1.0,
                        cat_l2: 0.5,
                        cat_l2_per_level: 0.0,
                        cat_smooth: 2.0,
                        ..base_c(max_r, pat)
                    },
                    head: RegHead::L2,
                },
            ]);
            specs
        }
        Task::Multiclass { n_classes } => {
            let max_r = if n_classes > 12 { 1500 } else { 2500 };
            let pat = if n_classes > 12 { 60 } else { 80 };
            let fine_leaf = (p.base_min_leaf / 2).clamp(1, 10);
            let sharp_leaf = (p.base_min_leaf / 4).clamp(1, 5);
            let mid_l = if n_classes > 12 { 31 } else { (p.deep_leaves / 4).clamp(31, 63) };
            let deep_mc_l = if n_classes > 12 { 63 } else { (p.deep_leaves / 2).clamp(63, 127) };
            let ob6 = obliv_depth(6, p.k, n_classes);
            let ob7 = obliv_depth(7, p.k, n_classes);
            let f0_mc = F0Kind::SoftmaxRidge;

            if mode == AutoMode::Fast {
                return vec![ChainSpec {
                    name: "vec_fast",
                    f0: f0_mc,
                    cfg: Config {
                        per_class_trees: false,
                        tree_type: TreeType::Oblivious { depth: ob6 },
                        lr: 0.06,
                        max_rounds: max_r,
                        patience: pat.max(100),
                        lambda_l2: 0.5,
                        min_child_weight: 1e-3,
                        min_data_in_leaf: 1,
                        subsample: 1.0,
                        colsample: p.cs_wide,
                        linear_lambda: None,
                        cat_l2: 0.5,
                        cat_l2_per_level: 0.0,
                        cat_smooth: 2.0,
                        ..base_c(max_r, pat.max(100))
                    },
                    head: RegHead::L2,
                }];
            }

            let (ll15_pc, sg_pw15_pc) = lin_pair(
                15.0,
                allow_lin_scalar,
                SplitGainMode::PiecewiseLinear { lin_lambda: 15.0, pen: 0.0 },
            );

            // Standard 4-chain multiclass default portfolio (no k <= 64 cliff; per-class keeps linear leaves).
            let mut specs = vec![
                ChainSpec {
                    name: "pc_pwlin",
                    f0: f0_mc,
                    cfg: Config {
                        per_class_trees: true,
                        tree_type: TreeType::LeafWise { max_leaves: 31, max_depth: 6 },
                        lr: 0.03,
                        max_rounds: max_r,
                        patience: pat,
                        lambda_l2: 1.5,
                        min_child_weight: 1e-3,
                        min_data_in_leaf: fine_leaf,
                        subsample: 0.85,
                        colsample: p.cs_wide,
                        linear_lambda: ll15_pc,
                        split_gain: sg_pw15_pc,
                        cat_l2: 1.0,
                        cat_l2_per_level: 0.0,
                        cat_smooth: 5.0,
                        ..base_c(max_r, pat)
                    },
                    head: RegHead::L2,
                },
                ChainSpec {
                    name: "vec_fast",
                    f0: f0_mc,
                    cfg: Config {
                        per_class_trees: false,
                        tree_type: TreeType::Oblivious { depth: ob6 },
                        lr: 0.06,
                        max_rounds: max_r,
                        patience: pat.max(100),
                        lambda_l2: 0.5,
                        min_child_weight: 1e-3,
                        min_data_in_leaf: 1,
                        subsample: 1.0,
                        colsample: p.cs_wide,
                        linear_lambda: None,
                        cat_l2: 0.5,
                        cat_l2_per_level: 0.0,
                        cat_smooth: 2.0,
                        ..base_c(max_r, pat.max(100))
                    },
                    head: RegHead::L2,
                },
                ChainSpec {
                    name: "pc_deep_const",
                    f0: F0Kind::None,
                    cfg: Config {
                        per_class_trees: true,
                        tree_type: TreeType::LeafWise { max_leaves: mid_l, max_depth: 8 },
                        lr: 0.05,
                        max_rounds: max_r,
                        patience: pat.max(100),
                        lambda_l2: 0.5,
                        min_child_weight: 1e-3,
                        min_data_in_leaf: sharp_leaf,
                        subsample: 0.95,
                        colsample: p.cs_wide,
                        linear_lambda: None,
                        cat_l2: 0.5,
                        cat_l2_per_level: 0.0,
                        cat_smooth: 2.0,
                        ..base_c(max_r, pat.max(100))
                    },
                    head: RegHead::L2,
                },
                ChainSpec {
                    name: "vec_reg_ps5",
                    f0: F0Kind::None,
                    cfg: Config {
                        per_class_trees: false,
                        tree_type: TreeType::LeafWise { max_leaves: 31, max_depth: 6 },
                        lr: 0.03,
                        max_rounds: max_r,
                        patience: pat,
                        lambda_l2: 10.0,
                        min_child_weight: 1e-2,
                        min_data_in_leaf: p.base_min_leaf,
                        path_smooth: 5.0,
                        subsample: 0.85,
                        colsample: p.cs_mid,
                        linear_lambda: None,
                        cat_l2: 5.0,
                        cat_l2_per_level: 0.5,
                        cat_smooth: 10.0,
                        ..base_c(max_r, pat)
                    },
                    head: RegHead::L2,
                },
            ];

            if mode == AutoMode::Standard {
                scale_standard_lr(&mut specs);
                return specs;
            }

            let (ll15_vec, _) = lin_pair(15.0, allow_lin_vec, SplitGainMode::Constant);
            let (ll10_vec, _) = lin_pair(10.0, allow_lin_vec, SplitGainMode::Constant);
            let (ll10_pc, sg_h15_pc) = lin_pair(
                10.0,
                allow_lin_scalar,
                SplitGainMode::ContinuousHinge { lin_lambda: 15.0, pen: 0.0 },
            );

            // Best 12-chain multiclass portfolio.
            specs.extend([
                ChainSpec {
                    name: "vec_sharp",
                    f0: F0Kind::None,
                    cfg: Config {
                        per_class_trees: false,
                        tree_type: TreeType::Oblivious { depth: ob7 },
                        lr: 0.06,
                        max_rounds: max_r,
                        patience: pat.max(100),
                        lambda_l2: 0.25,
                        min_child_weight: 1e-3,
                        min_data_in_leaf: 1,
                        subsample: 1.0,
                        colsample: p.cs_wide,
                        linear_lambda: None,
                        cat_l2: 0.5,
                        cat_l2_per_level: 0.0,
                        cat_smooth: 2.0,
                        ..base_c(max_r, pat.max(100))
                    },
                    head: RegHead::L2,
                },
                ChainSpec {
                    name: "pc_sharp",
                    f0: f0_mc,
                    cfg: Config {
                        per_class_trees: true,
                        tree_type: TreeType::Oblivious { depth: ob6 },
                        lr: 0.05,
                        max_rounds: max_r,
                        patience: pat.max(100),
                        lambda_l2: 0.5,
                        min_child_weight: 1e-3,
                        min_data_in_leaf: 1,
                        subsample: 0.95,
                        colsample: p.cs_wide,
                        linear_lambda: None,
                        cat_l2: 0.5,
                        cat_l2_per_level: 0.0,
                        cat_smooth: 2.0,
                        ..base_c(max_r, pat.max(100))
                    },
                    head: RegHead::L2,
                },
                ChainSpec {
                    name: "vec_reg",
                    f0: f0_mc,
                    cfg: Config {
                        per_class_trees: false,
                        tree_type: TreeType::Oblivious { depth: ob6 },
                        lr: 0.03,
                        max_rounds: max_r,
                        patience: pat,
                        lambda_l2: 3.0,
                        min_child_weight: 1e-3,
                        min_data_in_leaf: fine_leaf,
                        subsample: 0.85,
                        colsample: p.cs_mid,
                        linear_lambda: ll15_vec,
                        cat_l2: 1.0,
                        cat_l2_per_level: 0.0,
                        cat_smooth: 5.0,
                        ..base_c(max_r, pat)
                    },
                    head: RegHead::L2,
                },
                ChainSpec {
                    name: "pc_fine_low",
                    f0: F0Kind::None,
                    cfg: Config {
                        per_class_trees: true,
                        tree_type: TreeType::LeafWise { max_leaves: deep_mc_l, max_depth: 10 },
                        lr: 0.025,
                        max_rounds: max_r,
                        patience: pat,
                        lambda_l2: 0.5,
                        min_child_weight: 1e-3,
                        min_data_in_leaf: sharp_leaf,
                        subsample: 0.95,
                        colsample: p.cs_mid,
                        linear_lambda: None,
                        cat_l2: 0.5,
                        cat_l2_per_level: 0.0,
                        cat_smooth: 2.0,
                        ..base_c(max_r, pat)
                    },
                    head: RegHead::L2,
                },
                ChainSpec {
                    name: "pc_hinge",
                    f0: f0_mc,
                    cfg: Config {
                        per_class_trees: true,
                        tree_type: TreeType::LeafWise { max_leaves: mid_l, max_depth: 8 },
                        lr: 0.03,
                        max_rounds: max_r,
                        patience: pat,
                        lambda_l2: 2.0,
                        min_child_weight: 1e-3,
                        min_data_in_leaf: fine_leaf,
                        subsample: 0.85,
                        colsample: p.cs_mid,
                        linear_lambda: ll10_pc,
                        split_gain: sg_h15_pc,
                        cat_l2: 1.0,
                        cat_l2_per_level: 0.0,
                        cat_smooth: 5.0,
                        ..base_c(max_r, pat)
                    },
                    head: RegHead::L2,
                },
                ChainSpec {
                    name: "pc_reg_ps10",
                    f0: f0_mc,
                    cfg: Config {
                        per_class_trees: true,
                        tree_type: TreeType::LeafWise { max_leaves: 15, max_depth: 5 },
                        lr: 0.025,
                        max_rounds: max_r,
                        patience: pat,
                        lambda_l2: 8.0,
                        min_child_weight: 1e-2,
                        min_data_in_leaf: fine_leaf.max(3),
                        path_smooth: 10.0,
                        subsample: 0.80,
                        colsample: p.cs_mid,
                        linear_lambda: None,
                        cat_l2: 2.0,
                        cat_l2_per_level: 0.0,
                        cat_smooth: 5.0,
                        ..base_c(max_r, pat)
                    },
                    head: RegHead::L2,
                },
                ChainSpec {
                    name: "vec_low",
                    f0: F0Kind::None,
                    cfg: Config {
                        per_class_trees: false,
                        tree_type: TreeType::LeafWise { max_leaves: 31, max_depth: 6 },
                        lr: 0.03,
                        max_rounds: max_r,
                        patience: pat,
                        lambda_l2: 2.0,
                        min_child_weight: 1e-3,
                        min_data_in_leaf: fine_leaf,
                        subsample: 0.85,
                        colsample: p.cs_mid,
                        linear_lambda: ll10_vec,
                        cat_l2: 1.0,
                        cat_l2_per_level: 0.0,
                        cat_smooth: 5.0,
                        ..base_c(max_r, pat)
                    },
                    head: RegHead::L2,
                },
                ChainSpec {
                    name: "pc_sharp_min1",
                    f0: F0Kind::None,
                    cfg: Config {
                        per_class_trees: true,
                        tree_type: TreeType::LeafWise { max_leaves: mid_l, max_depth: 8 },
                        lr: 0.07,
                        max_rounds: max_r,
                        patience: pat.max(100),
                        lambda_l2: 0.25,
                        min_child_weight: 1e-3,
                        min_data_in_leaf: 1,
                        subsample: 1.0,
                        colsample: p.cs_wide,
                        linear_lambda: None,
                        cat_l2: 0.5,
                        cat_l2_per_level: 0.0,
                        cat_smooth: 2.0,
                        ..base_c(max_r, pat.max(100))
                    },
                    head: RegHead::L2,
                },
            ]);
            specs
        }
    }
}

/// Exact O(M log M) Euclidean projection onto the probability simplex (Duchi et al., 2008).
fn project_simplex(v: &[f64]) -> Vec<f64> {
    let m = v.len();
    if m == 0 {
        return Vec::new();
    }
    let mut u = v.to_vec();
    u.sort_by(|a, b| b.total_cmp(a));
    let mut cssv = 0.0;
    let mut theta = 0.0;
    for (j, &val) in u.iter().enumerate() {
        cssv += val;
        let t = (cssv - 1.0) / (j + 1) as f64;
        if val > t {
            theta = t;
        }
    }
    v.iter().map(|&x| (x - theta).max(0.0)).collect()
}

fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    let pos = q.clamp(0.0, 1.0) * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// 1D Grimshaw profile log-likelihood MLE for Generalized Pareto `(xi, beta)` on positive exceedances `exc > 0`.
/// Substitutes `tau = xi / beta` so `xi(tau) = mean(ln(1 + tau * x))` and `beta(tau) = xi(tau) / tau`.
fn fit_gpd_mle(exc: &[f64]) -> (f64, f64) {
    let k = exc.len();
    if k < 10 {
        let m = (exc.iter().sum::<f64>() / k.max(1) as f64).max(1e-9);
        return (0.0, m);
    }
    let mean_x = (exc.iter().sum::<f64>() / k as f64).max(1e-12);
    let max_x = exc.iter().copied().fold(0.0f64, f64::max);
    if max_x <= 1e-12 {
        return (0.0, mean_x);
    }
    let kf = k as f64;
    let mut best_ll = -kf * (1.0 + mean_x.ln());
    let mut best_xi = 0.0f64;
    let mut best_beta = mean_x;

    let eval_tau = |tau: f64| -> Option<(f64, f64, f64)> {
        if tau.abs() < 1e-12 / max_x {
            return Some((-kf * (1.0 + mean_x.ln()), 0.0, mean_x));
        }
        let mut s = 0.0;
        for &x in exc {
            let arg = 1.0 + tau * x;
            if arg <= 1e-12 {
                return None;
            }
            s += arg.ln();
        }
        let xi = s / kf;
        if !xi.is_finite() || xi < -0.50 || xi > 2.5 {
            return None;
        }
        let beta = xi / tau;
        if !beta.is_finite() || beta <= 1e-12 {
            return None;
        }
        let ll = -kf * (1.0 + beta.ln() + xi);
        if ll.is_finite() { Some((ll, xi, beta)) } else { None }
    };

    let mut grid = Vec::with_capacity(96);
    for i in 1..=28 {
        let frac = (i as f64 / 29.0).powi(2);
        grid.push(-0.98 * frac / max_x);
    }
    grid.push(0.0);
    for i in -20..=40 {
        let tau = (10.0f64).powf(i as f64 * 0.15) / mean_x;
        grid.push(tau);
    }
    grid.sort_by(f64::total_cmp);

    let mut best_idx = 0usize;
    for (idx, &tau) in grid.iter().enumerate() {
        if let Some((ll, xi, beta)) = eval_tau(tau) {
            if ll > best_ll {
                best_ll = ll;
                best_xi = xi;
                best_beta = beta;
                best_idx = idx;
            }
        }
    }

    let lo_idx = best_idx.saturating_sub(1);
    let hi_idx = (best_idx + 1).min(grid.len() - 1);
    let mut a = grid[lo_idx];
    let mut b = grid[hi_idx];
    if b > a {
        let phi = 0.618_033_988_749_894_9f64;
        let mut c = b - phi * (b - a);
        let mut d = a + phi * (b - a);
        let mut fc = eval_tau(c).map_or(f64::NEG_INFINITY, |v| v.0);
        let mut fd = eval_tau(d).map_or(f64::NEG_INFINITY, |v| v.0);
        for _ in 0..28 {
            if fc > fd {
                b = d;
                d = c;
                fd = fc;
                c = b - phi * (b - a);
                fc = eval_tau(c).map_or(f64::NEG_INFINITY, |v| v.0);
            } else {
                a = c;
                c = d;
                fc = fd;
                d = a + phi * (b - a);
                fd = eval_tau(d).map_or(f64::NEG_INFINITY, |v| v.0);
            }
        }
        for tau in [0.5 * (a + b), c, d] {
            if let Some((ll, xi, beta)) = eval_tau(tau) {
                if ll > best_ll {
                    best_ll = ll;
                    best_xi = xi;
                    best_beta = beta;
                }
            }
        }
    }
    (best_xi, best_beta)
}

/// Two-sided smooth residual-GPD target stabilization (Option B).
///
/// Uses the bounded-gradient `ord_gpd` family mean as an outlier-resistant reference `y_ref`
/// (decoupled from whether Tweedie chains are present, falling back to median-of-families only
/// if no `ord_gpd` chain exists), estimates two-sided residual GPD shapes `xi_+`, `xi_-` on the
/// top/bottom `max(50, 2% n)` residuals, and continuously blends exceedances above `c_side`
/// via `gamma = n_ramp * clip((xi - 0.25) / 0.25, 0, 1)`.
fn stabilize_regression_target(y: &[f64], oofs: &[Vec<f64>], families: &[&str]) -> Vec<f64> {
    let n = y.len();
    let n_ramp = ((n as f64 - 300.0) / 300.0).clamp(0.0, 1.0);
    if n_ramp <= 0.0 || oofs.len() < 2 {
        return y.to_vec();
    }
    let mut by_fam: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, &fm) in families.iter().enumerate() {
        by_fam.entry(fm).or_default().push(i);
    }
    let y_ref: Vec<f64> = if let Some(ord_idxs) = by_fam.get("ord_gpd") {
        let inv = 1.0 / ord_idxs.len() as f64;
        let mut m = vec![0.0; n];
        for &ci in ord_idxs {
            for i in 0..n {
                m[i] += oofs[ci][i] * inv;
            }
        }
        m
    } else if by_fam.len() >= 3 {
        let fam_means: Vec<Vec<f64>> = by_fam
            .values()
            .map(|idxs| {
                let inv = 1.0 / idxs.len() as f64;
                let mut m = vec![0.0; n];
                for &ci in idxs {
                    for i in 0..n {
                        m[i] += oofs[ci][i] * inv;
                    }
                }
                m
            })
            .collect();
        let nf = fam_means.len();
        let mut buf = vec![0.0; nf];
        (0..n)
            .map(|i| {
                for (j, fm) in fam_means.iter().enumerate() {
                    buf[j] = fm[i];
                }
                buf.sort_by(f64::total_cmp);
                if nf % 2 == 1 {
                    buf[nf / 2]
                } else {
                    0.5 * (buf[nf / 2 - 1] + buf[nf / 2])
                }
            })
            .collect()
    } else {
        return y.to_vec();
    };

    let r: Vec<f64> = y.iter().zip(&y_ref).map(|(&yi, &ri)| yi - ri).collect();
    let mut r_tilde = r.clone();
    let k_fit = (n / 50).max(50);
    if n <= k_fit + 5 {
        return y.to_vec();
    }

    for sign in [1.0f64, -1.0f64] {
        let z: Vec<f64> = r.iter().map(|&v| sign * v).collect();
        let mut zs = z.clone();
        zs.sort_by(f64::total_cmp);
        let u0 = zs[n - k_fit - 1];
        let exc0: Vec<f64> = zs[n - k_fit..].iter().map(|&v| v - u0).collect();
        if exc0.iter().all(|&v| v <= 1e-12) {
            continue;
        }
        let (xi_raw, beta0) = fit_gpd_mle(&exc0);
        let xi_sh = xi_raw.clamp(-0.5, 0.85) * (k_fit as f64 / (k_fit as f64 + 20.0));
        let gamma = n_ramp * ((xi_sh - 0.25) / 0.25).clamp(0.0, 1.0);
        if gamma > 0.0 {
            let u_rep = quantile_sorted(&zs, 0.995);
            let beta_rep = (beta0 + xi_sh * (u_rep - u0).max(0.0)).max(1e-9);
            let c_side = u_rep + beta_rep / (1.0 - xi_sh.min(0.85)).max(0.15);
            for i in 0..n {
                if z[i] > c_side {
                    r_tilde[i] = (1.0 - gamma) * r_tilde[i] + gamma * (sign * c_side);
                }
            }
        }
    }

    y_ref.iter().zip(&r_tilde).map(|(&a, &b)| a + b).collect()
}

/// Regression simplex QP with weak family-level prior (`prior_strength = 1e-4`) over
/// an already-stabilized target `y_eff` (optionally weighted by `weights`).
fn solve_regression_weights_on_target(
    y_eff: &[f64],
    oofs: &[Vec<f64>],
    families: &[&str],
    weights: Option<&[f64]>,
) -> (Vec<f64>, Vec<f64>) {
    let m = oofs.len();
    let n = y_eff.len();
    let w_at = |i: usize| -> f64 { weights.map_or(1.0, |ws| ws[i].max(0.0)) };
    let w_sum: f64 = if weights.is_some() {
        (0..n).map(w_at).sum::<f64>().max(1e-12)
    } else {
        n.max(1) as f64
    };
    let mean_y = (0..n).map(|i| w_at(i) * y_eff[i]).sum::<f64>() / w_sum;
    let var_y = (0..n).map(|i| w_at(i) * (y_eff[i] - mean_y).powi(2)).sum::<f64>() / w_sum;
    let scale = var_y.sqrt().max(1e-9);
    let inv_s = 1.0 / scale;

    let mut fam_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for &fm in families {
        *fam_counts.entry(fm).or_insert(0) += 1;
    }
    let n_fams = fam_counts.len().max(1) as f64;
    let w0: Vec<f64> = families
        .iter()
        .map(|&fm| 1.0 / (n_fams * fam_counts[fm] as f64))
        .collect();

    let prior_strength = 1e-4;
    let mut h_mat = vec![0.0f64; m * m];
    let mut c_vec = vec![0.0f64; m];
    for a in 0..m {
        let mut dot_y = 0.0;
        for i in 0..n {
            dot_y += w_at(i) * ((oofs[a][i] - mean_y) * inv_s) * ((y_eff[i] - mean_y) * inv_s);
        }
        c_vec[a] = dot_y / w_sum + prior_strength * w0[a];
        for b in a..m {
            let mut dot = 0.0;
            for i in 0..n {
                dot += w_at(i) * ((oofs[a][i] - mean_y) * inv_s) * ((oofs[b][i] - mean_y) * inv_s);
            }
            let val = dot / w_sum + if a == b { prior_strength } else { 0.0 };
            h_mat[a * m + b] = val;
            h_mat[b * m + a] = val;
        }
    }

    let frob = h_mat.iter().map(|&v| v * v).sum::<f64>().sqrt().max(1e-9);
    let step = 1.0 / frob;
    let mut w = w0.clone();
    let mut yk = w0;
    let mut tk = 1.0f64;
    let mut cand = vec![0.0; m];
    for _ in 0..600 {
        for a in 0..m {
            let mut s = -c_vec[a];
            for b in 0..m {
                s += h_mat[a * m + b] * yk[b];
            }
            cand[a] = yk[a] - step * s;
        }
        let w_next = project_simplex(&cand);
        let diff_sq: f64 = w_next.iter().zip(&w).map(|(a, b)| (a - b).powi(2)).sum();
        let t_next = 0.5 * (1.0 + (1.0 + 4.0 * tk * tk).sqrt());
        let beta = (tk - 1.0) / t_next;
        for a in 0..m {
            yk[a] = w_next[a] + beta * (w_next[a] - w[a]);
        }
        w = w_next;
        tk = t_next;
        if diff_sq < 1e-22 {
            break;
        }
    }

    let mut sum_w = 0.0;
    for wt in &mut w {
        if *wt < 1e-4 {
            *wt = 0.0;
        } else {
            sum_w += *wt;
        }
    }
    if sum_w > 0.0 {
        for wt in &mut w {
            *wt /= sum_w;
        }
    } else {
        w[0] = 1.0;
    }

    let mut ens_oof = vec![0.0; n];
    for (ci, &wt) in w.iter().enumerate() {
        if wt > 0.0 {
            for i in 0..n {
                ens_oof[i] += wt * oofs[ci][i];
            }
        }
    }
    (w, ens_oof)
}

/// Convex simplex solver minimizing weighted Pseudo-Huber loss + weak family-level L2 prior.
fn solve_regression_weights_pseudo_huber(
    y: &[f64],
    oofs: &[Vec<f64>],
    families: &[&str],
    weights: Option<&[f64]>,
    delta: f64,
) -> (Vec<f64>, Vec<f64>) {
    let m = oofs.len();
    let n = y.len();
    let w_at = |i: usize| -> f64 { weights.map_or(1.0, |ws| ws[i].max(0.0)) };
    let w_sum: f64 = if weights.is_some() {
        (0..n).map(w_at).sum::<f64>().max(1e-12)
    } else {
        n.max(1) as f64
    };
    let mut fam_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for &fm in families {
        *fam_counts.entry(fm).or_insert(0) += 1;
    }
    let n_fams = fam_counts.len().max(1) as f64;
    let w0: Vec<f64> = families
        .iter()
        .map(|&fm| 1.0 / (n_fams * fam_counts[fm] as f64))
        .collect();

    // Scale coordinates by 1/delta so Lipschitz constant is well-conditioned.
    let inv_d = 1.0 / delta.max(1e-6);
    let mut lip = 1e-4f64;
    for a in 0..m {
        let mut diag = 0.0;
        for i in 0..n {
            let p = oofs[a][i] * inv_d;
            diag += w_at(i) * p * p;
        }
        lip += diag / w_sum;
    }
    let step = 1.0 / lip.max(1e-6);
    let prior_strength = 1e-4;

    let mut w = w0.clone();
    let mut yk = w0.clone();
    let mut tk = 1.0f64;
    let mut pred = vec![0.0; n];
    let mut grad = vec![0.0; m];
    let mut cand = vec![0.0; m];

    for _ in 0..250 {
        pred.fill(0.0);
        for a in 0..m {
            let wa = yk[a];
            if wa != 0.0 {
                let oa = &oofs[a];
                for i in 0..n {
                    pred[i] += wa * oa[i];
                }
            }
        }
        grad.fill(0.0);
        for i in 0..n {
            let wi = w_at(i);
            if wi <= 0.0 {
                continue;
            }
            let r = (pred[i] - y[i]) * inv_d;
            let g_i = wi * r / (1.0 + r * r).sqrt();
            for a in 0..m {
                grad[a] += g_i * (oofs[a][i] * inv_d);
            }
        }
        for a in 0..m {
            grad[a] = grad[a] / w_sum + prior_strength * (yk[a] - w0[a]);
            cand[a] = yk[a] - step * grad[a];
        }
        let w_next = project_simplex(&cand);
        let diff_sq: f64 = w_next.iter().zip(&w).map(|(a, b)| (a - b).powi(2)).sum();
        let t_next = 0.5 * (1.0 + (1.0 + 4.0 * tk * tk).sqrt());
        let beta = (tk - 1.0) / t_next;
        for a in 0..m {
            yk[a] = w_next[a] + beta * (w_next[a] - w[a]);
        }
        w = w_next;
        tk = t_next;
        if diff_sq < 1e-18 {
            break;
        }
    }

    let mut sum_w = 0.0;
    for wt in &mut w {
        if *wt < 1e-4 {
            *wt = 0.0;
        } else {
            sum_w += *wt;
        }
    }
    if sum_w > 0.0 {
        for wt in &mut w {
            *wt /= sum_w;
        }
    } else {
        w[0] = 1.0;
    }

    let mut ens_oof = vec![0.0; n];
    for (ci, &wt) in w.iter().enumerate() {
        if wt > 0.0 {
            for i in 0..n {
                ens_oof[i] += wt * oofs[ci][i];
            }
        }
    }
    (w, ens_oof)
}

/// Regression simplex solver with weak family-level prior (`prior_strength = 1e-4`):
/// weighted Pseudo-Huber when `ph_delta` is `Some(d)`, else Option B GPD-stabilized weighted QP.
fn select_regression_weights(
    y: &[f64],
    oofs: &[Vec<f64>],
    families: &[&str],
    cfg: &AutoConfig,
    weights: Option<&[f64]>,
    ph_delta: Option<f64>,
) -> (Vec<f64>, Vec<f64>, f64) {
    let (w, ens_oof) = if let Some(delta) = ph_delta {
        solve_regression_weights_pseudo_huber(y, oofs, families, weights, delta)
    } else {
        let y_eff = stabilize_regression_target(y, oofs, families);
        solve_regression_weights_on_target(&y_eff, oofs, families, weights)
    };
    let err = eval_task_error_weighted(y, &ens_oof, cfg, weights, ph_delta);
    (w, ens_oof, err)
}

/// Caruana greedy ensemble selection with replacement minimizing weighted OOF error.
fn caruana_select(
    y: &[f64],
    oofs: &[Vec<f64>],
    cfg: &AutoConfig,
    weights: Option<&[f64]>,
) -> (Vec<f64>, Vec<f64>, f64) {
    let m = oofs.len();
    let len = oofs[0].len();
    let mut sum_oof = vec![0.0; len];
    let mut trial = vec![0.0; len];
    let mut counts = vec![0usize; m];
    let steps = cfg.ensemble_steps.max(1);

    for step in 0..steps {
        let inv = 1.0 / (step + 1) as f64;
        let mut best_j = 0usize;
        let mut best_err = f64::INFINITY;
        for j in 0..m {
            let cand = &oofs[j];
            for i in 0..len {
                trial[i] = (sum_oof[i] + cand[i]) * inv;
            }
            let err = eval_task_error_weighted(y, &trial, cfg, weights, None);
            if err < best_err {
                best_err = err;
                best_j = j;
            }
        }
        counts[best_j] += 1;
        for i in 0..len {
            sum_oof[i] += oofs[best_j][i];
        }
    }
    let inv = 1.0 / steps as f64;
    let wts: Vec<f64> = counts.iter().map(|&c| c as f64 * inv).collect();
    let ens_oof: Vec<f64> = sum_oof.into_iter().map(|v| v * inv).collect();
    let err = eval_task_error_weighted(y, &ens_oof, cfg, weights, None);
    (wts, ens_oof, err)
}

fn softmax_scaled(logits: &[f64], k: usize, inv_temp: f64) -> Vec<f64> {
    let n = logits.len() / k;
    let mut probs = vec![0.0; logits.len()];
    for i in 0..n {
        let row = &logits[i * k..(i + 1) * k];
        let dst = &mut probs[i * k..(i + 1) * k];
        let mut mx = f64::NEG_INFINITY;
        for c in 0..k {
            let v = row[c] * inv_temp;
            dst[c] = v;
            if v > mx {
                mx = v;
            }
        }
        let mut se = 0.0;
        for c in 0..k {
            dst[c] = (dst[c] - mx).exp();
            se += dst[c];
        }
        let inv = 1.0 / se.max(1e-30);
        for c in 0..k {
            dst[c] *= inv;
        }
    }
    probs
}

/// Caruana greedy ensemble selection in logit space for multiclass log-loss (optionally weighted).
fn caruana_select_mc_logits(
    y: &[f64],
    oof_logits: &[Vec<f64>],
    n_classes: usize,
    steps: usize,
    weights: Option<&[f64]>,
) -> (Vec<f64>, Vec<f64>, f64) {
    let m = oof_logits.len();
    let len = oof_logits[0].len();
    let mut sum_l = vec![0.0; len];
    let mut trial = vec![0.0; len];
    let mut counts = vec![0usize; m];
    let steps = steps.max(1);
    for step in 0..steps {
        let inv = 1.0 / (step + 1) as f64;
        let mut best_j = 0usize;
        let mut best_err = f64::INFINITY;
        for j in 0..m {
            let cand = &oof_logits[j];
            for i in 0..len {
                trial[i] = (sum_l[i] + cand[i]) * inv;
            }
            let p = softmax_scaled(&trial, n_classes, 1.0);
            let err = weighted_multiclass_log_loss(y, &p, n_classes, weights);
            if err < best_err {
                best_err = err;
                best_j = j;
            }
        }
        counts[best_j] += 1;
        for i in 0..len {
            sum_l[i] += oof_logits[best_j][i];
        }
    }
    let inv = 1.0 / steps as f64;
    let wts: Vec<f64> = counts.iter().map(|&c| c as f64 * inv).collect();
    let ens_l: Vec<f64> = sum_l.into_iter().map(|v| v * inv).collect();
    let ens_p = softmax_scaled(&ens_l, n_classes, 1.0);
    let err = weighted_multiclass_log_loss(y, &ens_p, n_classes, weights);
    (wts, ens_l, err)
}

/// Error of the trivial constant/prior predictor on `y_eval` (used to anchor post-fit chain
/// pruning tolerance to signal lift so low-SNR tasks are never over-pruned).
fn eval_null_error(
    y_eval: &[f64],
    cfg: &AutoConfig,
    weights: Option<&[f64]>,
    ph_delta: Option<f64>,
) -> f64 {
    let n = y_eval.len();
    if n == 0 {
        return 0.0;
    }
    let w_at = |i: usize| -> f64 { weights.map_or(1.0, |ws| ws[i].max(0.0)) };
    let w_sum: f64 = if weights.is_some() {
        (0..n).map(w_at).sum::<f64>().max(1e-12)
    } else {
        n as f64
    };
    match cfg.task {
        Task::Regression => {
            let c0 = if let Some(d) = ph_delta {
                weighted_huber_location(y_eval, weights, d)
            } else {
                (0..n).map(|i| w_at(i) * y_eval[i]).sum::<f64>() / w_sum
            };
            let null_p = vec![c0; n];
            eval_task_error_weighted(y_eval, &null_p, cfg, weights, ph_delta)
        }
        Task::Binary => match cfg.binary_metric {
            BinaryMetric::RocAuc => 0.5,
            BinaryMetric::LogLoss => {
                let p0 = ((0..n).map(|i| w_at(i) * y_eval[i]).sum::<f64>() / w_sum)
                    .clamp(1e-7, 1.0 - 1e-7);
                let null_p = vec![p0; n];
                eval_task_error_weighted(y_eval, &null_p, cfg, weights, None)
            }
        },
        Task::Multiclass { n_classes } => {
            let mut counts = vec![0.0f64; n_classes];
            for (i, &v) in y_eval.iter().enumerate() {
                let c = (v.round() as isize).clamp(0, n_classes as isize - 1) as usize;
                counts[c] += w_at(i);
            }
            let inv_w = 1.0 / w_sum;
            let probs_row: Vec<f64> = counts.iter().map(|&c| (c * inv_w).clamp(1e-7, 1.0)).collect();
            let mut null_p = Vec::with_capacity(n * n_classes);
            for _ in 0..n {
                null_p.extend_from_slice(&probs_row);
            }
            weighted_multiclass_log_loss(y_eval, &null_p, n_classes, weights)
        }
    }
}

/// Lift-anchored maximum allowed OOF error increase when pruning chains:
/// `min(eps_rel * base_err, 0.015 * max(0, null_err - base_err))`.
/// Always anchored to the initial unpruned error (never iteratively), preventing both cumulative
/// drift and low-SNR variance wipeout.
fn prune_max_rise(base_err: f64, null_err: f64, eps_rel: f64) -> f64 {
    const EPS_LIFT: f64 = 0.015;
    if !(eps_rel > 0.0) || !(base_err > 0.0) || !base_err.is_finite() || !null_err.is_finite() {
        return 0.0;
    }
    let lift = (null_err - base_err).max(0.0);
    if lift <= 0.0 {
        return 0.0;
    }
    (eps_rel * base_err).min(EPS_LIFT * lift)
}

/// Greedy backward cost-aware chain pruning using already-computed OOF predictions and
/// `CompiledModel`-derived structural predict costs. Drops the highest-cost removable chain
/// whenever re-solving weights on the remaining chains stays within `max_rise` of the initial
/// unpruned OOF error.
#[allow(clippy::too_many_arguments)]
fn prune_chains_cost_aware(
    y_eval: &[f64],
    oofs_eval: &[Vec<f64>],
    fams: &[&str],
    chain_costs: &[f64],
    base_weights: &[f64],
    base_raw_err: f64,
    cfg: &AutoConfig,
    eps_rel: f64,
    weights: Option<&[f64]>,
    ph_delta: Option<f64>,
) -> Option<(Vec<f64>, Vec<f64>, f64)> {
    let mut rem: Vec<usize> = base_weights
        .iter()
        .enumerate()
        .filter_map(|(ci, &wt)| if wt > 0.0 { Some(ci) } else { None })
        .collect();
    if rem.len() <= 1 {
        return None;
    }
    // For L2/Auto regression, compute the GPD-stabilized target ONCE on the full unpruned
    // candidate set so heavy-tail outliers cannot hijack backward pruning into dropping robust
    // heads. Under explicit PseudoHuber, score directly on weighted Pseudo-Huber loss.
    let reg_y_eff = if cfg.task == Task::Regression && ph_delta.is_none() {
        Some(stabilize_regression_target(y_eval, oofs_eval, fams))
    } else {
        None
    };
    let (base_score_err, null_err) = if let Some(ref y_eff) = reg_y_eff {
        let mut base_ens = vec![0.0; y_eval.len()];
        for &ci in &rem {
            let wt = base_weights[ci];
            for i in 0..base_ens.len() {
                base_ens[i] += wt * oofs_eval[ci][i];
            }
        }
        (
            eval_task_error_weighted(y_eff, &base_ens, cfg, weights, None),
            eval_null_error(y_eff, cfg, weights, None),
        )
    } else {
        (base_raw_err, eval_null_error(y_eval, cfg, weights, ph_delta))
    };
    let max_rise = prune_max_rise(base_score_err, null_err, eps_rel);
    if max_rise <= 0.0 {
        return None;
    }

    let solve_sub = |keep: &[usize]| -> (Vec<f64>, Vec<f64>, f64) {
        let sub_oofs: Vec<Vec<f64>> = keep.iter().map(|&ci| oofs_eval[ci].clone()).collect();
        match cfg.task {
            Task::Multiclass { n_classes } => {
                caruana_select_mc_logits(y_eval, &sub_oofs, n_classes, cfg.ensemble_steps, weights)
            }
            Task::Regression => {
                let sub_fams: Vec<&str> = keep.iter().map(|&ci| fams[ci]).collect();
                if let Some(delta) = ph_delta {
                    let (cw, cens) =
                        solve_regression_weights_pseudo_huber(y_eval, &sub_oofs, &sub_fams, weights, delta);
                    let cerr = eval_task_error_weighted(y_eval, &cens, cfg, weights, Some(delta));
                    (cw, cens, cerr)
                } else {
                    let y_eff = reg_y_eff.as_deref().unwrap_or(y_eval);
                    let (cw, cens) =
                        solve_regression_weights_on_target(y_eff, &sub_oofs, &sub_fams, weights);
                    let cerr = eval_task_error_weighted(y_eff, &cens, cfg, weights, None);
                    (cw, cens, cerr)
                }
            }
            Task::Binary => caruana_select(y_eval, &sub_oofs, cfg, weights),
        }
    };

    let mut pruned_any = false;
    let mut cur_w: Vec<f64> = rem.iter().map(|&ci| base_weights[ci]).collect();
    let mut cur_ens: Vec<f64> = Vec::new();
    let mut cur_err = base_score_err;

    while rem.len() > 1 {
        let mut best_drop: Option<(usize, f64, Vec<f64>, Vec<f64>, f64)> = None;
        for pos in 0..rem.len() {
            let cand: Vec<usize> = rem
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != pos)
                .map(|(_, &c)| c)
                .collect();
            let (cw, cens, cerr) = solve_sub(&cand);
            if cerr <= base_score_err + max_rise {
                let cost = chain_costs[rem[pos]];
                if best_drop.as_ref().map_or(true, |b| cost > b.1) {
                    best_drop = Some((pos, cost, cw, cens, cerr));
                }
            }
        }
        if let Some((pos, _, cw, cens, cerr)) = best_drop {
            rem.remove(pos);
            cur_w = cw;
            cur_ens = cens;
            cur_err = cerr;
            pruned_any = true;
        } else {
            break;
        }
    }

    if !pruned_any {
        return None;
    }
    let mut full_w = vec![0.0; base_weights.len()];
    for (&ci, &wi) in rem.iter().zip(cur_w.iter()) {
        full_w[ci] = wi;
    }
    let final_err = if cfg.task == Task::Regression {
        eval_task_error_weighted(y_eval, &cur_ens, cfg, weights, ph_delta)
    } else {
        cur_err
    };
    Some((full_w, cur_ens, final_err))
}

/// Compute exact K-fold pooled OOF backward-scan truncation round `r*` for a single chain.
/// Returns `Some(r_star)` when `r_star` strictly trims at least one fold's tree count.
/// Tolerance is `min(eps_rel * l_min, eps_lift * max(0, l_null - l_min))`, protecting both
/// high-SNR tasks (small `l_min`) and low-SNR tasks (small `l_null - l_min`).
fn pooled_oof_truncation_round(
    curves: &[&[f64]],
    fold_weights: &[f64],
    l_null_override: Option<f64>,
    eps_rel: f64,
    eps_lift: f64,
) -> Option<usize> {
    let r_max = curves.iter().map(|c| c.len().saturating_sub(1)).max().unwrap_or(0);
    if r_max == 0 || !(eps_rel > 0.0) || !(eps_lift > 0.0) {
        return None;
    }
    let mut pooled = vec![0.0f64; r_max + 1];
    let mut l_min = f64::INFINITY;
    let mut r_best = r_max;
    for r in 0..=r_max {
        let mut s = 0.0;
        let mut w_tot = 0.0;
        for (c, &wk) in curves.iter().zip(fold_weights.iter()) {
            if c.is_empty() || !(wk > 0.0) {
                continue;
            }
            s += c[r.min(c.len() - 1)] * wk;
            w_tot += wk;
        }
        if !(w_tot > 0.0) {
            return None;
        }
        let avg = s / w_tot;
        pooled[r] = avg;
        if avg < l_min {
            l_min = avg;
            r_best = r;
        }
    }
    if !(l_min > 0.0) || !l_min.is_finite() || !pooled[0].is_finite() {
        return None;
    }
    if r_best == 0 {
        return Some(0);
    }
    let l_ref = match l_null_override {
        Some(ov) if ov.is_finite() => ov.max(pooled[0]),
        _ => pooled[0],
    };
    let lift = (l_ref - l_min).max(0.0);
    if lift <= 0.0 {
        return None;
    }
    let tau = (eps_rel * l_min).min(eps_lift * lift);
    let mut r_star = 0usize;
    for r in (0..r_best).rev() {
        if pooled[r] > l_min + tau {
            r_star = r + 1;
            break;
        }
    }
    let r_star = r_star.min(r_best);
    if r_star < r_max { Some(r_star) } else { None }
}

/// Fit 1D softmax smoothing temperature `T in [1.0, 2.5]` on OOF multiclass logits (never sharpens `T < 1`).
fn fit_oof_temperature_ge1(
    y: &[f64],
    oof_logits: &[f64],
    n_classes: usize,
    weights: Option<&[f64]>,
) -> (f64, f64) {
    let eval = |t: f64| {
        let p = softmax_scaled(oof_logits, n_classes, 1.0 / t);
        weighted_multiclass_log_loss(y, &p, n_classes, weights)
    };
    let e1 = eval(1.0);
    let mut a = 1.0f64;
    let mut b = 2.5f64;
    let phi = 0.618_033_988_749_894_9f64;
    let mut c = b - phi * (b - a);
    let mut d = a + phi * (b - a);
    let mut fc = eval(c);
    let mut fd = eval(d);
    for _ in 0..24 {
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - phi * (b - a);
            fc = eval(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + phi * (b - a);
            fd = eval(d);
        }
    }
    let t_best = 0.5 * (a + b);
    let e_best = eval(t_best);
    if e_best + 1e-4 < e1 {
        (t_best, e_best)
    } else {
        (1.0, e1)
    }
}

impl AutoModel {
    /// Fit an adaptive shared-memory `AutoModel` directly on raw column-major numeric/categorical inputs.
    pub fn fit(
        x_tr: &[Vec<f64>],
        is_cat: &[bool],
        y_tr: &[f64],
        cfg: &AutoConfig,
    ) -> Result<AutoModel, VgbtError> {
        let slices: Vec<&[f64]> = x_tr.iter().map(Vec::as_slice).collect();
        Self::fit_cols(&slices, is_cat, y_tr, cfg)
    }

    /// Zero-copy column-slice variant of [`AutoModel::fit`].
    pub fn fit_cols(
        x_tr: &[&[f64]],
        is_cat: &[bool],
        y_tr: &[f64],
        cfg: &AutoConfig,
    ) -> Result<AutoModel, VgbtError> {
        Ok(Self::fit_with_cols(x_tr, is_cat, y_tr, AutoFitOptions::default(), cfg)?.model)
    }

    /// Fit an `AutoModel` with optional `groups`, `sample_weight`, and custom validation `folds`
    /// (e.g. purged temporal splits). Returns [`AutoFitOutput`] with an explicit `oof_covered` mask;
    /// uncovered rows store `0.0` in `oof` and are excluded from OOF stacking and `oof_error`.
    pub fn fit_with(
        x_tr: &[Vec<f64>],
        is_cat: &[bool],
        y_tr: &[f64],
        opts: AutoFitOptions<'_>,
        cfg: &AutoConfig,
    ) -> Result<AutoFitOutput, VgbtError> {
        let slices: Vec<&[f64]> = x_tr.iter().map(Vec::as_slice).collect();
        Self::fit_with_cols(&slices, is_cat, y_tr, opts, cfg)
    }

    /// Zero-copy column-slice variant of [`AutoModel::fit_with`].
    pub fn fit_with_cols(
        x_tr: &[&[f64]],
        is_cat: &[bool],
        y_tr: &[f64],
        opts: AutoFitOptions<'_>,
        cfg: &AutoConfig,
    ) -> Result<AutoFitOutput, VgbtError> {
    let (n, k) = validate_train_inputs(x_tr, is_cat, y_tr, opts.groups, cfg)?;
    let owned_folds;
    let (folds, custom_folds): (&[(Vec<usize>, Vec<usize>)], bool) = if let Some(f) = opts.folds {
        (f, true)
    } else if let Some(g) = opts.groups {
        owned_folds = make_grouped_folds(g, cfg.n_folds, cfg.seed)?;
        (&owned_folds, false)
    } else {
        owned_folds = make_folds(y_tr, cfg.n_folds, cfg.task, cfg.seed);
        (&owned_folds, false)
    };
    let oof_covered = validate_fit_options(n, &opts, folds, custom_folds)?;
    let n_fold_cols = validate_fold_inputs(k, is_cat, &opts, folds, custom_folds, cfg.task)?;
    let y_raw = y_tr;
    let _y_resid_storage: Vec<f64>;
    let y_tr: &[f64] = if let Some(init) = opts.init {
        if cfg.task != Task::Regression {
            return Err(VgbtError::InvalidInput(
                "AutoFitOptions.init is only supported for Task::Regression (use Model::fit_with for logit init)".into(),
            ));
        }
        if init.len() != n {
            return Err(VgbtError::DimensionMismatch {
                context: "init",
                expected: n,
                got: init.len(),
            });
        }
        for (idx, &v) in init.iter().enumerate() {
            if !v.is_finite() {
                return Err(VgbtError::InvalidInput(format!(
                    "init must be finite (got {v} at row {idx})"
                )));
            }
        }
        _y_resid_storage = y_tr.iter().zip(init).map(|(&y, &b)| y - b).collect();
        &_y_resid_storage
    } else {
        y_tr
    };
    // Targets the OOF predictions are scored against: `y_tr`, or `y - init_va` of each row's fold.
    let _y_val_storage: Vec<f64>;
    let y_val: &[f64] = if let Some(fi_init) = opts.fold_init {
        let mut v = y_tr.to_vec();
        for ((_, va), (_, iva)) in folds.iter().zip(fi_init) {
            for (&i, &b) in va.iter().zip(iva) {
                v[i] = y_raw[i] - b;
            }
        }
        _y_val_storage = v;
        &_y_val_storage
    } else {
        y_tr
    };
    // Fold `fi`'s feature columns and training target, with `fold_cols` and `fold_init` applied.
    let fold_x = |fi: usize, idx: &[usize], va: bool| -> Vec<Vec<f64>> {
        let mut cols = slice_cols(&x_tr[..k - n_fold_cols], idx);
        if let Some(fc) = opts.fold_cols {
            cols.extend_from_slice(if va { &fc[fi].1 } else { &fc[fi].0 });
        }
        cols
    };
    let fold_y_tr = |fi: usize, tr_idx: &[usize]| -> Vec<f64> {
        match opts.fold_init {
            Some(fi_init) => tr_idx.iter().zip(&fi_init[fi].0).map(|(&i, &b)| y_raw[i] - b).collect(),
            None => slice_vec(y_tr, tr_idx),
        }
    };

    let t_start = Instant::now();
    let deadline = match cfg.time_limit {
        Some(t) if !t.is_finite() || t < 0.0 => {
            return Err(VgbtError::InvalidInput(format!(
                "time_limit must be finite and >= 0 (got {t})"
            )));
        }
        Some(0.0) => Some(t_start),
        Some(t) => std::time::Duration::try_from_secs_f64(t)
            .ok()
            .and_then(|d| t_start.checked_add(d)),
        None => None,
    };
    let mut profile = DatasetProfile::from_data(n, k, is_cat, y_tr, cfg.task);
    if cfg.task == Task::Regression && opts.sample_weight.is_some() {
        let rob_w = weighted_mad_sigma(y_tr, opts.sample_weight);
        profile.robust_sigma = rob_w;
        if let Some(sw) = opts.sample_weight {
            let ws: f64 = sw.iter().map(|&v| v.max(0.0)).sum::<f64>().max(1e-12);
            let mu = y_tr.iter().zip(sw).map(|(&y, &wi)| wi.max(0.0) * y).sum::<f64>() / ws;
            let sd = (y_tr
                .iter()
                .zip(sw)
                .map(|(&y, &wi)| wi.max(0.0) * (y - mu).powi(2))
                .sum::<f64>()
                / ws)
                .sqrt();
            if rob_w > 1e-12 {
                profile.sd_over_rob = sd / rob_w;
            }
        }
    }
    let w = pred_width(cfg.task);
    let per_batch = folds_per_batch(n, k, folds.len());
    let fold_inner_seq = per_batch > 1 && rayon::current_num_threads() <= per_batch * 2;

    let resolved_huber_delta: Option<f64> = if cfg.task == Task::Regression {
        match cfg.regression_loss {
            RegressionLoss::PseudoHuber { delta: Some(d) } => Some(d),
            RegressionLoss::PseudoHuber { delta: None } => Some((1.5 * profile.robust_sigma).max(1e-6)),
            RegressionLoss::Auto if profile.frac_neg > 0.01 => Some((1.5 * profile.robust_sigma).max(1e-6)),
            _ => None,
        }
    } else {
        None
    };

    // Stage 0b (zero-leakage fold-OOF linear probe for Task::Regression):
    // Fits per-fold RidgeModel (and Huber-IRLS RidgeModel when signed / PseudoHuber) strictly inside
    // each fold's training rows, estimates OOF SNR, and reuses the exact fitted F_0 bases below.
    type PreF0 = (
        Option<(RidgeModel, Vec<f64>, Vec<f64>)>,
        Option<(RidgeModel, Vec<f64>, Vec<f64>)>,
    );
    let mut pre_f0s: Vec<PreF0> = Vec::new();
    let mut snr_est = 1.0f64;
    let mut huber_f0_wins_ph = true;
    if cfg.task == Task::Regression && profile.n_num > 0 {
        let probe_l2 = !matches!(cfg.regression_loss, RegressionLoss::PseudoHuber { .. });
        let probe_huber = resolved_huber_delta.is_some();
        let h_delta = resolved_huber_delta.unwrap_or(1.0);
        let run_pre_f0 = |fi: usize, (tr_idx, va_idx): &(Vec<usize>, Vec<usize>), _: Option<Instant>| {
            crate::with_inner_seq(fold_inner_seq, || {
                let x_f_tr = fold_x(fi, tr_idx, false);
                let x_f_va = fold_x(fi, va_idx, true);
                let y_f_tr = fold_y_tr(fi, tr_idx);
                let g_f_tr: Option<Vec<u64>> = opts.groups.map(|g| tr_idx.iter().map(|&i| g[i]).collect());
                let w_f_tr: Option<Vec<f64>> = opts.sample_weight.map(|sw| slice_vec(sw, tr_idx));
                let f_seed = cfg.seed.wrapping_add(99 + fi as u64 * 17);
                let sopts = SmoothOptions {
                    groups: g_f_tr.as_deref(),
                    sample_weight: w_f_tr.as_deref(),
                    seed: f_seed,
                    skip_cols: opts.skip_smooth_cols,
                };
                let rg_l2 = if probe_l2 {
                    let rg = RidgeModel::fit_with(&x_f_tr, is_cat, &y_f_tr, sopts);
                    let pt = rg.predict(&x_f_tr);
                    let pv = rg.predict(&x_f_va);
                    Some((rg, pt, pv))
                } else {
                    None
                };
                let rg_hb = if probe_huber {
                    let rg = RidgeModel::fit_huber_with(&x_f_tr, is_cat, &y_f_tr, h_delta, sopts);
                    let pt = rg.predict(&x_f_tr);
                    let pv = rg.predict(&x_f_va);
                    Some((rg, pt, pv))
                } else {
                    None
                };
                (rg_l2, rg_hb)
            })
        };
        pre_f0s = map_fold_batches(folds, per_batch, None, run_pre_f0);

        // Compute weighted OOF SNR strictly over oof_covered rows.
        let mut w_tot = 0.0;
        let mut wy = 0.0;
        for i in 0..n {
            if oof_covered[i] {
                let wi = opts.sample_weight.map_or(1.0, |sw| sw[i].max(0.0));
                w_tot += wi;
                wy += wi * y_val[i];
            }
        }
        let w_tot = w_tot.max(1e-12);
        let y_bar = wy / w_tot;
        let mut var_y = 0.0;
        for i in 0..n {
            if oof_covered[i] {
                let wi = opts.sample_weight.map_or(1.0, |sw| sw[i].max(0.0));
                var_y += wi * (y_val[i] - y_bar).powi(2);
            }
        }
        let mut r2_l2 = 0.0f64;
        if probe_l2 && var_y > 1e-12 {
            let mut mse_l2 = 0.0;
            for ((_, va_idx), (rg_l2, _)) in folds.iter().zip(pre_f0s.iter()) {
                if let Some((_, _, pv)) = rg_l2 {
                    for (pos, &ri) in va_idx.iter().enumerate() {
                        let wi = opts.sample_weight.map_or(1.0, |sw| sw[ri].max(0.0));
                        mse_l2 += wi * (y_val[ri] - pv[pos]).powi(2);
                    }
                }
            }
            r2_l2 = (1.0 - mse_l2 / var_y).clamp(0.0, 1.0);
        }
        let mut ph_sk = 0.0f64;
        if probe_huber {
            let y_cov: Vec<f64> = (0..n).filter(|&i| oof_covered[i]).map(|i| y_val[i]).collect();
            let w_cov: Option<Vec<f64>> = opts
                .sample_weight
                .map(|sw| (0..n).filter(|&i| oof_covered[i]).map(|i| sw[i]).collect());
            let loc0 = weighted_huber_location(&y_cov, w_cov.as_deref(), h_delta);
            let mut ph0 = 0.0;
            let mut ph1 = 0.0;
            let mut ph_l2 = 0.0;
            for ((_, va_idx), (rg_l2, rg_hb)) in folds.iter().zip(pre_f0s.iter()) {
                if let Some((_, _, pv)) = rg_hb {
                    for (pos, &ri) in va_idx.iter().enumerate() {
                        let wi = opts.sample_weight.map_or(1.0, |sw| sw[ri].max(0.0));
                        ph0 += wi * pseudo_huber_val(loc0 - y_val[ri], h_delta);
                        ph1 += wi * pseudo_huber_val(pv[pos] - y_val[ri], h_delta);
                    }
                }
                if let Some((_, _, pv)) = rg_l2 {
                    for (pos, &ri) in va_idx.iter().enumerate() {
                        let wi = opts.sample_weight.map_or(1.0, |sw| sw[ri].max(0.0));
                        ph_l2 += wi * pseudo_huber_val(pv[pos] - y_val[ri], h_delta);
                    }
                }
            }
            if probe_l2 {
                huber_f0_wins_ph = ph1 < ph_l2;
            }
            if ph0 > 1e-12 {
                ph_sk = (1.0 - ph1 / ph0).clamp(0.0, 1.0);
            }
        }
        snr_est = r2_l2.max(ph_sk);
        profile.f0_r2_oof = Some(if probe_l2 { r2_l2 } else { ph_sk });
    }
    let low_snr_t_fit = ((0.08 - snr_est) / 0.06).clamp(0.0, 1.0);
    let signed_heavy_hi_snr = cfg.task == Task::Regression
        && cfg.regression_loss == RegressionLoss::Auto
        && is_signed_heavy_profile(&profile)
        && low_snr_t_fit == 0.0;

    let two_stage_best = cfg.task == Task::Regression
        && cfg.mode == AutoMode::Best
        && cfg.regression_loss == RegressionLoss::Auto
        && is_signed_heavy_profile(&profile);

    let mut specs = if two_stage_best {
        // Fit Standard's base portfolio first (preserving Best's normal LRs) to measure
        // nonlinear OOF SNR with zero extra compute before selecting Best's expansion.
        let n_base = build_chain_specs_for_fit(
            &profile,
            cfg.task,
            AutoMode::Standard,
            cfg.regression_loss,
            snr_est,
            resolved_huber_delta.unwrap_or(1.0),
            huber_f0_wins_ph,
        )
        .len();
        build_chain_specs_for_fit(
            &profile,
            cfg.task,
            AutoMode::Best,
            cfg.regression_loss,
            snr_est,
            resolved_huber_delta.unwrap_or(1.0),
            huber_f0_wins_ph,
        )
        .into_iter()
        .take(n_base)
        .collect()
    } else {
        build_chain_specs_for_fit(
            &profile,
            cfg.task,
            cfg.mode,
            cfg.regression_loss,
            snr_est,
            resolved_huber_delta.unwrap_or(1.0),
            huber_f0_wins_ph,
        )
    };
    let mut m_cnt = specs.len();
    let high_card_mask = if cfg.task == Task::Binary {
        HighCardOteEncoder::detect_high_card_mask(x_tr, is_cat)
    } else {
        vec![false; k]
    };
    let need_gam = specs.iter().any(|s| s.f0 == F0Kind::Gam) || (two_stage_best && profile.n_num > 0);
    let need_ridge = specs.iter().any(|s| s.f0 == F0Kind::Ridge) || (two_stage_best && profile.n_num > 0);
    let need_huber_ridge =
        specs.iter().any(|s| s.f0 == F0Kind::HuberRidge) || (two_stage_best && profile.n_num > 0);
    let need_logreg = specs.iter().any(|s| s.f0 == F0Kind::LogisticRidge);
    let need_softmax_ridge = specs.iter().any(|s| s.f0 == F0Kind::SoftmaxRidge);

    type FoldFitOut = (
        Vec<usize>,
        f64,
        Option<HighCardOteEncoder>,
        Binner,
        Option<SplineGamModel>,
        Option<RidgeModel>,
        Option<RidgeModel>,
        Option<LogisticRidgeModel>,
        Option<SoftmaxRidgeModel>,
        Vec<(f64, TailExtrapolatedModel)>,
        Vec<Vec<f64>>,
    );

    fn resolve_reg_f0<'a>(
        f0: F0Kind,
        gam_pack: &'a Option<(SplineGamModel, Vec<f64>, Vec<f64>)>,
        ridge_pack: &'a Option<(RidgeModel, Vec<f64>, Vec<f64>)>,
        huber_ridge_pack: &'a Option<(RidgeModel, Vec<f64>, Vec<f64>)>,
    ) -> Option<(&'a [f64], &'a [f64])> {
        let pair = match f0 {
            F0Kind::None => None,
            F0Kind::Gam => gam_pack.as_ref().map(|(_, pt, pv)| (pt.as_slice(), pv.as_slice())),
            F0Kind::Ridge => ridge_pack.as_ref().map(|(_, pt, pv)| (pt.as_slice(), pv.as_slice())),
            F0Kind::HuberRidge => {
                huber_ridge_pack.as_ref().map(|(_, pt, pv)| (pt.as_slice(), pv.as_slice()))
            }
            F0Kind::LogisticRidge | F0Kind::SoftmaxRidge => {
                unreachable!("classification F0 used on regression chain")
            }
        };
        debug_assert!(f0 == F0Kind::None || pair.is_some(), "missing F0 pack for {f0:?}");
        pair
    }

    let fit_one_reg_chain = |spec: &ChainSpec,
                             fi: usize,
                             ci: usize,
                             tr_len: usize,
                             d_tr: &crate::BinnedData,
                             d_va: &crate::BinnedData,
                             y_f_tr: &[f64],
                             y_f_va: &[f64],
                             w_f_tr: Option<&[f64]>,
                             w_f_va: Option<&[f64]>,
                             gam_pack: &Option<(SplineGamModel, Vec<f64>, Vec<f64>)>,
                             ridge_pack: &Option<(RidgeModel, Vec<f64>, Vec<f64>)>,
                             huber_ridge_pack: &Option<(RidgeModel, Vec<f64>, Vec<f64>)>,
                             deadline: Option<Instant>|
     -> (f64, TailExtrapolatedModel, Vec<f64>) {
        let mut mcfg = spec.cfg.clone();
        let spec_seed_off = spec.cfg.seed.wrapping_sub(42);
        mcfg.seed = cfg
            .seed
            .wrapping_add((fi as u64 + 1) * 131)
            .wrapping_add((ci as u64) * 29)
            .wrapping_add(spec_seed_off);
        mcfg.min_data_in_leaf = mcfg.min_data_in_leaf.min((tr_len / 10).max(1));
        mcfg.min_linear_hessian = (mcfg.min_data_in_leaf as f64).clamp(4.0, 10.0);
        if ci > 0 && deadline.is_some_and(|dl| Instant::now() >= dl) {
            mcfg.max_rounds = 0;
        }

        match spec.head {
            RegHead::OrdinalGpd => {
                let loss = Loss::Ordinal(TargetBins::tail_focused(y_f_tr, &ASYM_PROBS, 2.0));
                let base_m = Model::fit_with(
                    d_tr,
                    y_f_tr,
                    FitOptions {
                        sample_weight: w_f_tr,
                        valid: Some((d_va, y_f_va)),
                        valid_weight: w_f_va,
                        deadline,
                        ..Default::default()
                    },
                    loss,
                    &mcfg,
                );
                let min_exc = (tr_len / 50).clamp(40, 250);
                let tm = TailExtrapolatedModel::fit_on_base(
                    base_m,
                    d_tr,
                    y_f_tr,
                    Some((d_va, y_f_va)),
                    min_exc,
                    mcfg.seed.wrapping_add(77),
                );
                let pv = tm.predict(d_va);
                (1.0, tm, pv)
            }
            RegHead::Tweedie(p_tenths) => {
                let power = p_tenths as f64 * 0.1;
                let y_scale = if let Some(wf) = w_f_tr {
                    let ws: f64 = wf.iter().sum();
                    (y_f_tr.iter().zip(wf).map(|(&v, &wt)| v * wt).sum::<f64>() / ws.max(1e-12))
                        .max(1e-6)
                } else {
                    (y_f_tr.iter().sum::<f64>() / y_f_tr.len().max(1) as f64).max(1e-6)
                };
                let inv_s = 1.0 / y_scale;
                let y_tr_sc: Vec<f64> = y_f_tr.iter().map(|&v| (v * inv_s).max(0.0)).collect();
                let y_va_sc: Vec<f64> = y_f_va.iter().map(|&v| (v * inv_s).max(0.0)).collect();
                let base_m = Model::fit_with(
                    d_tr,
                    &y_tr_sc,
                    FitOptions {
                        sample_weight: w_f_tr,
                        valid: Some((d_va, &y_va_sc)),
                        valid_weight: w_f_va,
                        deadline,
                        ..Default::default()
                    },
                    Loss::Tweedie { power },
                    &mcfg,
                );
                let pv: Vec<f64> = base_m.predict(d_va).into_iter().map(|v| v * y_scale).collect();
                (
                    y_scale,
                    TailExtrapolatedModel {
                        format_version: crate::ARTIFACT_FORMAT_VERSION,
                        base: base_m,
                        upper: None,
                    },
                    pv,
                )
            }
            RegHead::PseudoHuber { delta, recenter_mean } => {
                let f0_pair = resolve_reg_f0(spec.f0, gam_pack, ridge_pack, huber_ridge_pack);
                let mut base_m = Model::fit_with(
                    d_tr,
                    y_f_tr,
                    FitOptions {
                        sample_weight: w_f_tr,
                        valid: Some((d_va, y_f_va)),
                        valid_weight: w_f_va,
                        init_tr: f0_pair.map(|p| p.0),
                        init_va: f0_pair.map(|p| p.1),
                        deadline,
                        ..Default::default()
                    },
                    Loss::PseudoHuber { delta },
                    &mcfg,
                );
                if recenter_mean && !base_m.base.is_empty() {
                    let p_tr_tree = base_m.predict(d_tr);
                    let mut num = 0.0;
                    let mut den = 0.0;
                    for i in 0..y_f_tr.len() {
                        let wi = w_f_tr.map_or(1.0, |ws| ws[i].max(0.0));
                        let f0_i = f0_pair.map_or(0.0, |p| p.0[i]);
                        num += wi * (y_f_tr[i] - (f0_i + p_tr_tree[i]));
                        den += wi;
                    }
                    if den > 1e-12 {
                        base_m.base[0] += num / den;
                        base_m.compile_in_place();
                    }
                }
                let raw_va = base_m.predict(d_va);
                let pv: Vec<f64> = if let Some((_, f0_va)) = f0_pair {
                    raw_va.into_iter().zip(f0_va).map(|(r, f)| r + f).collect()
                } else {
                    raw_va
                };
                (
                    1.0,
                    TailExtrapolatedModel {
                        format_version: crate::ARTIFACT_FORMAT_VERSION,
                        base: base_m,
                        upper: None,
                    },
                    pv,
                )
            }
            RegHead::L2 => {
                let f0_pair = resolve_reg_f0(spec.f0, gam_pack, ridge_pack, huber_ridge_pack);
                let base_m = Model::fit_with(
                    d_tr,
                    y_f_tr,
                    FitOptions {
                        sample_weight: w_f_tr,
                        valid: Some((d_va, y_f_va)),
                        valid_weight: w_f_va,
                        init_tr: f0_pair.map(|p| p.0),
                        init_va: f0_pair.map(|p| p.1),
                        deadline,
                        ..Default::default()
                    },
                    Loss::L2,
                    &mcfg,
                );
                let raw_va = base_m.predict(d_va);
                let pv: Vec<f64> = if let Some((_, f0_va)) = f0_pair {
                    raw_va.into_iter().zip(f0_va).map(|(r, f)| r + f).collect()
                } else {
                    raw_va
                };
                (
                    1.0,
                    TailExtrapolatedModel {
                        format_version: crate::ARTIFACT_FORMAT_VERSION,
                        base: base_m,
                        upper: None,
                    },
                    pv,
                )
            }
        }
    };

    let mut pre_f0_opts: Vec<PreF0> = if pre_f0s.len() == folds.len() {
        pre_f0s
    } else {
        (0..folds.len()).map(|_| (None, None)).collect()
    };

    struct StagedFold {
        fi: usize,
        tr_len: usize,
        va_idx: Vec<usize>,
        fold_va_w: f64,
        ote: Option<HighCardOteEncoder>,
        binner: Binner,
        d_tr: crate::BinnedData,
        d_va: crate::BinnedData,
        y_f_tr: Vec<f64>,
        y_f_va: Vec<f64>,
        w_f_tr: Option<Vec<f64>>,
        w_f_va: Option<Vec<f64>>,
        gam_pack: Option<(SplineGamModel, Vec<f64>, Vec<f64>)>,
        ridge_pack: Option<(RidgeModel, Vec<f64>, Vec<f64>)>,
        huber_ridge_pack: Option<(RidgeModel, Vec<f64>, Vec<f64>)>,
        models: Vec<(f64, TailExtrapolatedModel)>,
        p_vas: Vec<Vec<f64>>,
    }

    let mut fold_outs: Vec<FoldFitOut> = if two_stage_best {
        // Stage A: fit folds' smoothers, binners, and base chains once.
        let run_staged = |fi: usize, ((tr_idx, va_idx), pre_f0): (&(Vec<usize>, Vec<usize>), &mut PreF0), deadline: Option<Instant>| {
            crate::with_inner_seq(fold_inner_seq, || {
                let x_f_tr0 = fold_x(fi, tr_idx, false);
                let x_f_va0 = fold_x(fi, va_idx, true);
                let y_f_tr = fold_y_tr(fi, tr_idx);
                let y_f_va = slice_vec(y_val, va_idx);
                let g_f_tr: Option<Vec<u64>> = opts.groups.map(|g| tr_idx.iter().map(|&i| g[i]).collect());
                let w_f_tr: Option<Vec<f64>> = opts.sample_weight.map(|sw| slice_vec(sw, tr_idx));
                let w_f_va: Option<Vec<f64>> = opts.sample_weight.map(|sw| slice_vec(sw, va_idx));
                let fold_va_w: f64 = w_f_va
                    .as_ref()
                    .map_or(va_idx.len() as f64, |ws| ws.iter().map(|&v| v.max(0.0)).sum());
                let f_seed = cfg.seed.wrapping_add(99 + fi as u64 * 17);
                let (ote, x_f_tr, x_f_va, cat_use) = HighCardOteEncoder::fit_transform(
                    x_f_tr0,
                    x_f_va0,
                    is_cat,
                    &high_card_mask,
                    &y_f_tr,
                    f_seed,
                );
                let skip_smooth_use = resolve_skip_smooth(opts.skip_smooth_cols, cat_use.len());
                let smooth_opts = SmoothOptions {
                    groups: g_f_tr.as_deref(),
                    sample_weight: w_f_tr.as_deref(),
                    seed: f_seed,
                    skip_cols: skip_smooth_use.as_deref(),
                };
                let gam_pack = if need_gam {
                    let gam = SplineGamModel::fit_with(&x_f_tr, &cat_use, &y_f_tr, smooth_opts);
                    let pt = gam.predict(&x_f_tr);
                    let pv = gam.predict(&x_f_va);
                    Some((gam, pt, pv))
                } else {
                    None
                };
                let ridge_pack = if need_ridge {
                    if let Some(p0) = pre_f0.0.take() {
                        Some(p0)
                    } else {
                        let rg = RidgeModel::fit_with(&x_f_tr, &cat_use, &y_f_tr, smooth_opts);
                        let pt = rg.predict(&x_f_tr);
                        let pv = rg.predict(&x_f_va);
                        Some((rg, pt, pv))
                    }
                } else {
                    None
                };
                let huber_ridge_pack = if need_huber_ridge {
                    if let Some(p0) = pre_f0.1.take() {
                        Some(p0)
                    } else {
                        let hd = resolved_huber_delta.unwrap_or(1.0);
                        let rg = RidgeModel::fit_huber_with(&x_f_tr, &cat_use, &y_f_tr, hd, smooth_opts);
                        let pt = rg.predict(&x_f_tr);
                        let pv = rg.predict(&x_f_va);
                        Some((rg, pt, pv))
                    }
                } else {
                    None
                };
                let binner = Binner::fit_with_categorical(&x_f_tr, &cat_use);
                let d_tr = binner.apply(&x_f_tr);
                let d_va = binner.apply(&x_f_va);
                drop(x_f_tr);
                drop(x_f_va);
                let mut models = Vec::with_capacity(m_cnt + 10);
                let mut p_vas = Vec::with_capacity(m_cnt + 10);
                for (ci, spec) in specs.iter().enumerate() {
                    let (os, m, pv) = fit_one_reg_chain(
                        spec,
                        fi,
                        ci,
                        tr_idx.len(),
                        &d_tr,
                        &d_va,
                        &y_f_tr,
                        &y_f_va,
                        w_f_tr.as_deref(),
                        w_f_va.as_deref(),
                        &gam_pack,
                        &ridge_pack,
                        &huber_ridge_pack,
                        deadline,
                    );
                    models.push((os, m));
                    p_vas.push(pv);
                }
                StagedFold {
                    fi,
                    tr_len: tr_idx.len(),
                    va_idx: va_idx.clone(),
                    fold_va_w,
                    ote,
                    binner,
                    d_tr,
                    d_va,
                    y_f_tr,
                    y_f_va,
                    w_f_tr,
                    w_f_va,
                    gam_pack,
                    ridge_pack,
                    huber_ridge_pack,
                    models,
                    p_vas,
                }
            })
        };
        let mut staged: Vec<StagedFold> =
            map_fold_batches(folds.iter().zip(pre_f0_opts.iter_mut()), per_batch, deadline, run_staged);

        // Measure nonlinear OOF SNR across the fitted base chains (zero extra compute).
        // Accumulate null baselines over the exact same fold validation rows as mse1/ph1.
        let mut ws_cov = 0.0;
        let mut wy_cov = 0.0;
        let mut y_cov = Vec::new();
        let mut w_cov = Vec::new();
        for fo in &staged {
            for &ri in &fo.va_idx {
                let wi = opts.sample_weight.map_or(1.0, |sw| sw[ri].max(0.0));
                ws_cov += wi;
                wy_cov += wi * y_val[ri];
                y_cov.push(y_val[ri]);
                w_cov.push(wi);
            }
        }
        let mean_y_cov = wy_cov / ws_cov.max(1e-12);
        let mut mse0 = 0.0;
        let hd_eval = resolved_huber_delta.unwrap_or(1.0);
        let loc0 = weighted_huber_location(&y_cov, opts.sample_weight.map(|_| w_cov.as_slice()), hd_eval);
        let mut ph0 = 0.0;
        for (idx, &yv) in y_cov.iter().enumerate() {
            let wi = w_cov[idx];
            mse0 += wi * (yv - mean_y_cov).powi(2);
            ph0 += wi * pseudo_huber_val(yv - loc0, hd_eval);
        }
        let mut best_base_snr = 0.0f64;
        for ci in 0..m_cnt {
            let mut mse1 = 0.0;
            let mut ph1 = 0.0;
            for fo in &staged {
                let pv = &fo.p_vas[ci];
                for (pos, &ri) in fo.va_idx.iter().enumerate() {
                    let wi = opts.sample_weight.map_or(1.0, |sw| sw[ri].max(0.0));
                    let d = pv[pos] - y_val[ri];
                    mse1 += wi * d * d;
                    ph1 += wi * pseudo_huber_val(d, hd_eval);
                }
            }
            if mse0 > 1e-12 {
                best_base_snr = best_base_snr.max((1.0 - mse1 / mse0).clamp(0.0, 1.0));
            }
            if ph0 > 1e-12 {
                best_base_snr = best_base_snr.max((1.0 - ph1 / ph0).clamp(0.0, 1.0));
            }
        }

        let band = if best_base_snr < 0.05 {
            BestLowSnrBand::LowSnrHuberOnly
        } else if best_base_snr < 0.15 {
            BestLowSnrBand::MidSnrBridge
        } else {
            BestLowSnrBand::NormalBest
        };
        let extra_specs = if deadline.is_some_and(|dl| Instant::now() >= dl) {
            Vec::new()
        } else {
            build_best_regression_extra_specs(
                &profile,
                resolved_huber_delta.unwrap_or(1.0),
                band,
            )
        };
        let ci_base = m_cnt;
        specs.extend(extra_specs);
        m_cnt = specs.len();

        // Stage B: fit Best's chosen expansion chains reusing already-prepared fold state.
        let extra_slice = &specs[ci_base..];
        if !extra_slice.is_empty() {
            let run_extra = |_: usize, fo: &mut StagedFold, deadline: Option<Instant>| {
                crate::with_inner_seq(fold_inner_seq, || {
                    for (off, spec) in extra_slice.iter().enumerate() {
                        let (os, m, pv) = fit_one_reg_chain(
                            spec,
                            fo.fi,
                            ci_base + off,
                            fo.tr_len,
                            &fo.d_tr,
                            &fo.d_va,
                            &fo.y_f_tr,
                            &fo.y_f_va,
                            fo.w_f_tr.as_deref(),
                            fo.w_f_va.as_deref(),
                            &fo.gam_pack,
                            &fo.ridge_pack,
                            &fo.huber_ridge_pack,
                            deadline,
                        );
                        fo.models.push((os, m));
                        fo.p_vas.push(pv);
                    }
                });
            };
            map_fold_batches(&mut staged, per_batch, deadline, run_extra);
        }

        staged
            .into_iter()
            .map(|fo| {
                (
                    fo.va_idx,
                    fo.fold_va_w,
                    fo.ote,
                    fo.binner,
                    fo.gam_pack.map(|(g, _, _)| g),
                    fo.ridge_pack.map(|(r, _, _)| r),
                    fo.huber_ridge_pack.map(|(r, _, _)| r),
                    None,
                    None,
                    fo.models,
                    fo.p_vas,
                )
            })
            .collect()
    } else {
        let run_fold = |fi: usize, ((tr_idx, va_idx), pre_f0): (&(Vec<usize>, Vec<usize>), &mut PreF0), deadline: Option<Instant>| {
            crate::with_inner_seq(fold_inner_seq, || {
                let x_f_tr0 = fold_x(fi, tr_idx, false);
                let x_f_va0 = fold_x(fi, va_idx, true);
                let y_f_tr = fold_y_tr(fi, tr_idx);
                let y_f_va = slice_vec(y_val, va_idx);
                let g_f_tr: Option<Vec<u64>> = opts.groups.map(|g| tr_idx.iter().map(|&i| g[i]).collect());
                let w_f_tr: Option<Vec<f64>> = opts.sample_weight.map(|sw| slice_vec(sw, tr_idx));
                let w_f_va: Option<Vec<f64>> = opts.sample_weight.map(|sw| slice_vec(sw, va_idx));
                let fold_va_w: f64 = w_f_va
                    .as_ref()
                    .map_or(va_idx.len() as f64, |ws| ws.iter().map(|&v| v.max(0.0)).sum());
                let f_seed = cfg.seed.wrapping_add(99 + fi as u64 * 17);

                let (ote, x_f_tr, x_f_va, cat_use) = HighCardOteEncoder::fit_transform(
                    x_f_tr0,
                    x_f_va0,
                    is_cat,
                    &high_card_mask,
                    &y_f_tr,
                    f_seed,
                );

                let skip_smooth_use = resolve_skip_smooth(opts.skip_smooth_cols, cat_use.len());
                let smooth_opts = SmoothOptions {
                    groups: g_f_tr.as_deref(),
                    sample_weight: w_f_tr.as_deref(),
                    seed: f_seed,
                    skip_cols: skip_smooth_use.as_deref(),
                };
                let gam_pack = if need_gam {
                    let gam = SplineGamModel::fit_with(&x_f_tr, &cat_use, &y_f_tr, smooth_opts);
                    let pt = gam.predict(&x_f_tr);
                    let pv = gam.predict(&x_f_va);
                    Some((gam, pt, pv))
                } else {
                    None
                };
                let ridge_pack = if need_ridge {
                    if let Some(p0) = pre_f0.0.take() {
                        Some(p0)
                    } else {
                        let rg = RidgeModel::fit_with(&x_f_tr, &cat_use, &y_f_tr, smooth_opts);
                        let pt = rg.predict(&x_f_tr);
                        let pv = rg.predict(&x_f_va);
                        Some((rg, pt, pv))
                    }
                } else {
                    None
                };
                let huber_ridge_pack = if need_huber_ridge {
                    if let Some(p0) = pre_f0.1.take() {
                        Some(p0)
                    } else {
                        let hd = resolved_huber_delta.unwrap_or(1.0);
                        let rg = RidgeModel::fit_huber_with(&x_f_tr, &cat_use, &y_f_tr, hd, smooth_opts);
                        let pt = rg.predict(&x_f_tr);
                        let pv = rg.predict(&x_f_va);
                        Some((rg, pt, pv))
                    }
                } else {
                    None
                };
                let logreg_pack = if need_logreg {
                    let lrm = LogisticRidgeModel::fit_with(&x_f_tr, &cat_use, &y_f_tr, true, smooth_opts);
                    let lt = lrm.predict_logits(&x_f_tr);
                    let lv = lrm.predict_logits(&x_f_va);
                    Some((lrm, lt, lv))
                } else {
                    None
                };
                let softmax_pack = if need_softmax_ridge {
                    if let Task::Multiclass { n_classes } = cfg.task {
                        let sm = SoftmaxRidgeModel::fit_with(
                            &x_f_tr,
                            &cat_use,
                            &y_f_tr,
                            n_classes,
                            smooth_opts,
                        );
                        let lt = sm.predict_logits(&x_f_tr);
                        let lv = sm.predict_logits(&x_f_va);
                        Some((sm, lt, lv))
                    } else {
                        None
                    }
                } else {
                    None
                };

                let binner = Binner::fit_with_categorical(&x_f_tr, &cat_use);
                let d_tr = binner.apply(&x_f_tr);
                let d_va = binner.apply(&x_f_va);
                drop(x_f_tr);
                drop(x_f_va);

                let cls_base_h = match cfg.task {
                    Task::Regression => 1.0,
                    Task::Binary => {
                        let pos = y_f_tr.iter().filter(|&&v| v > 0.5).count() as f64;
                        let p_bar = (pos / y_f_tr.len().max(1) as f64).clamp(0.01, 0.99);
                        p_bar * (1.0 - p_bar)
                    }
                    Task::Multiclass { n_classes } => (2.0 / n_classes.max(2) as f64).min(0.5),
                };

                let mut models = Vec::with_capacity(m_cnt);
                let mut p_vas = Vec::with_capacity(m_cnt);

                for (ci, spec) in specs.iter().enumerate() {
                    let (out_scale, model, p_va) = if cfg.task == Task::Regression {
                        fit_one_reg_chain(
                            spec,
                            fi,
                            ci,
                            tr_idx.len(),
                            &d_tr,
                            &d_va,
                            &y_f_tr,
                            &y_f_va,
                            w_f_tr.as_deref(),
                            w_f_va.as_deref(),
                            &gam_pack,
                            &ridge_pack,
                            &huber_ridge_pack,
                            deadline,
                        )
                    } else {
                        let mut mcfg = spec.cfg.clone();
                        mcfg.seed = cfg
                            .seed
                            .wrapping_add((fi as u64 + 1) * 131)
                            .wrapping_add((ci as u64) * 29);
                        mcfg.min_data_in_leaf = mcfg.min_data_in_leaf.min((tr_idx.len() / 10).max(1));
                        mcfg.min_linear_hessian =
                            (mcfg.min_data_in_leaf as f64 * cls_base_h * 2.0).clamp(2.0, 10.0);
                        if ci > 0 && deadline.is_some_and(|dl| Instant::now() >= dl) {
                            mcfg.max_rounds = 0;
                        }
                        match cfg.task {
                            Task::Binary => {
                                if let (F0Kind::LogisticRidge, Some((_, lt, lv))) = (spec.f0, &logreg_pack) {
                                    let base_m = Model::fit_with(
                                        &d_tr,
                                        &y_f_tr,
                                        FitOptions {
                                            sample_weight: w_f_tr.as_deref(),
                                            valid: Some((&d_va, &y_f_va)),
                                            valid_weight: w_f_va.as_deref(),
                                            init_tr: Some(lt),
                                            init_va: Some(lv),
                                            deadline,
                                            ..Default::default()
                                        },
                                        Loss::BinaryLogLoss,
                                        &mcfg,
                                    );
                                    let pv: Vec<f64> = base_m
                                        .predict_raw(&d_va)
                                        .into_iter()
                                        .zip(lv)
                                        .map(|(r, f)| 1.0 / (1.0 + (-(r + f)).exp()))
                                        .collect();
                                    (
                                        1.0,
                                        TailExtrapolatedModel {
                                            format_version: crate::ARTIFACT_FORMAT_VERSION,
                                            base: base_m,
                                            upper: None,
                                        },
                                        pv,
                                    )
                                } else {
                                    let base_m = Model::fit_with(
                                        &d_tr,
                                        &y_f_tr,
                                        FitOptions {
                                            sample_weight: w_f_tr.as_deref(),
                                            valid: Some((&d_va, &y_f_va)),
                                            valid_weight: w_f_va.as_deref(),
                                            deadline,
                                            ..Default::default()
                                        },
                                        Loss::BinaryLogLoss,
                                        &mcfg,
                                    );
                                    let pv = base_m.predict(&d_va);
                                    (
                                        1.0,
                                        TailExtrapolatedModel {
                                            format_version: crate::ARTIFACT_FORMAT_VERSION,
                                            base: base_m,
                                            upper: None,
                                        },
                                        pv,
                                    )
                                }
                            }
                            Task::Multiclass { n_classes } => {
                                if let (F0Kind::SoftmaxRidge, Some((_, lt, lv))) = (spec.f0, &softmax_pack) {
                                    let base_m = Model::fit_with(
                                        &d_tr,
                                        &y_f_tr,
                                        FitOptions {
                                            sample_weight: w_f_tr.as_deref(),
                                            valid: Some((&d_va, &y_f_va)),
                                            valid_weight: w_f_va.as_deref(),
                                            init_tr: Some(lt),
                                            init_va: Some(lv),
                                            deadline,
                                            ..Default::default()
                                        },
                                        Loss::Multiclass { n_classes },
                                        &mcfg,
                                    );
                                    let rv = base_m.predict_raw(&d_va);
                                    let comb: Vec<f64> = rv.into_iter().zip(lv).map(|(r, f)| r + f).collect();
                                    (
                                        1.0,
                                        TailExtrapolatedModel {
                                            format_version: crate::ARTIFACT_FORMAT_VERSION,
                                            base: base_m,
                                            upper: None,
                                        },
                                        comb,
                                    )
                                } else {
                                    let base_m = Model::fit_with(
                                        &d_tr,
                                        &y_f_tr,
                                        FitOptions {
                                            sample_weight: w_f_tr.as_deref(),
                                            valid: Some((&d_va, &y_f_va)),
                                            valid_weight: w_f_va.as_deref(),
                                            deadline,
                                            ..Default::default()
                                        },
                                        Loss::Multiclass { n_classes },
                                        &mcfg,
                                    );
                                    let rv = base_m.predict_raw(&d_va);
                                    (
                                        1.0,
                                        TailExtrapolatedModel {
                                            format_version: crate::ARTIFACT_FORMAT_VERSION,
                                            base: base_m,
                                            upper: None,
                                        },
                                        rv,
                                    )
                                }
                            }
                            Task::Regression => unreachable!(),
                        }
                    };
                    models.push((out_scale, model));
                    p_vas.push(p_va);
                }

                (
                    va_idx.clone(),
                    fold_va_w,
                    ote,
                    binner,
                    gam_pack.map(|(g, _, _)| g),
                    ridge_pack.map(|(r, _, _)| r),
                    huber_ridge_pack.map(|(r, _, _)| r),
                    logreg_pack.map(|(l, _, _)| l),
                    softmax_pack.map(|(s, _, _)| s),
                    models,
                    p_vas,
                )
            })
        };
        map_fold_batches(folds.iter().zip(pre_f0_opts.iter_mut()), per_batch, deadline, run_fold)
    };

    // Exact K-fold pooled OOF backward-scan prefix truncation for Fast and Standard regression
    // (AutoMode::Best stays untouched unless pruning is explicitly enabled).
    if cfg.task == Task::Regression
        && (cfg.mode == AutoMode::Fast || cfg.prune_oof_rel_tol.is_some())
        && !fold_outs.is_empty()
    {
        const TRUNC_EPS_REL: f64 = 0.0015;
        const TRUNC_EPS_LIFT: f64 = 0.005;
        let mut w_cov_tot = 0.0;
        let mut wy_cov = 0.0;
        for i in 0..n {
            if oof_covered[i] {
                let wi = opts.sample_weight.map_or(1.0, |sw| sw[i].max(0.0));
                w_cov_tot += wi;
                wy_cov += wi * y_val[i];
            }
        }
        let w_cov_tot = w_cov_tot.max(1e-12);
        let y_mean = wy_cov / w_cov_tot;
        let mut l2_num = 0.0;
        for i in 0..n {
            if oof_covered[i] {
                let wi = opts.sample_weight.map_or(1.0, |sw| sw[i].max(0.0));
                l2_num += wi * 0.5 * (y_val[i] - y_mean).powi(2);
            }
        }
        let l2_null = l2_num / w_cov_tot;
        let fold_weights: Vec<f64> = fold_outs.iter().map(|fo| fo.1).collect();
        let mut r_caps: Vec<Option<usize>> = vec![None; m_cnt];
        for ci in 0..m_cnt {
            // Skip recentered PseudoHuber or 0-tree chains from prefix truncation so mean-shift stays exact.
            if matches!(specs[ci].head, RegHead::PseudoHuber { recenter_mean: true, .. })
                || specs[ci].cfg.max_rounds == 0
            {
                continue;
            }
            let curves: Vec<&[f64]> = fold_outs
                .iter()
                .map(|fo| fo.9[ci].1.base.val_loss_curve.as_slice())
                .collect();
            let null_ov = if specs[ci].head == RegHead::L2 { Some(l2_null) } else { None };
            r_caps[ci] = pooled_oof_truncation_round(&curves, &fold_weights, null_ov, TRUNC_EPS_REL, TRUNC_EPS_LIFT);
        }
        if r_caps.iter().any(Option::is_some) {
            let specs_ref = &specs;
            let r_caps_ref = &r_caps;
            debug_assert_eq!(fold_outs.len(), folds.len());
            fold_outs.par_iter_mut().enumerate().for_each(|(fi, (va_idx, _, ote, binner, gam, ridge, hridge, _, _, models, p_vas))| {
                let any_fold_trunc = (0..m_cnt).any(|ci| {
                    r_caps_ref[ci].is_some_and(|cap| models[ci].1.base.trees.len() > cap)
                });
                if !any_fold_trunc {
                    return;
                }
                let x_va = fold_x(fi, va_idx, true);
                let x_va_slices: Vec<&[f64]> = x_va.iter().map(Vec::as_slice).collect();
                let x_va_cows;
                let x_va_slices_owned: Vec<&[f64]>;
                let x_va_use: &[&[f64]] = if let Some(ref enc) = *ote {
                    x_va_cows = enc.transform_cols(&x_va_slices);
                    x_va_slices_owned = x_va_cows.iter().map(|c| c.as_ref()).collect();
                    &x_va_slices_owned
                } else {
                    &x_va_slices
                };
                let d_va = binner.apply_predict_cols(x_va_use, None, None);
                let gam_p = gam.as_ref().map(|g| g.predict_cols(x_va_use));
                let rg_p = ridge.as_ref().map(|r| r.predict_cols(x_va_use));
                let hrg_p = hridge.as_ref().map(|r| r.predict_cols(x_va_use));
                for ci in 0..m_cnt {
                    if let Some(cap) = r_caps_ref[ci] {
                        if models[ci].1.base.trees.len() > cap {
                            models[ci].1.base.trees.truncate(cap);
                            models[ci].1.base.compile_in_place();
                            let (out_scale, ref m) = models[ci];
                            let raw = m.predict(&d_va);
                            p_vas[ci] = match (specs_ref[ci].f0, &gam_p, &rg_p, &hrg_p) {
                                (F0Kind::Gam, Some(f0), _, _)
                                | (F0Kind::Ridge, _, Some(f0), _)
                                | (F0Kind::HuberRidge, _, _, Some(f0)) => {
                                    raw.into_iter().zip(f0).map(|(r, f)| r * out_scale + f).collect()
                                }
                                _ => raw.into_iter().map(|r| r * out_scale).collect(),
                            };
                        }
                    }
                }
            });
        }
    }

    let mut all_oofs: Vec<Vec<f64>> = vec![vec![0.0; n * w]; m_cnt];
    for (va_idx, _, _, _, _, _, _, _, _, _, p_vas) in &fold_outs {
        for ci in 0..m_cnt {
            for (pos, &ri) in va_idx.iter().enumerate() {
                all_oofs[ci][ri * w..(ri + 1) * w]
                    .copy_from_slice(&p_vas[ci][pos * w..(pos + 1) * w]);
            }
        }
    }

    let covered_idx: Vec<usize> = (0..n).filter(|&i| oof_covered[i]).collect();
    let full_coverage = covered_idx.len() == n;
    let y_cov_owned;
    let y_eval: &[f64] = if full_coverage {
        y_val
    } else {
        y_cov_owned = covered_idx.iter().map(|&i| y_val[i]).collect::<Vec<f64>>();
        &y_cov_owned
    };
    let w_cov_owned;
    let w_eval: Option<&[f64]> = match opts.sample_weight {
        None => None,
        Some(sw) if full_coverage => Some(sw),
        Some(sw) => {
            w_cov_owned = covered_idx.iter().map(|&i| sw[i]).collect::<Vec<f64>>();
            Some(&w_cov_owned)
        }
    };
    let oofs_cov_owned;
    let oofs_eval: &[Vec<f64>] = if full_coverage {
        &all_oofs
    } else {
        oofs_cov_owned = all_oofs
            .iter()
            .map(|oof_c| {
                let mut v = Vec::with_capacity(covered_idx.len() * w);
                for &ri in &covered_idx {
                    v.extend_from_slice(&oof_c[ri * w..(ri + 1) * w]);
                }
                v
            })
            .collect::<Vec<Vec<f64>>>();
        &oofs_cov_owned
    };

    let chain_costs: Vec<f64> = (0..m_cnt)
        .map(|ci| {
            fold_outs
                .iter()
                .map(|fo| fo.9[ci].1.compiled_predict_cost())
                .sum()
        })
        .collect();
    let fams: Vec<&str> = specs.iter().map(|s| s.head.family()).collect();
    let ph_stack_delta: Option<f64> = if cfg.task == Task::Regression
        && (matches!(cfg.regression_loss, RegressionLoss::PseudoHuber { .. }) || signed_heavy_hi_snr)
    {
        resolved_huber_delta
    } else {
        None
    };

    let (weights, ens_oof_eval, oof_error, temp) = match cfg.task {
        Task::Multiclass { n_classes } => {
            if m_cnt == 1 {
                let (t_cal, err) = fit_oof_temperature_ge1(y_eval, &oofs_eval[0], n_classes, w_eval);
                let probs = softmax_scaled(&oofs_eval[0], n_classes, 1.0 / t_cal);
                (vec![1.0], probs, err, t_cal)
            } else {
                let (mut wts, mut ens_logits, raw_err) =
                    caruana_select_mc_logits(y_eval, oofs_eval, n_classes, cfg.ensemble_steps, w_eval);
                if let Some(eps) = cfg.prune_oof_rel_tol {
                    if let Some((pw, pl, _)) = prune_chains_cost_aware(
                        y_eval, oofs_eval, &fams, &chain_costs, &wts, raw_err, cfg, eps, w_eval, None,
                    ) {
                        wts = pw;
                        ens_logits = pl;
                    }
                }
                let (t_cal, err) = fit_oof_temperature_ge1(y_eval, &ens_logits, n_classes, w_eval);
                let probs = softmax_scaled(&ens_logits, n_classes, 1.0 / t_cal);
                (wts, probs, err, t_cal)
            }
        }
        Task::Regression => {
            if m_cnt == 1 {
                let err = eval_task_error_weighted(y_eval, &oofs_eval[0], cfg, w_eval, ph_stack_delta);
                (vec![1.0], oofs_eval[0].clone(), err, 1.0)
            } else {
                let (mut wts, mut ens_oof_e, mut err) =
                    select_regression_weights(y_eval, oofs_eval, &fams, cfg, w_eval, ph_stack_delta);
                if let Some(eps) = cfg.prune_oof_rel_tol {
                    if let Some((pw, pe, perr)) = prune_chains_cost_aware(
                        y_eval, oofs_eval, &fams, &chain_costs, &wts, err, cfg, eps, w_eval, ph_stack_delta,
                    ) {
                        wts = pw;
                        ens_oof_e = pe;
                        err = perr;
                    }
                }
                (wts, ens_oof_e, err, 1.0)
            }
        }
        Task::Binary => {
            if m_cnt == 1 {
                let err = eval_task_error_weighted(y_eval, &oofs_eval[0], cfg, w_eval, None);
                (vec![1.0], oofs_eval[0].clone(), err, 1.0)
            } else {
                let (mut wts, mut ens_oof_e, mut err) = caruana_select(y_eval, oofs_eval, cfg, w_eval);
                if let Some(eps) = cfg.prune_oof_rel_tol {
                    if let Some((pw, pe, perr)) = prune_chains_cost_aware(
                        y_eval, oofs_eval, &fams, &chain_costs, &wts, err, cfg, eps, w_eval, None,
                    ) {
                        wts = pw;
                        ens_oof_e = pe;
                        err = perr;
                    }
                }
                (wts, ens_oof_e, err, 1.0)
            }
        }
    };

    let oof_cal_slope = if cfg.task == Task::Regression {
        compute_oof_cal_slope(y_eval, &ens_oof_eval, w_eval)
    } else {
        None
    };

    let ens_oof = if full_coverage {
        ens_oof_eval
    } else {
        let mut full = vec![0.0; n * w];
        for (pos, &ri) in covered_idx.iter().enumerate() {
            full[ri * w..(ri + 1) * w].copy_from_slice(&ens_oof_eval[pos * w..(pos + 1) * w]);
        }
        full
    };

    let mut selected_configs = Vec::new();
    let mut chain_summaries = Vec::new();
    let mut keep_gam = false;
    let mut keep_ridge = false;
    let mut keep_huber_ridge = false;
    let mut keep_logreg = false;
    let mut keep_softmax_ridge = false;
    for (ci, &wt) in weights.iter().enumerate() {
        if wt > 0.0 {
            let spec = &specs[ci];
            let name = resolved_chain_name(spec);
            selected_configs.push((name.clone(), wt));
            let f0_s = match spec.f0 {
                F0Kind::None => "none",
                F0Kind::Gam => {
                    keep_gam = true;
                    "gam"
                }
                F0Kind::Ridge => {
                    keep_ridge = true;
                    "ridge"
                }
                F0Kind::HuberRidge => {
                    keep_huber_ridge = true;
                    "huber_ridge"
                }
                F0Kind::LogisticRidge => {
                    keep_logreg = true;
                    "logreg"
                }
                F0Kind::SoftmaxRidge => {
                    keep_softmax_ridge = true;
                    "softmax_ridge"
                }
            };
            let loss_s = match cfg.task {
                Task::Regression => match spec.head {
                    RegHead::L2 => "l2".to_owned(),
                    RegHead::PseudoHuber { delta, recenter_mean } => {
                        if recenter_mean {
                            format!("pseudo_huber(delta={delta:.4},mean_shift)")
                        } else {
                            format!("pseudo_huber(delta={delta:.4})")
                        }
                    }
                    RegHead::OrdinalGpd => "ordinal_gpd".to_owned(),
                    RegHead::Tweedie(p10) => format!("tweedie(p={:.1})", p10 as f64 * 0.1),
                },
                Task::Binary => "binary_logloss".to_owned(),
                Task::Multiclass { .. } => "multiclass_logloss".to_owned(),
            };
            let (max_leaves, max_depth) = match spec.cfg.tree_type {
                TreeType::LeafWise { max_leaves, max_depth } => (max_leaves, max_depth),
                TreeType::Oblivious { depth } => (1usize << depth, depth),
            };
            let rounds: Vec<usize> = fold_outs.iter().map(|fo| fo.9[ci].1.base.trees.len()).collect();
            let min_r = rounds.iter().copied().min().unwrap_or(0);
            let max_r = rounds.iter().copied().max().unwrap_or(0);
            let mean_r = rounds.iter().sum::<usize>() as f64 / rounds.len().max(1) as f64;
            let f0_mean_lam = match spec.f0 {
                F0Kind::Ridge => {
                    let lams: Vec<f64> = fold_outs
                        .iter()
                        .filter_map(|fo| fo.5.as_ref().map(|r| r.best_lam))
                        .filter(|v| v.is_finite())
                        .collect();
                    (!lams.is_empty()).then(|| lams.iter().sum::<f64>() / lams.len() as f64)
                }
                F0Kind::HuberRidge => {
                    let lams: Vec<f64> = fold_outs
                        .iter()
                        .filter_map(|fo| fo.6.as_ref().map(|r| r.best_lam))
                        .filter(|v| v.is_finite())
                        .collect();
                    (!lams.is_empty()).then(|| lams.iter().sum::<f64>() / lams.len() as f64)
                }
                _ => None,
            };
            chain_summaries.push(ChainSummary {
                name,
                family: spec.head.family().to_owned(),
                weight: wt,
                f0: f0_s.to_owned(),
                loss: loss_s,
                max_leaves,
                max_depth,
                lr: spec.cfg.lr,
                lambda_l2: spec.cfg.lambda_l2,
                min_child_weight: spec.cfg.min_child_weight,
                min_data_in_leaf: spec.cfg.min_data_in_leaf,
                mean_rounds: mean_r,
                min_rounds: min_r,
                max_rounds: max_r,
                f0_mean_lam,
            });
        }
    }

    let mut full_refit_discarded = false;
    let fold_groups: Vec<FoldGroup> = {
        // When custom folds do not cover 100% of rows in training or have strongly unequal
        // training sizes (e.g. expanding-window temporal folds), averaging the K CV fold models
        // leaves the latest chunk out of every training set and gives stale early-prefix folds
        // equal weight. Refit the OOF-selected chains and weights once on 100% of the data using
        // the round counts learned by the largest CV folds, committing only if every refit chain
        // completes its planned rounds without deadline truncation.
        let wants_full_refit = if custom_folds && !fold_outs.is_empty() {
            let mut tr_counts = vec![0usize; n];
            let mut min_tr = usize::MAX;
            let mut max_tr = 0usize;
            for (tr_idx, _) in folds {
                min_tr = min_tr.min(tr_idx.len());
                max_tr = max_tr.max(tr_idx.len());
                for &i in tr_idx {
                    tr_counts[i] += 1;
                }
            }
            tr_counts.iter().any(|&c| c == 0) || min_tr * 4 < max_tr * 3
        } else {
            false
        };
        let needs_full_refit = if wants_full_refit && deadline.is_some_and(|dl| Instant::now() >= dl) {
            full_refit_discarded = true;
            false
        } else {
            wants_full_refit
        };

        let refit_fg: Option<FoldGroup> = if needs_full_refit {
            let x_full0: Vec<Vec<f64>> = x_tr.iter().map(|s| s.to_vec()).collect();
            let x_empty0: Vec<Vec<f64>> = vec![Vec::new(); k];
            let f_seed = cfg.seed.wrapping_add(7919);
            let (ote, x_full, _, cat_use) = HighCardOteEncoder::fit_transform(
                x_full0,
                x_empty0,
                is_cat,
                &high_card_mask,
                y_tr,
                f_seed,
            );
            let skip_smooth_use = resolve_skip_smooth(opts.skip_smooth_cols, cat_use.len());
            let smooth_opts = SmoothOptions {
                groups: opts.groups,
                sample_weight: opts.sample_weight,
                seed: f_seed,
                skip_cols: skip_smooth_use.as_deref(),
            };
            let gam_pack = if keep_gam {
                let gam = SplineGamModel::fit_with(&x_full, &cat_use, y_tr, smooth_opts);
                let pt = gam.predict(&x_full);
                Some((gam, pt, Vec::new()))
            } else {
                None
            };
            let ridge_pack = if keep_ridge {
                let rg = RidgeModel::fit_with(&x_full, &cat_use, y_tr, smooth_opts);
                let pt = rg.predict(&x_full);
                Some((rg, pt, Vec::new()))
            } else {
                None
            };
            let huber_ridge_pack = if keep_huber_ridge {
                let hd = resolved_huber_delta.unwrap_or(1.0);
                let rg = RidgeModel::fit_huber_with(&x_full, &cat_use, y_tr, hd, smooth_opts);
                let pt = rg.predict(&x_full);
                Some((rg, pt, Vec::new()))
            } else {
                None
            };
            let logreg_pack = if keep_logreg {
                let lr_m = LogisticRidgeModel::fit_with(&x_full, &cat_use, y_tr, true, smooth_opts);
                let pt = lr_m.predict_logits(&x_full);
                Some((lr_m, pt, Vec::<f64>::new()))
            } else {
                None
            };
            let softmax_pack = if keep_softmax_ridge {
                if let Task::Multiclass { n_classes } = cfg.task {
                    let sm = SoftmaxRidgeModel::fit_with(&x_full, &cat_use, y_tr, n_classes, smooth_opts);
                    let pt = sm.predict_logits(&x_full);
                    Some((sm, pt, Vec::<f64>::new()))
                } else {
                    None
                }
            } else {
                None
            };

            let binner = Binner::fit_with_categorical(&x_full, &cat_use);
            let d_full = binner.apply(&x_full);
            drop(x_full);
            let cls_base_h = match cfg.task {
                Task::Regression => 1.0,
                Task::Binary => {
                    let pos = y_tr.iter().filter(|&&v| v > 0.5).count() as f64;
                    let p_bar = (pos / y_tr.len().max(1) as f64).clamp(0.01, 0.99);
                    p_bar * (1.0 - p_bar)
                }
                Task::Multiclass { n_classes } => (2.0 / n_classes.max(2) as f64).min(0.5),
            };

            // Rank folds by training size so expanding-window refits use the round count
            // calibrated on the largest folds rather than tiny early prefixes.
            let mut fold_order: Vec<(usize, usize)> = folds.iter().enumerate().map(|(fi, (tr, _))| (fi, tr.len())).collect();
            fold_order.sort_by_key(|&(_, len)| len);
            let top_half = &fold_order[fold_order.len() / 2..];

            let kept_indices: Vec<usize> = (0..m_cnt).filter(|&ci| weights[ci] > 0.0).collect();
            let (refit_rounds, kept_models): (Vec<(usize, usize)>, Vec<(f64, F0Kind, f64, TailExtrapolatedModel)>) = kept_indices
                .par_iter()
                .map(|&ci| {
                    let spec = &specs[ci];
                    let mut mcfg = spec.cfg.clone();
                    let spec_seed_off = spec.cfg.seed.wrapping_sub(42);
                    mcfg.seed = cfg.seed.wrapping_add((ci as u64) * 29).wrapping_add(spec_seed_off);
                    let mean_top_r = top_half
                        .iter()
                        .map(|&(fi, _)| fold_outs[fi].9[ci].1.base.trees.len())
                        .sum::<usize>() as f64
                        / top_half.len().max(1) as f64;
                    let refit_r = if spec.cfg.max_rounds == 0 {
                        0
                    } else {
                        (mean_top_r.round() as usize).min(spec.cfg.max_rounds)
                    };
                    mcfg.max_rounds = refit_r;
                    mcfg.patience = refit_r.max(1);

                    let (out_scale, model) = if cfg.task == Task::Regression {
                        mcfg.min_data_in_leaf = mcfg.min_data_in_leaf.min((n / 10).max(1));
                        mcfg.min_linear_hessian = (mcfg.min_data_in_leaf as f64).clamp(4.0, 10.0);
                        match spec.head {
                            RegHead::OrdinalGpd => {
                                let loss = Loss::Ordinal(TargetBins::tail_focused(y_tr, &ASYM_PROBS, 2.0));
                                let base_m = Model::fit_with(
                                    &d_full,
                                    y_tr,
                                    FitOptions {
                                        sample_weight: opts.sample_weight,
                                        deadline,
                                        ..Default::default()
                                    },
                                    loss,
                                    &mcfg,
                                );
                                let min_exc = (n / 50).clamp(40, 250);
                                let tm = TailExtrapolatedModel::fit_on_base(
                                    base_m,
                                    &d_full,
                                    y_tr,
                                    None,
                                    min_exc,
                                    mcfg.seed,
                                );
                                (1.0, tm)
                            }
                            RegHead::Tweedie(p_tenths) => {
                                let power = p_tenths as f64 * 0.1;
                                let y_scale = if let Some(wf) = opts.sample_weight {
                                    let ws: f64 = wf.iter().sum();
                                    (y_tr.iter().zip(wf).map(|(&v, &wt)| v * wt).sum::<f64>() / ws.max(1e-12)).max(1e-6)
                                } else {
                                    (y_tr.iter().sum::<f64>() / y_tr.len().max(1) as f64).max(1e-6)
                                };
                                let inv_s = 1.0 / y_scale;
                                let y_tr_sc: Vec<f64> = y_tr.iter().map(|&v| (v * inv_s).max(0.0)).collect();
                                let base_m = Model::fit_with(
                                    &d_full,
                                    &y_tr_sc,
                                    FitOptions {
                                        sample_weight: opts.sample_weight,
                                        deadline,
                                        ..Default::default()
                                    },
                                    Loss::Tweedie { power },
                                    &mcfg,
                                );
                                (
                                    y_scale,
                                    TailExtrapolatedModel {
                                        format_version: crate::ARTIFACT_FORMAT_VERSION,
                                        base: base_m,
                                        upper: None,
                                    },
                                )
                            }
                            RegHead::PseudoHuber { delta, recenter_mean } => {
                                let f0_tr = resolve_reg_f0(spec.f0, &gam_pack, &ridge_pack, &huber_ridge_pack).map(|p| p.0);
                                let mut base_m = Model::fit_with(
                                    &d_full,
                                    y_tr,
                                    FitOptions {
                                        sample_weight: opts.sample_weight,
                                        init_tr: f0_tr,
                                        deadline,
                                        ..Default::default()
                                    },
                                    Loss::PseudoHuber { delta },
                                    &mcfg,
                                );
                                if recenter_mean && !base_m.base.is_empty() {
                                    let p_tr_tree = base_m.predict(&d_full);
                                    let mut num = 0.0;
                                    let mut den = 0.0;
                                    for i in 0..y_tr.len() {
                                        let wi = opts.sample_weight.map_or(1.0, |ws| ws[i].max(0.0));
                                        let f0_i = f0_tr.map_or(0.0, |p| p[i]);
                                        num += wi * (y_tr[i] - (f0_i + p_tr_tree[i]));
                                        den += wi;
                                    }
                                    if den > 1e-12 {
                                        base_m.base[0] += num / den;
                                        base_m.compile_in_place();
                                    }
                                }
                                (
                                    1.0,
                                    TailExtrapolatedModel {
                                        format_version: crate::ARTIFACT_FORMAT_VERSION,
                                        base: base_m,
                                        upper: None,
                                    },
                                )
                            }
                            RegHead::L2 => {
                                let f0_tr = resolve_reg_f0(spec.f0, &gam_pack, &ridge_pack, &huber_ridge_pack).map(|p| p.0);
                                let base_m = Model::fit_with(
                                    &d_full,
                                    y_tr,
                                    FitOptions {
                                        sample_weight: opts.sample_weight,
                                        init_tr: f0_tr,
                                        deadline,
                                        ..Default::default()
                                    },
                                    Loss::L2,
                                    &mcfg,
                                );
                                (
                                    1.0,
                                    TailExtrapolatedModel {
                                        format_version: crate::ARTIFACT_FORMAT_VERSION,
                                        base: base_m,
                                        upper: None,
                                    },
                                )
                            }
                        }
                    } else {
                        mcfg.min_data_in_leaf = mcfg.min_data_in_leaf.min((n / 10).max(1));
                        mcfg.min_linear_hessian = (mcfg.min_data_in_leaf as f64 * cls_base_h * 2.0).clamp(2.0, 10.0);
                        match cfg.task {
                            Task::Binary => {
                                let f0_tr = if let (F0Kind::LogisticRidge, Some((_, lt, _))) = (spec.f0, &logreg_pack) {
                                    Some(lt.as_slice())
                                } else {
                                    None
                                };
                                let base_m = Model::fit_with(
                                    &d_full,
                                    y_tr,
                                    FitOptions {
                                        sample_weight: opts.sample_weight,
                                        init_tr: f0_tr,
                                        deadline,
                                        ..Default::default()
                                    },
                                    Loss::BinaryLogLoss,
                                    &mcfg,
                                );
                                (
                                    1.0,
                                    TailExtrapolatedModel {
                                        format_version: crate::ARTIFACT_FORMAT_VERSION,
                                        base: base_m,
                                        upper: None,
                                    },
                                )
                            }
                            Task::Multiclass { n_classes } => {
                                let f0_tr = if let (F0Kind::SoftmaxRidge, Some((_, lt, _))) = (spec.f0, &softmax_pack) {
                                    Some(lt.as_slice())
                                } else {
                                    None
                                };
                                let base_m = Model::fit_with(
                                    &d_full,
                                    y_tr,
                                    FitOptions {
                                        sample_weight: opts.sample_weight,
                                        init_tr: f0_tr,
                                        deadline,
                                        ..Default::default()
                                    },
                                    Loss::Multiclass { n_classes },
                                    &mcfg,
                                );
                                (
                                    1.0,
                                    TailExtrapolatedModel {
                                        format_version: crate::ARTIFACT_FORMAT_VERSION,
                                        base: base_m,
                                        upper: None,
                                    },
                                )
                            }
                            Task::Regression => unreachable!(),
                        }
                    };
                    ((refit_r, model.base.trees.len()), (weights[ci], spec.f0, out_scale, model))
                })
                .unzip();

            if refit_commit_allowed(&refit_rounds) {
                let mut fg = FoldGroup {
                    ote,
                    binner,
                    gam: gam_pack.map(|(g, _, _)| g),
                    ridge: ridge_pack.map(|(r, _, _)| r),
                    huber_ridge: huber_ridge_pack.map(|(r, _, _)| r),
                    logreg: logreg_pack.map(|(l, _, _)| l),
                    softmax_ridge: softmax_pack.map(|(s, _, _)| s),
                    models: kept_models,
                    used_mask: Vec::new(),
                    lin_used_mask: Vec::new(),
                };
                let mut umask = vec![false; fg.binner.n_features];
                let mut lmask = vec![false; fg.binner.n_features];
                for (_, _, _, m) in &fg.models {
                    m.collect_feature_masks(&mut umask, &mut lmask);
                }
                fg.used_mask = umask;
                fg.lin_used_mask = lmask;
                Some(fg)
            } else {
                full_refit_discarded = true;
                None
            }
        } else {
            None
        };

        if let Some(fg) = refit_fg {
            vec![fg]
        } else {
            fold_outs
                .into_iter()
                .map(|(_, _, ote, binner, gam, ridge, huber_ridge, logreg, softmax_ridge, models, _)| {
                    let kept_models: Vec<(f64, F0Kind, f64, TailExtrapolatedModel)> = models
                        .into_iter()
                        .enumerate()
                        .filter_map(|(ci, (out_scale, m))| {
                            if weights[ci] > 0.0 {
                                Some((weights[ci], specs[ci].f0, out_scale, m))
                            } else {
                                None
                            }
                        })
                        .collect();
                    let mut fg = FoldGroup {
                        ote,
                        binner,
                        gam: if keep_gam { gam } else { None },
                        ridge: if keep_ridge { ridge } else { None },
                        huber_ridge: if keep_huber_ridge { huber_ridge } else { None },
                        logreg: if keep_logreg { logreg } else { None },
                        softmax_ridge: if keep_softmax_ridge { softmax_ridge } else { None },
                        models: kept_models,
                        used_mask: Vec::new(),
                        lin_used_mask: Vec::new(),
                    };
                    let mut umask = vec![false; fg.binner.n_features];
                    let mut lmask = vec![false; fg.binner.n_features];
                    for (_, _, _, m) in &fg.models {
                        m.collect_feature_masks(&mut umask, &mut lmask);
                    }
                    fg.used_mask = umask;
                    fg.lin_used_mask = lmask;
                    fg
                })
                .collect()
        }
    };

    let mode_tag = match cfg.mode {
        AutoMode::Fast => "fast",
        AutoMode::Standard => "standard",
        AutoMode::Best => "best",
    }
    .to_owned();
    let regression_loss_tag = if cfg.task == Task::Regression {
        match cfg.regression_loss {
            RegressionLoss::L2 => "l2".to_owned(),
            RegressionLoss::PseudoHuber { .. } => "pseudo_huber".to_owned(),
            RegressionLoss::Auto => "auto".to_owned(),
        }
    } else {
        "n/a".to_owned()
    };

    let model = AutoModel {
        format_version: crate::ARTIFACT_FORMAT_VERSION,
        task: cfg.task,
        profile,
        selected_configs,
        oof_error,
        oof_cal_slope,
        train_s: t_start.elapsed().as_secs_f64(),
        temp,
        mode_tag,
        regression_loss_tag,
        resolved_huber_delta,
        weighted: opts.sample_weight.is_some(),
        custom_folds,
        full_refit_discarded,
        chain_summaries,
        folds: fold_groups,
    };
        Ok(AutoFitOutput { model, oof: ens_oof, oof_covered })
    }

    /// Predict scalar values (regression expectation, binary `P(y = 1 | x)`, or multiclass argmax).
    pub fn predict(&self, x: &[Vec<f64>]) -> Result<Vec<f64>, VgbtError> {
        let slices: Vec<&[f64]> = x.iter().map(Vec::as_slice).collect();
        self.predict_cols(&slices)
    }

    /// Zero-copy column-slice variant of [`AutoModel::predict`].
    pub fn predict_cols(&self, x: &[&[f64]]) -> Result<Vec<f64>, VgbtError> {
        let expected_k = if self.profile.k > 0 {
            self.profile.k
        } else {
            self.folds.first().map_or(0, |fg| fg.binner.n_features)
        };
        let n = validate_predict_inputs(x, expected_k)?;
        if n == 0 {
            return Ok(Vec::new());
        }
        match self.task {
            Task::Regression | Task::Binary => {
                const SUPERBLOCK: usize = 16_384;
                const TILE: usize = 1024;
                let inv_k = 1.0 / self.folds.len().max(1) as f64;

                // Validate required F0 artifacts before entering parallel evaluation.
                for fg in &self.folds {
                    for (_, f0k, _, _) in &fg.models {
                        match (self.task, f0k) {
                            (Task::Regression, F0Kind::Gam) if fg.gam.is_none() => {
                                return Err(VgbtError::InvalidInput("missing GAM F0 model in artifact".into()));
                            }
                            (Task::Regression, F0Kind::Ridge) if fg.ridge.is_none() => {
                                return Err(VgbtError::InvalidInput("missing Ridge F0 model in artifact".into()));
                            }
                            (Task::Regression, F0Kind::HuberRidge) if fg.huber_ridge.is_none() => {
                                return Err(VgbtError::InvalidInput("missing HuberRidge F0 model in artifact".into()));
                            }
                            (Task::Binary, F0Kind::LogisticRidge) if fg.logreg.is_none() => {
                                return Err(VgbtError::InvalidInput("missing LogisticRidge F0 model in artifact".into()));
                            }
                            _ => {}
                        }
                    }
                }

                // Prepare per-fold binned data and F0 predictions once in parallel (never per chain).
                let fold_preps: Vec<(
                    crate::BinnedData,
                    Option<Vec<f64>>,
                    Option<Vec<f64>>,
                    Option<Vec<f64>>,
                    Option<Vec<f64>>,
                )> = self
                    .folds
                    .par_iter()
                    .map(|fg| {
                        let x_cows;
                        let x_slices_owned: Vec<&[f64]>;
                        let x_use: &[&[f64]] = if let Some(ref ote) = fg.ote {
                            x_cows = ote.transform_cols(x);
                            x_slices_owned = x_cows.iter().map(|c| c.as_ref()).collect();
                            &x_slices_owned
                        } else {
                            x
                        };
                        let d = fg.binner.apply_predict_cols(x_use, fg.used_mask_opt(), fg.lin_mask_opt());
                        let gam_p = fg.gam.as_ref().map(|g| g.predict_cols(x_use));
                        let rg_p = fg.ridge.as_ref().map(|r| r.predict_cols(x_use));
                        let hrg_p = fg.huber_ridge.as_ref().map(|r| r.predict_cols(x_use));
                        let lr_p = fg.logreg.as_ref().map(|l| l.predict_logits_cols(x_use));
                        (d, gam_p, rg_p, hrg_p, lr_p)
                    })
                    .collect();

                let mut fc_list: Vec<(usize, usize)> = Vec::new();
                for (fi, fg) in self.folds.iter().enumerate() {
                    for ci in 0..fg.models.len() {
                        fc_list.push((fi, ci));
                    }
                }
                // Schedule heaviest chains first deterministically (identical at 1t vs 8t).
                fc_list.sort_by(|&(f1, c1), &(f2, c2)| {
                    self.folds[f2].models[c2]
                        .3
                        .base
                        .trees
                        .len()
                        .cmp(&self.folds[f1].models[c1].3.base.trees.len())
                        .then_with(|| f1.cmp(&f2))
                        .then_with(|| c1.cmp(&c2))
                });
                let n_fc = fc_list.len();
                let mut out = vec![0.0; n];
                if n_fc == 0 {
                    return Ok(out);
                }

                let max_tiles = n.min(SUPERBLOCK).div_ceil(TILE);
                let mut sb_buf = vec![0.0f64; n_fc * max_tiles * TILE];
                let mut tasks: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(n_fc * max_tiles);

                let mut sb_start = 0usize;
                while sb_start < n {
                    let sb_len = (n - sb_start).min(SUPERBLOCK);
                    let n_tiles = sb_len.div_ceil(TILE);
                    tasks.clear();
                    for &(fi, ci) in &fc_list {
                        for ti in 0..n_tiles {
                            let base = sb_start + ti * TILE;
                            let len = (sb_start + sb_len - base).min(TILE);
                            tasks.push((fi, ci, base, len));
                        }
                    }
                    let active_buf = &mut sb_buf[..tasks.len() * TILE];
                    active_buf
                        .par_chunks_mut(TILE)
                        .zip(tasks.par_iter())
                        .for_each(|(slot, &(fi, ci, base, len))| {
                            let (wt, f0k, out_scale, model) = &self.folds[fi].models[ci];
                            let (ref d, ref gam_p, ref rg_p, ref hrg_p, ref lr_p) = fold_preps[fi];
                            let w = *wt * inv_k;
                            let dst = &mut slot[..len];
                            match (self.task, f0k) {
                                (Task::Regression, F0Kind::Gam) => {
                                    let f0 = &gam_p.as_ref().unwrap()[base..base + len];
                                    model.predict_tile(d, base, len, dst);
                                    for i in 0..len {
                                        dst[i] = w * (dst[i] * out_scale + f0[i]);
                                    }
                                }
                                (Task::Regression, F0Kind::Ridge) => {
                                    let f0 = &rg_p.as_ref().unwrap()[base..base + len];
                                    model.predict_tile(d, base, len, dst);
                                    for i in 0..len {
                                        dst[i] = w * (dst[i] * out_scale + f0[i]);
                                    }
                                }
                                (Task::Regression, F0Kind::HuberRidge) => {
                                    let f0 = &hrg_p.as_ref().unwrap()[base..base + len];
                                    model.predict_tile(d, base, len, dst);
                                    for i in 0..len {
                                        dst[i] = w * (dst[i] * out_scale + f0[i]);
                                    }
                                }
                                (Task::Binary, F0Kind::LogisticRidge) => {
                                    let f0 = &lr_p.as_ref().unwrap()[base..base + len];
                                    model.base.predict_raw_tile(d, base, len, dst);
                                    for i in 0..len {
                                        dst[i] = w * (1.0 / (1.0 + (-(dst[i] + f0[i])).exp()));
                                    }
                                }
                                _ => {
                                    model.predict_tile(d, base, len, dst);
                                    let ws = w * out_scale;
                                    for v in dst.iter_mut() {
                                        *v *= ws;
                                    }
                                }
                            }
                        });

                    // Fixed-order deterministic reduction across (fold, chain) for bitwise 1t vs 8t parity.
                    for fc_i in 0..n_fc {
                        for ti in 0..n_tiles {
                            let base = sb_start + ti * TILE;
                            let len = (sb_start + sb_len - base).min(TILE);
                            let slot_off = (fc_i * n_tiles + ti) * TILE;
                            let src = &active_buf[slot_off..slot_off + len];
                            let dst = &mut out[base..base + len];
                            for i in 0..len {
                                dst[i] += src[i];
                            }
                        }
                    }
                    sb_start += sb_len;
                }
                Ok(out)
            }
            Task::Multiclass { n_classes } => {
                let (probs, _) = self.predict_proba_cols(x)?;
                Ok((0..n)
                    .map(|i| {
                        let row = &probs[i * n_classes..(i + 1) * n_classes];
                        let mut best_k = 0usize;
                        let mut best_p = f64::NEG_INFINITY;
                        for (k, &p) in row.iter().enumerate() {
                            if p > best_p {
                                best_p = p;
                                best_k = k;
                            }
                        }
                        best_k as f64
                    })
                    .collect())
            }
        }
    }

    /// Predict class probabilities (`[n * n_classes]`, row-major) for binary or multiclass tasks.
    pub fn predict_proba(&self, x: &[Vec<f64>]) -> Result<(Vec<f64>, usize), VgbtError> {
        let slices: Vec<&[f64]> = x.iter().map(Vec::as_slice).collect();
        self.predict_proba_cols(&slices)
    }

    /// Zero-copy column-slice variant of [`AutoModel::predict_proba`].
    pub fn predict_proba_cols(&self, x: &[&[f64]]) -> Result<(Vec<f64>, usize), VgbtError> {
        let expected_k = if self.profile.k > 0 {
            self.profile.k
        } else {
            self.folds.first().map_or(0, |fg| fg.binner.n_features)
        };
        let n = validate_predict_inputs(x, expected_k)?;
        match self.task {
            Task::Regression => Err(VgbtError::InvalidInput(
                "predict_proba is only supported for Binary and Multiclass tasks".into(),
            )),
            Task::Binary => {
                let p1 = self.predict_cols(x)?;
                let mut out = vec![0.0; n * 2];
                for i in 0..n {
                    out[i * 2] = 1.0 - p1[i];
                    out[i * 2 + 1] = p1[i];
                }
                Ok((out, 2))
            }
            Task::Multiclass { n_classes } => {
                if n == 0 {
                    return Ok((Vec::new(), n_classes));
                }
                const SUPERBLOCK: usize = 16_384;
                const TILE: usize = 1024;
                let inv_k = 1.0 / self.folds.len().max(1) as f64;
                for fg in &self.folds {
                    for (_, f0k, _, _) in &fg.models {
                        if *f0k == F0Kind::SoftmaxRidge && fg.softmax_ridge.is_none() {
                            return Err(VgbtError::InvalidInput(
                                "missing SoftmaxRidge F0 model in artifact".into(),
                            ));
                        }
                    }
                }
                let fold_preps: Vec<(crate::BinnedData, Option<Vec<f64>>)> = self
                    .folds
                    .par_iter()
                    .map(|fg| {
                        let d = fg.binner.apply_predict_cols(x, fg.used_mask_opt(), fg.lin_mask_opt());
                        let f0_l = fg.softmax_ridge.as_ref().map(|sm| sm.predict_logits_cols(x));
                        (d, f0_l)
                    })
                    .collect();

                let mut fc_list: Vec<(usize, usize)> = Vec::new();
                for (fi, fg) in self.folds.iter().enumerate() {
                    for ci in 0..fg.models.len() {
                        fc_list.push((fi, ci));
                    }
                }
                // Schedule heaviest chains first deterministically (identical at 1t vs 8t).
                fc_list.sort_by(|&(f1, c1), &(f2, c2)| {
                    self.folds[f2].models[c2]
                        .3
                        .base
                        .trees
                        .len()
                        .cmp(&self.folds[f1].models[c1].3.base.trees.len())
                        .then_with(|| f1.cmp(&f2))
                        .then_with(|| c1.cmp(&c2))
                });
                let n_fc = fc_list.len();
                let mut sum_l = vec![0.0; n * n_classes];
                if n_fc > 0 {
                    let tile_stride = TILE * n_classes;
                    let max_tiles = n.min(SUPERBLOCK).div_ceil(TILE);
                    let mut sb_buf = vec![0.0f64; n_fc * max_tiles * tile_stride];
                    let mut tasks: Vec<(usize, usize, usize, usize)> =
                        Vec::with_capacity(n_fc * max_tiles);

                    let mut sb_start = 0usize;
                    while sb_start < n {
                        let sb_len = (n - sb_start).min(SUPERBLOCK);
                        let n_tiles = sb_len.div_ceil(TILE);
                        tasks.clear();
                        for &(fi, ci) in &fc_list {
                            for ti in 0..n_tiles {
                                let base = sb_start + ti * TILE;
                                let len = (sb_start + sb_len - base).min(TILE);
                                tasks.push((fi, ci, base, len));
                            }
                        }
                        let active_buf = &mut sb_buf[..tasks.len() * tile_stride];
                        active_buf
                            .par_chunks_mut(tile_stride)
                            .zip(tasks.par_iter())
                            .for_each(|(slot, &(fi, ci, base, len))| {
                                let (wt, f0k, _, model) = &self.folds[fi].models[ci];
                                let (ref d, ref f0_l) = fold_preps[fi];
                                let w = *wt * inv_k;
                                let dst = &mut slot[..len * n_classes];
                                model.base.predict_raw_tile(d, base, len, dst);
                                if *f0k == F0Kind::SoftmaxRidge {
                                    let fl = &f0_l.as_ref().unwrap()
                                        [base * n_classes..(base + len) * n_classes];
                                    for i in 0..dst.len() {
                                        dst[i] = w * (dst[i] + fl[i]);
                                    }
                                } else {
                                    for v in dst.iter_mut() {
                                        *v *= w;
                                    }
                                }
                            });

                        for fc_i in 0..n_fc {
                            for ti in 0..n_tiles {
                                let base = sb_start + ti * TILE;
                                let len = (sb_start + sb_len - base).min(TILE);
                                let slot_off = (fc_i * n_tiles + ti) * tile_stride;
                                let src = &active_buf[slot_off..slot_off + len * n_classes];
                                let dst = &mut sum_l[base * n_classes..(base + len) * n_classes];
                                for i in 0..src.len() {
                                    dst[i] += src[i];
                                }
                            }
                        }
                        sb_start += sb_len;
                    }
                }
                let probs = softmax_scaled(&sum_l, n_classes, 1.0 / self.temp.max(1e-6));
                Ok((probs, n_classes))
            }
        }
    }

    /// Compiled tree representation footprint in bytes across all folds and active chains.
    pub fn compiled_ram_bytes(&self) -> usize {
        self.folds
            .iter()
            .flat_map(|f| f.models.iter())
            .map(|(_, _, _, tm)| tm.base.compiled_ram_bytes())
            .sum()
    }

    /// Total boosted trees across all folds and active chains.
    pub fn total_trees(&self) -> usize {
        self.folds
            .iter()
            .flat_map(|f| f.models.iter())
            .map(|(_, _, _, tm)| tm.base.trees.len())
            .sum()
    }

    /// Total compiled decision nodes across all folds and active chains.
    pub fn total_nodes(&self) -> usize {
        self.folds
            .iter()
            .flat_map(|f| f.models.iter())
            .map(|(_, _, _, tm)| tm.base.total_nodes())
            .sum()
    }
}

fn compute_oof_cal_slope(y: &[f64], pred: &[f64], w: Option<&[f64]>) -> Option<f64> {
    let (mut sw, mut sy, mut sp) = (0.0, 0.0, 0.0);
    for i in 0..y.len() {
        let wi = w.map_or(1.0, |ws| ws[i].max(0.0));
        sw += wi;
        sy += wi * y[i];
        sp += wi * pred[i];
    }
    if sw <= 1e-12 {
        return None;
    }
    let my = sy / sw;
    let mp = sp / sw;
    let (mut cov, mut var_p) = (0.0, 0.0);
    for i in 0..y.len() {
        let wi = w.map_or(1.0, |ws| ws[i].max(0.0));
        let dy = y[i] - my;
        let dp = pred[i] - mp;
        cov += wi * dy * dp;
        var_p += wi * dp * dp;
    }
    (var_p > 1e-18).then(|| cov / var_p)
}

#[cfg(test)]
mod tests {
    #[test]
    fn fold_batches_bound_memory_keep_order_and_share_time() {
        use super::{folds_per_batch, map_fold_batches};
        use std::time::{Duration, Instant};
        assert_eq!(folds_per_batch(1_000_000, 20, 8), 8);
        assert_eq!(folds_per_batch(1_000_000, 40, 8), 4);
        assert_eq!(folds_per_batch(1_000_000, 500, 8), 1);
        assert_eq!(folds_per_batch(1_000, 5_000, 8), 1);

        let start = Instant::now();
        let end = start + Duration::from_secs(80);
        let out = map_fold_batches(0..8, 2, Some(end), |i, item, dl| (i, item, dl.unwrap()));
        assert!(out.iter().enumerate().all(|(i, o)| o.0 == i && o.1 == i));
        assert!(out[0].2 < start + Duration::from_secs(40), "first batch must leave time for later ones");
        assert!(out[7].2 <= end);
    }

    use super::*;

    fn normal(rng: &mut Rng) -> f64 {
        let u1 = rng.uniform().clamp(1e-12, 1.0 - 1e-12);
        let u2 = rng.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    #[test]
    fn auto_profile_triggers_heavy_tail_and_smooth_curves() {
        let mut rng = Rng::new(11);
        let n = 1000;
        let y_gauss: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
        let p_g = DatasetProfile::from_data(n, 10, &[false; 10], &y_gauss, Task::Regression);
        assert!(!p_g.is_heavy_tail);
        assert_eq!(obliv_depth(7, p_g.k, 1), 7);

        // Single extreme outlier must not flip is_heavy_tail.
        let mut y_one_outlier = y_gauss.clone();
        y_one_outlier[0] = 1e6;
        let p_out = DatasetProfile::from_data(n, 10, &[false; 10], &y_one_outlier, Task::Regression);
        assert!(!p_out.is_heavy_tail, "single outlier flipped is_heavy_tail: xi={:.3} tr={:.3}", p_out.gpd_xi, p_out.tail_ratio);

        let y_pareto: Vec<f64> = (0..n).map(|_| rng.uniform().clamp(1e-6, 1.0).powf(-0.45) - 1.0).collect();
        let p_h = DatasetProfile::from_data(n, 10, &[false; 10], &y_pareto, Task::Regression);
        assert!(p_h.is_heavy_tail, "pareto failed heavy tail: xi={:.3} tr={:.3}", p_h.gpd_xi, p_h.tail_ratio);

        // Smooth curves across former k=32 and n=2500 cliffs.
        let p_k32 = DatasetProfile::from_data(2499, 32, &[false; 32], &y_gauss, Task::Regression);
        let p_k33 = DatasetProfile::from_data(2500, 33, &[false; 33], &y_gauss, Task::Regression);
        assert!((p_k32.cs_wide - p_k33.cs_wide).abs() < 0.05);
        assert!((p_k32.base_min_leaf as isize - p_k33.base_min_leaf as isize).abs() <= 1);
        let s32 = build_chain_specs(&p_k32, Task::Regression, AutoMode::Fast);
        let s33 = build_chain_specs(&p_k33, Task::Regression, AutoMode::Fast);
        assert_eq!(s32[0].f0, F0Kind::Ridge);
        assert_eq!(s33[0].f0, F0Kind::Ridge);
        let st32 = build_chain_specs(&p_k32, Task::Regression, AutoMode::Standard);
        let st33 = build_chain_specs(&p_k33, Task::Regression, AutoMode::Standard);
        assert_eq!(st32.len(), st33.len());
        assert!(st33.iter().any(|c| c.f0 == F0Kind::Ridge));
        assert!(st33.iter().any(|c| c.f0 == F0Kind::Gam));

        let p_w = DatasetProfile::from_data(n, 500, &[false; 500], &y_gauss, Task::Regression);
        assert!(p_w.cs_wide <= 0.4 && p_w.deep_leaves < 255);
        assert!(obliv_depth(7, p_w.k, 1) < 7);
    }

    #[test]
    fn auto_fit_works_for_regression_binary_and_multiclass() {
        let mut rng = Rng::new(42);
        let n = 600;
        let x0: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
        let x1: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
        let cat: Vec<f64> = (0..n).map(|i| (i % 4) as f64).collect();
        let is_cat = [false, false, true];
        let x_tr = vec![x0[..450].to_vec(), x1[..450].to_vec(), cat[..450].to_vec()];
        let x_te = vec![x0[450..].to_vec(), x1[450..].to_vec(), cat[450..].to_vec()];

        // Regression (Standard)
        let y_reg: Vec<f64> = (0..n)
            .map(|i| 2.0 * x0[i] - x1[i] + if cat[i] == 1.0 || cat[i] == 3.0 { 3.0 } else { -3.0 })
            .collect();
        let mut cfg_r = AutoConfig::regression(AutoMode::Standard);
        cfg_r.n_folds = 4;
        let mr = AutoModel::fit(&x_tr, &is_cat, &y_reg[..450], &cfg_r).unwrap();
        let pr = mr.predict(&x_te).unwrap();
        let rmse = (pr.iter().zip(&y_reg[450..]).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / 150.0).sqrt();
        assert!(rmse < 0.7, "auto regression RMSE too high: {rmse:.4}");

        // Binary (Standard)
        let y_bin: Vec<f64> = (0..n).map(|i| if y_reg[i] > 0.0 { 1.0 } else { 0.0 }).collect();
        let mut cfg_b = AutoConfig::binary(AutoMode::Standard);
        cfg_b.n_folds = 4;
        let mb = AutoModel::fit(&x_tr, &is_cat, &y_bin[..450], &cfg_b).unwrap();
        let pb = mb.predict(&x_te).unwrap();
        let auc = roc_auc(&y_bin[450..], &pb);
        assert!(auc > 0.95, "auto binary AUC too low: {auc:.4}");

        // Multiclass (3 classes, Standard)
        let y_mc: Vec<f64> = (0..n)
            .map(|i| if y_reg[i] < -2.0 { 0.0 } else if y_reg[i] < 2.0 { 1.0 } else { 2.0 })
            .collect();
        let mut cfg_m = AutoConfig::multiclass(3, AutoMode::Standard);
        cfg_m.n_folds = 4;
        let mm = AutoModel::fit(&x_tr, &is_cat, &y_mc[..450], &cfg_m).unwrap();
        let (pm, nc) = mm.predict_proba(&x_te).unwrap();
        assert_eq!(nc, 3);
        let mll = multiclass_log_loss(&y_mc[450..], &pm, 3);
        assert!(mll < 0.45, "auto multiclass log-loss too high: {mll:.4}");
    }

    #[test]
    fn auto_fit_and_predict_validate_inputs() {
        let cfg = AutoConfig::regression(AutoMode::Fast);
        assert!(AutoModel::fit(&[], &[], &[], &cfg).is_err());
        assert!(AutoModel::fit(&[vec![1.0, 2.0], vec![1.0]], &[false, false], &[0.0, 1.0], &cfg).is_err());
        assert!(AutoModel::fit(&[vec![1.0, 2.0]], &[false, false], &[0.0, 1.0], &cfg).is_err());
        assert!(AutoModel::fit(&[vec![1.0]], &[false], &[0.0], &cfg).is_err());
        assert!(AutoModel::fit(&[vec![1.0, 2.0]], &[false], &[0.0, f64::NAN], &cfg).is_err());

        let cfg_b = AutoConfig::binary(AutoMode::Fast);
        assert!(AutoModel::fit(&[vec![1.0, 2.0, 3.0, 4.0]], &[false], &[0.0, 1.0, 2.0, 0.0], &cfg_b).is_err());

        let cfg_m = AutoConfig::multiclass(3, AutoMode::Fast);
        assert!(AutoModel::fit(&[vec![1.0, 2.0, 3.0, 4.0]], &[false], &[0.0, 1.0, 3.0, 0.0], &cfg_m).is_err());
        assert!(AutoModel::fit(&[vec![1.0, 2.0, 3.0, 4.0]], &[false], &[0.0, 1.5, 2.0, 0.0], &cfg_m).is_err());

        assert!(make_grouped_folds(&[1, 1, 1, 1], 3, 42).is_err());
        assert!(AutoModel::fit_with(
            &[vec![1.0, 2.0, 3.0, 4.0]],
            &[false],
            &[0.0, 1.0, 2.0, 3.0],
            AutoFitOptions { groups: Some(&[1, 2]), ..Default::default() },
            &cfg
        ).is_err());

        let x = vec![(0..40).map(|i| i as f64).collect::<Vec<_>>(), (0..40).map(|i| (i * 2) as f64).collect::<Vec<_>>()];
        let y: Vec<f64> = (0..40).map(|i| i as f64 * 0.5).collect();
        let mut cfg_f = AutoConfig::regression(AutoMode::Fast);
        cfg_f.n_folds = 2;
        let m = AutoModel::fit(&x, &[false, false], &y, &cfg_f).unwrap();
        assert!(m.predict(&x[..1]).is_err());
        assert!(m.predict_proba(&x).is_err());
    }

    #[test]
    fn gpd_mle_recovers_shape_and_option_b_rejects_spiky_l2() {
        // Grimshaw GPD MLE recovers xi ~ 0.5 and beta ~ 2.0 on synthetic GPD draws.
        let mut rng = Rng::new(2026);
        let xi_true = 0.5;
        let beta_true = 2.0;
        let exc: Vec<f64> = (0..2000)
            .map(|_| {
                let u = rng.uniform().clamp(1e-9, 1.0 - 1e-9);
                beta_true * ((1.0 - u).powf(-xi_true) - 1.0) / xi_true
            })
            .collect();
        let (xi_hat, beta_hat) = fit_gpd_mle(&exc);
        assert!((xi_hat - xi_true).abs() < 0.08, "xi_hat={xi_hat} vs {xi_true}");
        assert!((beta_hat - beta_true).abs() < 0.25, "beta_hat={beta_hat} vs {beta_true}");

        // Option B selector leaves thin-tailed Gaussian target untouched and rejects a spiky L2 chain on alpha=1.2.
        let n = 1200;
        let mut rng2 = Rng::new(99);
        let mu: Vec<f64> = (0..n).map(|_| 10.0 + normal(&mut rng2)).collect();
        let y_gauss: Vec<f64> = mu.iter().map(|&m| m + 0.5 * normal(&mut rng2)).collect();
        let oof_g = vec![
            mu.iter().map(|&m| m + 0.1 * normal(&mut rng2)).collect::<Vec<_>>(),
            mu.iter().map(|&m| m + 0.3 * normal(&mut rng2)).collect::<Vec<_>>(),
            mu.iter().map(|&m| m + 0.2 * normal(&mut rng2)).collect::<Vec<_>>(),
        ];
        let y_eff_g = stabilize_regression_target(&y_gauss, &oof_g, &["l2", "tweedie", "ord_gpd"]);
        assert_eq!(y_eff_g, y_gauss, "thin Gaussian target should be untouched");

        // Heavy-tail alpha=1.25 noise + 1 spiky L2 chain that hits the top 2 outliers by luck.
        let mut y_ht: Vec<f64> = mu
            .iter()
            .map(|&m| m + (rng2.uniform().clamp(1e-6, 1.0).powf(-0.8) - 1.0))
            .collect();
        y_ht[0] += 5000.0;
        y_ht[1] += 4000.0;
        let mut spiky_l2: Vec<f64> = mu.iter().map(|&m| m + 5.0 * normal(&mut rng2)).collect();
        spiky_l2[0] = y_ht[0] * 0.9;
        spiky_l2[1] = y_ht[1] * 0.9;
        let clean_tw: Vec<f64> = mu.iter().map(|&m| m + 0.2 * normal(&mut rng2)).collect();
        let clean_ord: Vec<f64> = mu.iter().map(|&m| m + 0.2 * normal(&mut rng2)).collect();
        let cfg = AutoConfig::regression(AutoMode::Best);
        let (wts, _, _) = select_regression_weights(
            &y_ht,
            &[spiky_l2, clean_tw, clean_ord],
            &["l2", "tweedie", "ord_gpd"],
            &cfg,
            None,
            None,
        );
        assert!(wts[0] < 0.15, "spiky outlier-chasing L2 chain hijacked weights: {:?}", wts);
    }

    #[test]
    fn grouped_folds_keep_groups_intact_and_auto_fit_with_oof_works() {
        let mut rng = Rng::new(314);
        let n_days = 40usize;
        let per_day = 12usize;
        let n = n_days * per_day;
        let mut groups = Vec::with_capacity(n);
        let mut x0 = Vec::with_capacity(n);
        let mut x1 = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for d in 0..n_days {
            let day_shock = 0.25 * normal(&mut rng);
            for s in 0..per_day {
                groups.push(20260101u64 + d as u64);
                let a = normal(&mut rng);
                let b = (s as f64) * 0.1 + 0.3 * normal(&mut rng);
                x0.push(a);
                x1.push(b);
                y.push(1.5 * a - 0.8 * b + 0.5 * a * b + day_shock + 0.1 * normal(&mut rng));
            }
        }
        let folds = make_grouped_folds(&groups, 5, 42).unwrap();
        assert_eq!(folds.len(), 5);
        let mut seen = vec![0usize; n];
        for (tr, va) in &folds {
            let tr_groups: std::collections::HashSet<u64> = tr.iter().map(|&i| groups[i]).collect();
            let va_groups: std::collections::HashSet<u64> = va.iter().map(|&i| groups[i]).collect();
            assert!(tr_groups.is_disjoint(&va_groups), "group leaked across train/val fold");
            assert_eq!(tr.len() + va.len(), n);
            for &i in va {
                seen[i] += 1;
            }
        }
        assert!(seen.iter().all(|&c| c == 1), "every row must appear in exactly one validation fold");

        let mut cfg = AutoConfig::regression(AutoMode::Fast);
        cfg.n_folds = 5;
        let out = AutoModel::fit_with(
            &[x0, x1],
            &[false, false],
            &y,
            AutoFitOptions { groups: Some(&groups), ..Default::default() },
            &cfg,
        )
        .unwrap();
        let (m, oof) = (out.model, out.oof);
        assert_eq!(oof.len(), n);
        assert!(out.oof_covered.iter().all(|&c| c));
        assert!(oof.iter().all(|v| v.is_finite()));
        let oof_rmse = eval_task_error(&y, &oof, &cfg);
        assert!((oof_rmse - m.oof_error).abs() < 1e-12, "oof_error mismatch: {oof_rmse} vs {}", m.oof_error);
        assert!(oof_rmse < 0.7, "grouped AutoModel::fit_with rmse too high: {oof_rmse:.4}");
    }

    #[test]
    fn temporal_folds_are_chronological_and_fit_with_oof_works() {
        let mut rng = Rng::new(271);
        let n_days = 24usize;
        let per_day = 8usize;
        let n = n_days * per_day;
        let mut time = Vec::with_capacity(n);
        let mut x0 = Vec::with_capacity(n);
        let mut x1 = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for d in 0..n_days {
            for s in 0..per_day {
                // Reverse-ish order to verify sorting
                let t = (n_days - 1 - d) as f64;
                time.push(t);
                let a = normal(&mut rng);
                let b = (s as f64) * 0.1 + 0.2 * normal(&mut rng);
                x0.push(a);
                x1.push(b);
                y.push(1.2 * a - 0.5 * b + 0.05 * t + 0.1 * normal(&mut rng));
            }
        }
        let folds = make_temporal_folds(&time, 5).unwrap();
        assert_eq!(folds.len(), 5);
        for (tr, va) in &folds {
            let max_tr = tr.iter().map(|&i| time[i]).fold(f64::NEG_INFINITY, f64::max);
            let min_va = va.iter().map(|&i| time[i]).fold(f64::INFINITY, f64::min);
            assert!(max_tr < min_va, "temporal fold leaked future time: max_tr={max_tr} >= min_va={min_va}");
        }
        let mut cfg = AutoConfig::regression(AutoMode::Fast);
        cfg.n_folds = 5;
        let out = AutoModel::fit_with(
            &[x0, x1],
            &[false, false],
            &y,
            AutoFitOptions { folds: Some(&folds), ..Default::default() },
            &cfg,
        )
        .unwrap();
        assert_eq!(out.oof.len(), n);
        assert!(out.oof_covered.iter().any(|&c| !c), "initial prefix should remain uncovered");
        assert!(out.oof_covered.iter().any(|&c| c), "later blocks should be OOF-covered");
    }

    #[cfg(feature = "serde")]
    #[test]
    fn auto_model_and_model_json_roundtrip_exact_predictions() {
        let mut rng = Rng::new(707);
        let n = 420usize;
        let x0: Vec<f64> = (0..n).map(|i| if i % 29 == 0 { f64::NAN } else { rng.uniform() * 4.0 - 2.0 }).collect();
        let x1: Vec<f64> = (0..n).map(|_| rng.uniform() * 4.0 - 2.0).collect();
        // Constant numeric column -> Binner::sd = f64::INFINITY; categorical column -> Binner::sd = f64::INFINITY.
        let x_const: Vec<f64> = vec![3.5; n];
        let x_cat: Vec<f64> = (0..n).map(|i| (i % 20) as f64).collect();
        let is_cat = [false, false, false, true];

        let y_reg: Vec<f64> = (0..n)
            .map(|i| {
                let a = if x0[i].is_finite() { x0[i] } else { 0.0 };
                (2.0 * a - 1.2 * x1[i] + 0.6 * (a * x1[i]) + 10.0 + 0.1 * normal(&mut rng)).max(0.01)
            })
            .collect();
        let cols_tr = vec![x0[..320].to_vec(), x1[..320].to_vec(), x_const[..320].to_vec(), x_cat[..320].to_vec()];
        let cols_te = vec![x0[320..].to_vec(), x1[320..].to_vec(), x_const[320..].to_vec(), x_cat[320..].to_vec()];

        // 1. AutoMode::Fast regression roundtrip (with NaN, constant, and categorical columns).
        let mut cfg_f = AutoConfig::regression(AutoMode::Fast);
        cfg_f.n_folds = 3;
        let m_fast = AutoModel::fit(&cols_tr, &is_cat, &y_reg[..320], &cfg_f).unwrap();
        assert_eq!(m_fast.format_version, crate::ARTIFACT_FORMAT_VERSION);
        let p_before = m_fast.predict(&cols_te).unwrap();
        let json_fast = m_fast.to_json().expect("AutoModel Fast to_json");
        let m_fast_rt = AutoModel::from_json(&json_fast).expect("AutoModel Fast from_json");
        let p_after = m_fast_rt.predict(&cols_te).unwrap();
        let max_diff = p_before.iter().zip(&p_after).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(max_diff < 1e-8, "Fast JSON roundtrip max_diff={max_diff}");

        // Reject unsupported format_version on load.
        let cur_fv = format!("\"format_version\":{}", crate::ARTIFACT_FORMAT_VERSION);
        let bad_hi = json_fast.replacen(&cur_fv, "\"format_version\":999", 1);
        assert!(AutoModel::from_json(&bad_hi).is_err());
        let bad_zero = json_fast.replacen(&cur_fv, "\"format_version\":0", 1);
        assert!(AutoModel::from_json(&bad_zero).is_err());

        // 2. AutoMode::Standard regression roundtrip (exercises Ridge, GAM, L2, Ordinal+GPD, Tweedie).
        let mut cfg_m4 = AutoConfig::regression(AutoMode::Standard);
        cfg_m4.n_folds = 3;
        let m_m4 = AutoModel::fit(&cols_tr, &is_cat, &y_reg[..320], &cfg_m4).unwrap();
        let p4_before = m_m4.predict(&cols_te).unwrap();
        let json_m4 = m_m4.to_json().expect("AutoModel Standard to_json");
        let m_m4_rt = AutoModel::from_json(&json_m4).expect("AutoModel Standard from_json");
        let p4_after = m_m4_rt.predict(&cols_te).unwrap();
        let max_diff4 = p4_before.iter().zip(&p4_after).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(max_diff4 < 1e-8, "Standard JSON roundtrip max_diff={max_diff4}");

        // 3. Binary with HighCardOteEncoder (card=20 > 16) + LogisticRidge roundtrip.
        let y_bin: Vec<f64> = y_reg.iter().map(|&v| if v > 10.0 { 1.0 } else { 0.0 }).collect();
        let mut cfg_b = AutoConfig::binary(AutoMode::Fast);
        cfg_b.n_folds = 3;
        let m_bin = AutoModel::fit(&cols_tr, &is_cat, &y_bin[..320], &cfg_b).unwrap();
        let pb_before = m_bin.predict(&cols_te).unwrap();
        let json_bin = m_bin.to_json().expect("AutoModel Binary to_json");
        let m_bin_rt = AutoModel::from_json(&json_bin).expect("AutoModel Binary from_json");
        let pb_after = m_bin_rt.predict(&cols_te).unwrap();
        let max_diffb = pb_before.iter().zip(&pb_after).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(max_diffb < 1e-8, "Binary JSON roundtrip max_diff={max_diffb}");

        // 4. Standalone Binner + Model without validation set (best_val_loss = f64::INFINITY) roundtrip.
        let binner = Binner::try_fit_with_categorical(&cols_tr, &is_cat).unwrap();
        let b_json = binner.to_json().expect("Binner to_json");
        let b_rt = Binner::from_json(&b_json).expect("Binner from_json");
        let d_tr = b_rt.apply(&cols_tr);
        let d_te = b_rt.apply(&cols_te);
        let cfg_raw = crate::Config { max_rounds: 15, ..crate::Config::default() };
        let raw_m = Model::fit(&d_tr, &y_reg[..320], None, Loss::L2, &cfg_raw);
        assert!(raw_m.best_val_loss.is_infinite());
        let raw_json = raw_m.to_json().expect("Model to_json with inf best_val_loss");
        let raw_rt = crate::Model::from_json(&raw_json).expect("Model from_json with inf best_val_loss");
        assert!(raw_rt.best_val_loss.is_infinite());
        let pr_before = raw_m.predict(&d_te);
        let pr_after = raw_rt.predict(&d_te);
        let max_diffr = pr_before.iter().zip(&pr_after).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(max_diffr < 1e-8, "Standalone Model JSON roundtrip max_diff={max_diffr}");
    }

    #[test]
    fn auto_fast_zero_tree_ridge_exact_under_weights() {
        // Zero-weight regime rows shift the unweighted residual mean by -11.0, while weighted
        // Ridge F0 fits the active regime exactly (validation loss = 0.0 at round 0).
        // Residual trees must early-stop at 0 trees with base=[0.0], so AutoModel::predict equals
        // weighted Ridge F0 to machine precision and survives JSON roundtrip.
        let mut rng = Rng::new(2027);
        let n = 500usize;
        let p = 6usize;
        let mut cols: Vec<Vec<f64>> = (0..p).map(|_| Vec::with_capacity(n)).collect();
        let mut y = Vec::with_capacity(n);
        let mut w = Vec::with_capacity(n);
        for i in 0..n {
            for j in 0..p {
                cols[j].push(normal(&mut rng));
            }
            if i < 200 {
                y.push(-20.0);
                w.push(0.0);
            } else {
                y.push(2.0);
                w.push(1.0 + 0.5 * ((i - 200) as f64 / 300.0));
            }
        }
        let is_cat = vec![false; p];
        let folds = vec![((0..400).collect::<Vec<_>>(), (400..500).collect::<Vec<_>>())];
        let cfg = AutoConfig::regression(AutoMode::Fast);
        let out = AutoModel::fit_with(
            &cols,
            &is_cat,
            &y,
            AutoFitOptions {
                groups: None,
                sample_weight: Some(&w),
                folds: Some(&folds),
                ..Default::default()
            },
            &cfg,
        )
        .unwrap();

        assert_eq!(out.model.folds.len(), 1);
        let fg = &out.model.folds[0];
        let (_, _, _, ref tm) = fg.models[0];
        assert_eq!(tm.base.base, vec![0.0], "init_margin L2 model must have zero base");
        assert!(
            tm.base.trees.is_empty(),
            "expected 0 residual trees when weighted F0 is exact, got {}",
            tm.base.trees.len()
        );
        let rg = fg.ridge.as_ref().expect("Fast regression must keep Ridge F0");
        let p_auto = out.model.predict(&cols).unwrap();
        let p_ridge = rg.predict(&cols);
        let max_diff = p_auto
            .iter()
            .zip(&p_ridge)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_diff < 1e-12,
            "zero-tree AutoModel deviated from weighted Ridge F0 by {max_diff}"
        );
        assert!(
            (p_auto[450] - 2.0).abs() < 1e-12,
            "weighted F0 prediction drifted toward unweighted mean: got {}",
            p_auto[450]
        );

        #[cfg(feature = "serde")]
        {
            let j = out.model.to_json().expect("zero-tree AutoModel to_json");
            let rt = AutoModel::from_json(&j).expect("zero-tree AutoModel from_json");
            let p_rt = rt.predict(&cols).unwrap();
            let rt_diff = p_auto
                .iter()
                .zip(&p_rt)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(rt_diff < 1e-12, "zero-tree serde roundtrip max_diff={rt_diff}");
        }
    }

    #[test]
    fn signed_heavy_tail_fast_and_standard_unbiased() {
        // Signed heavy-tailed target (skewness > 5, is_heavy_tail == true, negative values present)
        // with known conditional mean E[Y|X] = mu(X). Fast must stay on ridge_hinge_safelin (no cliff)
        // and both Fast and Standard must avoid median-shift bias relative to E[Y|X].
        let mut rng = Rng::new(888);
        let n = 2500usize;
        let n_tr = 2000usize;
        let x0: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
        let x1: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
        let x2: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
        let mu: Vec<f64> = (0..n).map(|i| 0.5 + 0.8 * x0[i] - 0.5 * x1[i]).collect();
        // Sample-centered right-skewed Pareto(alpha=1.30) noise so training empirical mean equals
        // mu while median sits far below the mean (catching any median-shift bias).
        let alpha = 1.30f64;
        let raw_noise: Vec<f64> = (0..n)
            .map(|_| rng.uniform().clamp(1e-6, 1.0).powf(-1.0 / alpha) * 1.5)
            .collect();
        let tr_noise_mean = raw_noise[..n_tr].iter().sum::<f64>() / n_tr as f64;
        let y: Vec<f64> = (0..n).map(|i| mu[i] + raw_noise[i] - tr_noise_mean).collect();
        let cols_tr = vec![x0[..n_tr].to_vec(), x1[..n_tr].to_vec(), x2[..n_tr].to_vec()];
        let cols_te = vec![x0[n_tr..].to_vec(), x1[n_tr..].to_vec(), x2[n_tr..].to_vec()];
        let is_cat = [false, false, false];

        let prof = DatasetProfile::from_data(n_tr, 3, &is_cat, &y[..n_tr], Task::Regression);
        assert!(prof.is_heavy_tail, "expected is_heavy_tail=true, got xi={:.3} tr={:.3}", prof.gpd_xi, prof.tail_ratio);
        assert!(!prof.is_nonnegative, "expected signed target with negative values");
        assert!(prof.skewness > 5.0, "expected skewness > 5, got {:.2}", prof.skewness);

        let mut cfg_fast = AutoConfig::regression(AutoMode::Fast);
        cfg_fast.n_folds = 4;
        let m_fast = AutoModel::fit(&cols_tr, &is_cat, &y[..n_tr], &cfg_fast).unwrap();
        assert_eq!(m_fast.selected_configs.len(), 1);
        assert!(
            !m_fast.selected_configs[0].0.contains("ord12_gpd"),
            "AutoMode::Fast must not switch to ord12_gpd on heavy-tailed targets (got {})",
            m_fast.selected_configs[0].0
        );
        let p_fast = m_fast.predict(&cols_te).unwrap();
        let mu_te = &mu[n_tr..];
        let mean_mu = mu_te.iter().sum::<f64>() / mu_te.len() as f64;
        let mean_fast = p_fast.iter().sum::<f64>() / p_fast.len() as f64;
        let rmse_fast = (p_fast.iter().zip(mu_te).map(|(a, b)| (a - b).powi(2)).sum::<f64>()
            / mu_te.len() as f64)
            .sqrt();
        assert!(
            (mean_fast - mean_mu).abs() < 1.25,
            "Fast mean bias too large on signed heavy-tail: pred={mean_fast:.3} true={mean_mu:.3}"
        );
        assert!(rmse_fast < 2.0, "Fast RMSE vs true E[Y|X] too high: {rmse_fast:.3}");

        let mut cfg_std = AutoConfig::regression(AutoMode::Standard);
        cfg_std.n_folds = 4;
        let m_std = AutoModel::fit(&cols_tr, &is_cat, &y[..n_tr], &cfg_std).unwrap();
        let p_std = m_std.predict(&cols_te).unwrap();
        let mean_std = p_std.iter().sum::<f64>() / p_std.len() as f64;
        let rmse_std = (p_std.iter().zip(mu_te).map(|(a, b)| (a - b).powi(2)).sum::<f64>()
            / mu_te.len() as f64)
            .sqrt();
        assert!(
            (mean_std - mean_mu).abs() < 1.25,
            "Standard mean bias too large on signed heavy-tail: pred={mean_std:.3} true={mean_mu:.3}"
        );
        assert!(rmse_std < 2.0, "Standard RMSE vs true E[Y|X] too high: {rmse_std:.3}");
    }

    #[test]
    fn auto_fit_with_options_partial_folds_groups_weights_and_validation() {
        let mut rng = Rng::new(5150);
        let n_days = 44usize;
        let per_day = 10usize;
        let n = n_days * per_day;
        let mut groups = Vec::with_capacity(n);
        let mut x0 = Vec::with_capacity(n);
        let mut x1 = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        let mut sw = Vec::with_capacity(n);
        for d in 0..n_days {
            let w_day = (0.5f64).powf((n_days - 1 - d) as f64 / 20.0);
            for _ in 0..per_day {
                groups.push(d as u64);
                let a = normal(&mut rng);
                let b = normal(&mut rng);
                x0.push(a);
                x1.push(b);
                y.push(1.8 * a - 0.9 * b + 0.3 * a * b + 0.2 * normal(&mut rng));
                sw.push(w_day);
            }
        }
        let cols = vec![x0, x1];
        let is_cat = [false, false];
        let cfg = AutoConfig::regression(AutoMode::Standard);

        // Validation error checks.
        assert!(AutoModel::fit_with(
            &cols, &is_cat, &y,
            AutoFitOptions { sample_weight: Some(&sw[..n - 1]), ..Default::default() },
            &cfg
        ).is_err());
        let mut bad_w = sw.clone();
        bad_w[5] = -0.1;
        assert!(AutoModel::fit_with(
            &cols, &is_cat, &y,
            AutoFitOptions { sample_weight: Some(&bad_w), ..Default::default() },
            &cfg
        ).is_err());
        bad_w[5] = f64::NAN;
        assert!(AutoModel::fit_with(
            &cols, &is_cat, &y,
            AutoFitOptions { sample_weight: Some(&bad_w), ..Default::default() },
            &cfg
        ).is_err());
        // Empty folds.
        let empty_folds: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
        assert!(AutoModel::fit_with(
            &cols, &is_cat, &y,
            AutoFitOptions { folds: Some(&empty_folds), ..Default::default() },
            &cfg
        ).is_err());
        // Train/val overlap within a fold.
        let overlap_folds = vec![((0..100).collect(), (99..150).collect())];
        assert!(AutoModel::fit_with(
            &cols, &is_cat, &y,
            AutoFitOptions { folds: Some(&overlap_folds), ..Default::default() },
            &cfg
        ).is_err());
        // Overlapping validation across folds.
        let dup_va_folds = vec![
            ((0..100).collect(), (100..200).collect()),
            ((0..150).collect(), (190..250).collect()),
        ];
        assert!(AutoModel::fit_with(
            &cols, &is_cat, &y,
            AutoFitOptions { folds: Some(&dup_va_folds), ..Default::default() },
            &cfg
        ).is_err());
        // Out of bounds index.
        let oob_folds = vec![((0..100).collect(), vec![n])];
        assert!(AutoModel::fit_with(
            &cols, &is_cat, &y,
            AutoFitOptions { folds: Some(&oob_folds), ..Default::default() },
            &cfg
        ).is_err());
        // Zero weight sum on a training fold.
        let mut zero_tr_w = sw.clone();
        for i in 0..200 {
            zero_tr_w[i] = 0.0;
        }
        let wf_folds = vec![
            ((0..200).collect::<Vec<_>>(), (220..320).collect::<Vec<_>>()),
            ((0..320).collect::<Vec<_>>(), (340..440).collect::<Vec<_>>()),
        ];
        assert!(AutoModel::fit_with(
            &cols, &is_cat, &y,
            AutoFitOptions { sample_weight: Some(&zero_tr_w), folds: Some(&wf_folds), ..Default::default() },
            &cfg
        ).is_err());

        // Valid partial-coverage purged walk-forward folds WITH groups AND sample_weight.
        let out = AutoModel::fit_with(
            &cols,
            &is_cat,
            &y,
            AutoFitOptions {
                groups: Some(&groups),
                sample_weight: Some(&sw),
                folds: Some(&wf_folds),
                ..Default::default()
            },
            &cfg,
        )
        .unwrap();

        assert_eq!(out.oof.len(), n);
        assert_eq!(out.oof_covered.len(), n);
        let mut y_cov = Vec::new();
        let mut p_cov = Vec::new();
        let mut w_cov = Vec::new();
        for i in 0..n {
            let expected_cov = (220..320).contains(&i) || (340..440).contains(&i);
            assert_eq!(out.oof_covered[i], expected_cov, "oof_covered mismatch at row {i}");
            if expected_cov {
                assert!(out.oof[i].is_finite());
                y_cov.push(y[i]);
                p_cov.push(out.oof[i]);
                w_cov.push(sw[i]);
            } else {
                assert_eq!(out.oof[i], 0.0, "uncovered oof row {i} must be 0.0");
            }
        }
        let expected_err = eval_task_error_weighted(&y_cov, &p_cov, &cfg, Some(&w_cov), None);
        assert!(
            (expected_err - out.model.oof_error).abs() < 1e-12,
            "oof_error mismatch: {expected_err} vs {}",
            out.model.oof_error
        );
        assert!(out.model.oof_error < 0.7, "walk-forward OOF RMSE too high: {:.4}", out.model.oof_error);
        let preds = out.model.predict(&cols).unwrap();
        assert_eq!(preds.len(), n);
        assert!(preds.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn step4_pruning_defaults_lift_anchor_and_redundant_chain_drop() {
        // 1. Defaults: pruning enabled ONLY in Standard, never in Fast or Best.
        assert_eq!(AutoConfig::regression(AutoMode::Standard).prune_oof_rel_tol, Some(0.001));
        assert_eq!(AutoConfig::binary(AutoMode::Standard).prune_oof_rel_tol, Some(0.001));
        assert_eq!(AutoConfig::multiclass(3, AutoMode::Standard).prune_oof_rel_tol, Some(0.001));
        assert_eq!(AutoConfig::regression(AutoMode::Fast).prune_oof_rel_tol, None);
        assert_eq!(AutoConfig::regression(AutoMode::Best).prune_oof_rel_tol, None);
        assert_eq!(AutoConfig::binary(AutoMode::Best).prune_oof_rel_tol, None);

        // 2. Lift-anchored tolerance protects low-SNR tasks from variance wipeout.
        // R^2 = 0.01 -> null_err = 1.0, base_err = 0.995, lift = 0.005.
        // Naive 0.1% * 0.995 = 0.000995 (20% of lift), whereas lift anchor caps at 0.015 * 0.005 = 0.000075.
        let low_snr_rise = prune_max_rise(0.995, 1.0, 0.001);
        assert!((low_snr_rise - 0.000075).abs() < 1e-12, "low_snr_rise={low_snr_rise}");
        // High-SNR task: null_err = 4000, base_err = 500 -> capped by 0.1% * 500 = 0.5.
        let high_snr_rise = prune_max_rise(500.0, 4000.0, 0.001);
        assert!((high_snr_rise - 0.5).abs() < 1e-12, "high_snr_rise={high_snr_rise}");
        // Zero/negative lift or zero error -> never prunes.
        assert_eq!(prune_max_rise(1.0, 1.0, 0.001), 0.0);
        assert_eq!(prune_max_rise(1.05, 1.0, 0.001), 0.0);
        assert_eq!(prune_max_rise(0.0, 1.0, 0.001), 0.0);

        // 3. Redundant expensive chain is dropped on high-SNR data, while a signal-carrying
        // chain on low-SNR data is preserved by the lift anchor.
        let n = 400usize;
        let mut rng = Rng::new(77);
        let y_hi: Vec<f64> = (0..n).map(|i| (i as f64 / 40.0) + 0.1 * normal(&mut rng)).collect();
        let e0: Vec<f64> = (0..n).map(|_| 0.10 * normal(&mut rng)).collect();
        let c0: Vec<f64> = (0..n).map(|i| y_hi[i] + e0[i]).collect();
        // Expensive chain c1 has ~0.40x noise so optimal blend weight is ~5% with <0.1% RMSE gain.
        let c1: Vec<f64> = (0..n).map(|i| y_hi[i] + 0.35 * normal(&mut rng)).collect();
        let cfg = AutoConfig::regression(AutoMode::Standard);
        let oofs = vec![c0, c1];
        let fams = vec!["l2", "l2"];
        let costs = vec![100.0, 5000.0];
        let (base_w, _, base_err) = select_regression_weights(&y_hi, &oofs, &fams, &cfg, None, None);
        assert!(base_w[0] > 0.5 && base_w[1] > 0.0, "expected c0 dominant and c1 small weight: {base_w:?}");
        // Verify base_err vs c0 alone is within 0.5%, then test pruning with a matching budget.
        let c0_err = eval_task_error(&y_hi, &oofs[0], &cfg);
        let gain_rel = (c0_err - base_err) / base_err;
        assert!(gain_rel > 0.0 && gain_rel < 0.10, "unexpected gain_rel={gain_rel}");
        // Budget slightly above gain_rel drops expensive c1; budget below gain_rel preserves c1.
        let pruned = prune_chains_cost_aware(&y_hi, &oofs, &fams, &costs, &base_w, base_err, &cfg, gain_rel * 1.5, None, None);
        let (pw, _, perr) = pruned.expect("expected expensive low-gain chain c1 to be pruned");
        assert_eq!(pw[1], 0.0, "expensive redundant chain c1 should be dropped");
        assert!((pw[0] - 1.0).abs() < 1e-12);
        assert!((perr - c0_err).abs() < 1e-12);
        assert!(
            prune_chains_cost_aware(&y_hi, &oofs, &fams, &costs, &base_w, base_err, &cfg, gain_rel * 0.5, None, None).is_none(),
            "chain exceeding budget must not be pruned"
        );

        // 4. Standard lr scaling raises all chains to >= 0.06 and sets ord12_gpd constant-leaf,
        // while Best retains lr = 0.03 and linear-leaf ord12_gpd.
        let p = DatasetProfile::from_data(2000, 12, &[false; 12], &y_hi, Task::Regression);
        let fast_specs = build_chain_specs(&p, Task::Regression, AutoMode::Fast);
        let std_specs = build_chain_specs(&p, Task::Regression, AutoMode::Standard);
        let best_specs = build_chain_specs(&p, Task::Regression, AutoMode::Best);
        assert!(fast_specs.iter().all(|s| s.cfg.lr >= 0.06));
        assert!(std_specs.iter().all(|s| s.cfg.lr >= 0.06));
        assert!(best_specs.iter().any(|s| (s.cfg.lr - 0.03).abs() < 1e-12));
        let std_ord = std_specs.iter().find(|s| s.head == RegHead::OrdinalGpd).unwrap();
        let best_ord = best_specs.iter().find(|s| s.head == RegHead::OrdinalGpd).unwrap();
        assert!(std_ord.cfg.linear_lambda.is_none(), "Standard ord12_gpd must be constant-leaf");
        assert!(best_ord.cfg.linear_lambda.is_some(), "Best ord12_gpd keeps linear leaves");

        // 5. Pooled OOF backward-scan truncation trims flat high-SNR tails while protecting low-SNR.
        let mut hi_curve = Vec::with_capacity(201);
        for r in 0..=200 {
            let v = if r <= 50 { 1.0 - 0.98 * (r as f64 / 50.0) } else { 0.02 - 1e-5 * ((r - 50) as f64 / 150.0) };
            hi_curve.push(v);
        }
        let r_hi = pooled_oof_truncation_round(&[&hi_curve, &hi_curve], &[100.0, 100.0], Some(1.0), 0.0015, 0.005);
        assert!(r_hi.is_some_and(|r| r <= 55), "expected flat high-SNR tail truncated near 50, got {r_hi:?}");

        let lo_curve: Vec<f64> = (0..=100).map(|r| 1.0 - 0.01 * (r as f64 / 100.0)).collect();
        let r_lo = pooled_oof_truncation_round(&[&lo_curve, &lo_curve], &[100.0, 100.0], Some(1.0), 0.0015, 0.005);
        assert!(r_lo.map_or(true, |r| r >= 99), "low-SNR signal must not be truncated early, got {r_lo:?}");

        // 6. Heavy-tail regression pruning must score on the fixed Option-B stabilized target so
        // an extreme outlier cannot hijack backward pruning into dropping the robust head.
        let mut rng_ht = Rng::new(77);
        let n_ht = 2000;
        let mut y_ht = Vec::with_capacity(n_ht);
        let mut p_ord = Vec::with_capacity(n_ht);
        let mut p_tw = Vec::with_capacity(n_ht);
        let mut p_l2 = Vec::with_capacity(n_ht);
        for _ in 0..n_ht {
            let sig = normal(&mut rng_ht);
            let pareto = rng_ht.uniform().clamp(1e-5, 1.0).powf(-0.55) - 1.0;
            y_ht.push(5.0 + sig + pareto);
            p_ord.push(5.0 + 0.9 * sig + 0.1 * normal(&mut rng_ht));
            p_tw.push(5.0 + 0.7 * sig + 0.35 * normal(&mut rng_ht));
            p_l2.push(5.0 + 0.4 * sig + 0.8 * normal(&mut rng_ht));
        }
        // Inject one extreme claim where noisy L2 happens to jump higher, making raw RMSE prefer p_l2.
        y_ht[0] = 50_000.0;
        p_l2[0] = 500.0;
        let ht_oofs = vec![p_l2, p_tw, p_ord];
        let ht_fams = vec!["l2", "tweedie", "ordinal_gpd"];
        let ht_costs = vec![10.0, 200.0, 5000.0];
        let raw_l2_err = eval_task_error(&y_ht, &ht_oofs[0], &cfg);
        let raw_ord_err = eval_task_error(&y_ht, &ht_oofs[2], &cfg);
        assert!(raw_l2_err < raw_ord_err, "setup: raw RMSE must prefer noisy l2 on the outlier");
        let (ht_w, _, ht_err) = select_regression_weights(&y_ht, &ht_oofs, &ht_fams, &cfg, None, None);
        assert!(ht_w[2] > 0.7, "Option B should keep ordinal_gpd dominant: {ht_w:?}");
        if let Some((pw, _, _)) = prune_chains_cost_aware(&y_ht, &ht_oofs, &ht_fams, &ht_costs, &ht_w, ht_err, &cfg, 0.001, None, None) {
            assert!(pw[2] > 0.7, "pruning must not drop robust ordinal_gpd on heavy tail: {pw:?}");
        }
    }

    #[test]
    fn low_snr_weighted_stacking_huber_and_fit_summary() {
        // 1. Weighted OOF stacking respects sample_weight (downweighted corrupted rows cannot flip selection).
        let n = 300usize;
        let mut rng = Rng::new(1234);
        let y: Vec<f64> = (0..n).map(|i| if i < 200 { normal(&mut rng) } else { 10.0 + normal(&mut rng) }).collect();
        // Chain 0 is accurate on high-weight rows (0..200), wrong on downweighted rows (200..300).
        // Chain 1 is accurate on downweighted rows (200..300), wrong on high-weight rows (0..200).
        let c0: Vec<f64> = (0..n).map(|i| if i < 200 { y[i] + 0.05 * normal(&mut rng) } else { 0.0 }).collect();
        let c1: Vec<f64> = (0..n).map(|i| if i < 200 { 0.0 } else { y[i] + 0.05 * normal(&mut rng) }).collect();
        let w: Vec<f64> = (0..n).map(|i| if i < 200 { 1.0 } else { 1e-4 }).collect();
        let cfg = AutoConfig::regression(AutoMode::Standard);
        let (w_unw, _, _) = select_regression_weights(&y, &[c0.clone(), c1.clone()], &["l2", "l2"], &cfg, None, None);
        let (w_wtd, _, _) = select_regression_weights(&y, &[c0.clone(), c1.clone()], &["l2", "l2"], &cfg, Some(&w), None);
        assert!(w_unw[1] > 0.9, "unweighted stacking should prefer c1 on large errors: {w_unw:?}");
        assert!(w_wtd[0] > 0.9, "weighted stacking must prefer c0 on high-weight rows: {w_wtd:?}");

        // 2. Huber-IRLS RidgeModel resists gross outliers that corrupt L2 RidgeModel.
        let m = 500usize;
        let x0: Vec<f64> = (0..m).map(|_| normal(&mut rng)).collect();
        let x1: Vec<f64> = (0..m).map(|_| normal(&mut rng)).collect();
        let mut y_out: Vec<f64> = (0..m).map(|i| 1.5 * x0[i] - 0.8 * x1[i] + 0.5 * normal(&mut rng)).collect();
        for i in (0..m).step_by(20) {
            y_out[i] += if i % 40 == 0 { 80.0 } else { -80.0 };
        }
        let cols_r = vec![x0, x1];
        let rg_l2 = RidgeModel::fit(&cols_r, &[false, false], &y_out);
        let rg_hb = RidgeModel::fit_huber_with(&cols_r, &[false, false], &y_out, 2.0, SmoothOptions::default());
        assert!((rg_hb.coef[0] - 1.5).abs() < 0.25, "Huber ridge slope 0 drifted: {:?}", rg_hb.coef);
        assert!((rg_hb.coef[1] + 0.8).abs() < 0.25, "Huber ridge slope 1 drifted: {:?}", rg_hb.coef);
        let err_hb = (rg_hb.coef[0] - 1.5).abs() + (rg_hb.coef[1] + 0.8).abs();
        let err_l2 = (rg_l2.coef[0] - 1.5).abs() + (rg_l2.coef[1] + 0.8).abs();
        assert!(err_hb < err_l2, "Huber ridge ({err_hb:.3}) should beat L2 ridge ({err_l2:.3}) under gross outliers");

        // 3. Explicit PseudoHuber + AutoMode::Standard end-to-end fit, fit_summary, and serde roundtrip.
        let n_p = 600usize;
        let x_p: Vec<Vec<f64>> = (0..6).map(|_| (0..n_p).map(|_| normal(&mut rng)).collect()).collect();
        let mut y_p: Vec<f64> = (0..n_p).map(|i| 0.35 * x_p[0][i] - 0.25 * x_p[1][i] + normal(&mut rng)).collect();
        for i in (0..n_p).step_by(25) {
            y_p[i] += if i % 50 == 0 { 12.0 } else { -12.0 };
        }
        let w_p: Vec<f64> = (0..n_p).map(|i| if i % 5 == 0 { 0.2 } else { 1.0 }).collect();
        let mut cfg_ph = AutoConfig::regression(AutoMode::Standard);
        cfg_ph.n_folds = 4;
        cfg_ph.regression_loss = RegressionLoss::PseudoHuber { delta: None };
        let out_ph = AutoModel::fit_with(
            &x_p,
            &[false; 6],
            &y_p,
            AutoFitOptions { sample_weight: Some(&w_p), ..Default::default() },
            &cfg_ph,
        )
        .unwrap();
        let summ = out_ph.model.fit_summary();
        assert_eq!(summ.mode, "standard");
        assert_eq!(summ.regression_loss, "pseudo_huber");
        assert!(summ.weighted);
        assert!(summ.resolved_huber_delta.is_some_and(|d| d > 0.0));
        assert!(!summ.selected_chains.is_empty());
        assert!(summ.selected_chains.iter().all(|c| c.family == "pseudo_huber"));
        let p_before = out_ph.model.predict(&x_p).unwrap();
        assert!(p_before.iter().all(|v| v.is_finite()));

        #[cfg(feature = "serde")]
        {
            let sj = out_ph.model.fit_summary_json().unwrap();
            assert!(sj.contains("\"regression_loss\":\"pseudo_huber\""));
            let mj = out_ph.model.to_json().unwrap();
            let loaded = AutoModel::from_json(&mj).unwrap();
            let p_after = loaded.predict(&x_p).unwrap();
            for (a, b) in p_before.iter().zip(&p_after) {
                assert!((a - b).abs() < 1e-12, "serde mismatch {a} vs {b}");
            }
        }

        // 4. Invalid PseudoHuber delta is rejected cleanly.
        let mut bad_cfg = AutoConfig::regression(AutoMode::Fast);
        bad_cfg.regression_loss = RegressionLoss::PseudoHuber { delta: Some(0.0) };
        assert!(AutoModel::fit(&x_p, &[false; 6], &y_p, &bad_cfg).is_err());

        // 5. frac_neg > 0.01 guards mostly-positive targets; Best low-SNR bands emit clean Huber-only chains.
        let mut y_mostly_pos: Vec<f64> = (0..n_p).map(|i| if i == 0 { -1e-4 } else { (i as f64 + 1.0) * 0.1 }).collect();
        y_mostly_pos[1] = 1000.0;
        let prof_pos = DatasetProfile::from_data(n_p, 6, &[false; 6], &y_mostly_pos, Task::Regression);
        assert!(!prof_pos.is_nonnegative && prof_pos.frac_neg < 0.01);
        assert!(!is_signed_heavy_profile(&prof_pos), "0.17% negative should not trigger signed heavy-tail");

        let mut prof_low = DatasetProfile::from_data(n_p, 6, &[false; 6], &y_p, Task::Regression);
        prof_low.frac_neg = 0.5;
        prof_low.sd_over_rob = 2.0;
        assert!(is_signed_heavy_profile(&prof_low));
        let best_low = build_best_regression_extra_specs(&prof_low, 1.5, BestLowSnrBand::LowSnrHuberOnly);
        assert_eq!(best_low.len(), 5);
        assert!(best_low.iter().all(|c| c.f0 == F0Kind::HuberRidge && matches!(c.head, RegHead::PseudoHuber { .. })));
        let best_mid = build_best_regression_extra_specs(&prof_low, 1.5, BestLowSnrBand::MidSnrBridge);
        assert!(best_mid.iter().any(|c| c.name == "deep_const_fine"));
        assert!(best_mid.iter().any(|c| c.name == "huber_d5_reg"));
        let best_hi = build_best_regression_extra_specs(&prof_low, 1.5, BestLowSnrBand::NormalBest);
        assert!(best_hi.iter().any(|c| c.name == "deep_const_fine"));
        assert!(!best_hi.iter().any(|c| c.name == "huber_d5_reg"));

        // 6. All-categorical (n_num == 0) signed heavy-tail AutoMode::Best smoke test:
        // verifies two_stage_best runs cleanly without fitting numeric smoothers.
        let n_cat_rows = 300usize;
        let x_cat: Vec<Vec<f64>> = (0..4)
            .map(|_| (0..n_cat_rows).map(|_| (rng.next_u64() % 6) as f64).collect())
            .collect();
        let mut y_cat: Vec<f64> = (0..n_cat_rows)
            .map(|i| 0.3 * (x_cat[0][i] - 2.5) + normal(&mut rng))
            .collect();
        for i in (0..n_cat_rows).step_by(20) {
            y_cat[i] += if i % 40 == 0 { 15.0 } else { -15.0 };
        }
        let mut cfg_cat_best = AutoConfig::regression(AutoMode::Best);
        cfg_cat_best.n_folds = 3;
        let out_cat = AutoModel::fit(&x_cat, &[true; 4], &y_cat, &cfg_cat_best).unwrap();
        let p_cat = out_cat.predict(&x_cat).unwrap();
        assert!(p_cat.iter().all(|v| v.is_finite()));
        assert!(out_cat.folds.iter().all(|fg| fg.gam.is_none() && fg.ridge.is_none() && fg.huber_ridge.is_none()));

        // 7. End-to-end AutoMode::Best two-stage low-SNR vs high-SNR band test:
        // low-SNR signed heavy-tail selects Huber-only expansion (no deep_const_fine),
        // while high-SNR signed heavy-tail keeps normal Best chains.
        let n_b = 400usize;
        let x_b: Vec<Vec<f64>> = (0..5).map(|_| (0..n_b).map(|_| normal(&mut rng)).collect()).collect();
        let mut y_b_low: Vec<f64> = (0..n_b).map(|i| 0.08 * x_b[0][i] + normal(&mut rng)).collect();
        let mut y_b_hi: Vec<f64> = (0..n_b).map(|i| 1.5 * x_b[0][i] * x_b[1][i] + 0.3 * normal(&mut rng)).collect();
        for i in (0..n_b).step_by(20) {
            let sp = if i % 40 == 0 { 10.0 } else { -10.0 };
            y_b_low[i] += sp;
            y_b_hi[i] += sp;
        }
        let mut cfg_b = AutoConfig::regression(AutoMode::Best);
        cfg_b.n_folds = 3;
        let m_low = AutoModel::fit(&x_b, &[false; 5], &y_b_low, &cfg_b).unwrap();
        assert!(!m_low.selected_configs.iter().any(|(name, _)| name.contains("deep_const_fine") || name.contains("const_fine")));
        let m_hi = AutoModel::fit(&x_b, &[false; 5], &y_b_hi, &cfg_b).unwrap();
        assert!(m_hi.predict(&x_b).unwrap().iter().all(|v| v.is_finite()));

        // 8. F0Kind::Gam + RegHead::PseudoHuber fit/predict parity regression check:
        // directly locks down the Round 1 double-counting bug (OOF vs predict scale must match).
        let n_g = 360usize;
        let x_g: Vec<Vec<f64>> = (0..3).map(|_| (0..n_g).map(|_| normal(&mut rng)).collect()).collect();
        let y_g: Vec<f64> = (0..n_g)
            .map(|i| x_g[0][i].powi(2) - 0.5 * x_g[1][i] + 0.25 * normal(&mut rng))
            .collect();
        let gam_m = SplineGamModel::fit_with(&x_g, &[false; 3], &y_g, SmoothOptions::default());
        let gam_p = gam_m.predict(&x_g);
        let binner_g = Binner::fit_with_categorical(&x_g, &[false; 3]);
        let d_g = binner_g.apply(&x_g);
        let mcfg_g = Config {
            tree_type: TreeType::Oblivious { depth: 4 },
            lr: 0.05,
            max_rounds: 60,
            patience: 20,
            lambda_l2: 20.0,
            ..Config::default()
        };
        let tree_g = Model::fit_with(
            &d_g,
            &y_g,
            FitOptions { init_tr: Some(&gam_p), ..Default::default() },
            Loss::PseudoHuber { delta: 1.5 },
            &mcfg_g,
        );
        let pred_g: Vec<f64> = tree_g.predict(&d_g).into_iter().zip(&gam_p).map(|(r, f)| r + f).collect();
        let mean_y = y_g.iter().sum::<f64>() / n_g as f64;
        let mean_p = pred_g.iter().sum::<f64>() / n_g as f64;
        let var_y = y_g.iter().map(|v| (v - mean_y).powi(2)).sum::<f64>() / n_g as f64;
        let var_p = pred_g.iter().map(|v| (v - mean_p).powi(2)).sum::<f64>() / n_g as f64;
        let cov = y_g.iter().zip(&pred_g).map(|(a, b)| (a - mean_y) * (b - mean_p)).sum::<f64>() / n_g as f64;
        let sd_ratio = (var_p / var_y).sqrt();
        let slope = cov / var_p.max(1e-12);
        assert!(sd_ratio > 0.85 && sd_ratio < 1.15, "GAM+PseudoHuber PredSD ratio drifted: {sd_ratio:.3}");
        assert!(slope > 0.85 && slope < 1.15, "GAM+PseudoHuber calibration slope drifted: {slope:.3}");
    }

    #[cfg(feature = "serde")]
    #[test]
    fn auto_model_compile_rebuilds_raw_deserialized_caches() {
        let mut rng = Rng::new(20261211);
        let n = 240usize;
        let x: Vec<Vec<f64>> = (0..4).map(|_| (0..n).map(|_| normal(&mut rng)).collect()).collect();
        let y: Vec<f64> = (0..n).map(|i| 1.5 * x[0][i] - 0.8 * x[1][i].powi(2) + 0.3 * normal(&mut rng)).collect();
        let mut cfg = AutoConfig::regression(AutoMode::Fast);
        cfg.n_folds = 3;
        let orig = AutoModel::fit(&x, &[false; 4], &y, &cfg).unwrap();
        let ram_orig = orig.compiled_ram_bytes();
        assert!(ram_orig > 0);
        let p_orig = orig.predict(&x).unwrap();

        // Raw serde::Deserialize skips `#[serde(skip)]` caches (same as bincode/postcard).
        let json = orig.to_json().unwrap();
        let mut raw: AutoModel = serde_json::from_str(&json).unwrap();
        assert_eq!(raw.compiled_ram_bytes(), 0);
        assert!(raw.folds.iter().all(|f| f.used_mask.is_empty() && f.lin_used_mask.is_empty()));

        raw.compile();
        assert_eq!(raw.compiled_ram_bytes(), ram_orig);
        assert!(raw.folds.iter().all(|f| f.used_mask.len() == 4 && f.lin_used_mask.len() == 4));
        let p_compiled = raw.predict(&x).unwrap();
        let via_from_json = AutoModel::from_json(&json).unwrap();
        let p_from_json = via_from_json.predict(&x).unwrap();
        for ((a, b), c) in p_orig.iter().zip(&p_compiled).zip(&p_from_json) {
            assert_eq!(b.to_bits(), c.to_bits(), "compile() must match from_json() bit-for-bit: {b} vs {c}");
            assert!((a - b).abs() < 1e-8, "compile() prediction drifted from orig: {a} vs {b}");
        }

        // Clearing caches in-memory (simulating bit-exact binary formats like bincode) and calling
        // compile() must restore bit-identical predictions to `orig`.
        let mut cloned = orig.clone();
        for fg in &mut cloned.folds {
            fg.used_mask.clear();
            fg.lin_used_mask.clear();
        }
        cloned.compile();
        let p_cloned = cloned.predict(&x).unwrap();
        for (a, b) in p_orig.iter().zip(&p_cloned) {
            assert_eq!(a.to_bits(), b.to_bits(), "in-memory compile() mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn signed_heavy_high_snr_auto_huber_and_bit_identity_guards() {
        let mut rng = Rng::new(202612119);
        let n_tr = 600usize;
        let n_te = 300usize;
        let d = 5usize;
        let is_cat = [false; 5];
        let x_tr: Vec<Vec<f64>> = (0..d).map(|_| (0..n_tr).map(|_| normal(&mut rng)).collect()).collect();
        let x_te: Vec<Vec<f64>> = (0..d).map(|_| (0..n_te).map(|_| normal(&mut rng)).collect()).collect();

        // 1. Thin-tailed signed target (e.g. log(rv)): Auto must be bit-identical to L2!
        let y_thin: Vec<f64> = (0..n_tr)
            .map(|i| -3.0 + 0.6 * x_tr[0][i] - 0.4 * x_tr[1][i] + 0.3 * normal(&mut rng))
            .collect();
        for mode in [AutoMode::Fast, AutoMode::Standard] {
            let mut c_au = AutoConfig::regression(mode);
            c_au.n_folds = 3;
            let mut c_l2 = c_au.clone();
            c_l2.regression_loss = RegressionLoss::L2;
            let p_au = AutoModel::fit(&x_tr, &is_cat, &y_thin, &c_au).unwrap().predict(&x_te).unwrap();
            let p_l2 = AutoModel::fit(&x_tr, &is_cat, &y_thin, &c_l2).unwrap().predict(&x_te).unwrap();
            for (a, b) in p_au.iter().zip(&p_l2) {
                assert_eq!(a.to_bits(), b.to_bits(), "thin-tailed {mode:?} Auto must match L2 bit-for-bit");
            }
        }

        // 2. Non-negative heavy-tailed target (EHTR-like): Auto must be bit-identical to L2!
        let y_pos: Vec<f64> = (0..n_tr)
            .map(|i| (1.5 + 0.5 * x_tr[0][i] + rng.uniform().clamp(1e-4, 1.0).powf(-0.45)).max(0.0))
            .collect();
        for mode in [AutoMode::Fast, AutoMode::Standard] {
            let mut c_au = AutoConfig::regression(mode);
            c_au.n_folds = 3;
            let mut c_l2 = c_au.clone();
            c_l2.regression_loss = RegressionLoss::L2;
            let p_au = AutoModel::fit(&x_tr, &is_cat, &y_pos, &c_au).unwrap().predict(&x_te).unwrap();
            let p_l2 = AutoModel::fit(&x_tr, &is_cat, &y_pos, &c_l2).unwrap().predict(&x_te).unwrap();
            for (a, b) in p_au.iter().zip(&p_l2) {
                assert_eq!(a.to_bits(), b.to_bits(), "non-negative {mode:?} Auto must match L2 bit-for-bit");
            }
        }

        // 3. High-SNR signed extreme-tail target (ERCOT RTM-like spikes): Auto Fast & Standard
        // must activate Huber and beat L2 on Pseudo-Huber loss and RMSE.
        let mut y_tr_ext = Vec::with_capacity(n_tr);
        for i in 0..n_tr {
            let sig = 2.0 * x_tr[0][i] - 1.2 * x_tr[1][i] + 0.8 * x_tr[2][i].abs();
            let mut eps = 0.5 * normal(&mut rng);
            if i % 37 == 0 {
                eps += if i % 74 == 0 { 60.0 } else { -35.0 };
            }
            y_tr_ext.push(sig + eps);
        }
        let y_te_ext: Vec<f64> = (0..n_te)
            .map(|i| 2.0 * x_te[0][i] - 1.2 * x_te[1][i] + 0.8 * x_te[2][i].abs() + 0.5 * normal(&mut rng))
            .collect();
        let delta = 1.5 * weighted_mad_sigma(&y_tr_ext, None);
        for mode in [AutoMode::Fast, AutoMode::Standard] {
            let mut c_au = AutoConfig::regression(mode);
            c_au.n_folds = 3;
            let mut c_l2 = c_au.clone();
            c_l2.regression_loss = RegressionLoss::L2;
            let m_au = AutoModel::fit(&x_tr, &is_cat, &y_tr_ext, &c_au).unwrap();
            let m_l2 = AutoModel::fit(&x_tr, &is_cat, &y_tr_ext, &c_l2).unwrap();
            let p_au = m_au.predict(&x_te).unwrap();
            let p_l2 = m_l2.predict(&x_te).unwrap();
            let ph_au = weighted_pseudo_huber_loss(&y_te_ext, &p_au, None, delta);
            let ph_l2 = weighted_pseudo_huber_loss(&y_te_ext, &p_l2, None, delta);
            let rmse_au = (y_te_ext.iter().zip(&p_au).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / n_te as f64).sqrt();
            let rmse_l2 = (y_te_ext.iter().zip(&p_l2).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / n_te as f64).sqrt();
            assert!(
                ph_au < ph_l2 * 0.80 && rmse_au < rmse_l2 * 0.80,
                "{mode:?} Auto must crush L2 on signed extreme-tail target: ph {ph_au:.3} vs {ph_l2:.3}, rmse {rmse_au:.3} vs {rmse_l2:.3}"
            );
        }
    }

    #[test]
    fn pooled_oof_truncation_edge_cases_zero_tree_end_to_end_and_pure_noise() {
        // 1. r_max == 1 degrading must truncate to Some(0).
        let c1_deg = [1.0, 1.05];
        assert_eq!(pooled_oof_truncation_round(&[&c1_deg, &c1_deg], &[1.0, 1.0], None, 0.0015, 0.005), Some(0));

        // 2. r_best == 0 (F0-only beats all boosting rounds across pooled folds) -> Some(0).
        let c_f0_best_a = [1.00, 1.02, 1.04];
        let c_f0_best_b = [1.00, 0.99, 1.01];
        assert_eq!(
            pooled_oof_truncation_round(&[&c_f0_best_a, &c_f0_best_b], &[1.0, 1.0], Some(1.10), 0.0015, 0.005),
            Some(0)
        );

        // 3. l2_null <= l_min < pooled[0]: beneficial trees over a worse-than-null F0 must NOT truncate to 0.
        let c_recover = [1.20, 1.12, 1.05, 1.04, 1.04];
        let r_rec = pooled_oof_truncation_round(&[&c_recover, &c_recover], &[1.0, 1.0], Some(1.00), 0.0015, 0.005);
        assert!(r_rec.is_some_and(|r| r >= 2), "beneficial trees over high pooled[0] were dropped: {r_rec:?}");

        // 4. pooled[0] <= l_min + tau (negligible improvement over F0) -> Some(0).
        let c_flat = [1.0001, 1.00005, 1.0000, 1.0000];
        assert_eq!(
            pooled_oof_truncation_round(&[&c_flat, &c_flat], &[1.0, 1.0], Some(1.50), 0.0015, 0.005),
            Some(0)
        );

        // 5. End-to-end AutoModel::fit + predict (+ serde roundtrip) with zero-tree truncation on pure linear data.
        let mut rng = Rng::new(31415);
        let n_lin = 600usize;
        let x_lin: Vec<Vec<f64>> = (0..4).map(|_| (0..n_lin).map(|_| normal(&mut rng)).collect()).collect();
        let is_cat_lin = vec![false; 4];
        let y_lin: Vec<f64> = (0..n_lin).map(|i| 2.0 + 3.0 * x_lin[0][i] - 1.5 * x_lin[1][i]).collect();
        let mut cfg_lin = AutoConfig::regression(AutoMode::Fast);
        cfg_lin.n_folds = 3;
        let mut m_lin = AutoModel::fit(&x_lin, &is_cat_lin, &y_lin, &cfg_lin).unwrap();
        // Force 0-tree compile path explicitly as well as verifying natural fit prediction.
        for fg in &mut m_lin.folds {
            for (_, _, _, tm) in &mut fg.models {
                tm.base.trees.truncate(0);
                tm.base.compile_in_place();
            }
        }
        let p_zero = m_lin.predict(&x_lin).unwrap();
        assert!(p_zero.iter().all(|v| v.is_finite()));
        let rmse_zero = (y_lin.iter().zip(&p_zero).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / n_lin as f64).sqrt();
        assert!(rmse_zero < 0.05, "0-tree F0-only AutoModel predict failed: rmse={rmse_zero:.4}");
        #[cfg(feature = "serde")]
        {
            let rt = AutoModel::from_json(&m_lin.to_json().unwrap()).unwrap();
            let p_rt = rt.predict(&x_lin).unwrap();
            let max_d = p_zero.iter().zip(&p_rt).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
            assert!(max_d < 1e-12, "0-tree serde JSON roundtrip drifted by {max_d:e}");
        }

        // 6. Pure-noise heavy-tailed synthetic (n=4000, p=20): AutoMode::Fast OOF skill >= -0.002.
        let n_pn = 4000usize;
        let p_pn = 20usize;
        let x_pn: Vec<Vec<f64>> = (0..p_pn).map(|_| (0..n_pn).map(|_| normal(&mut rng)).collect()).collect();
        let is_cat_pn = vec![false; p_pn];
        let y_pn: Vec<f64> = (0..n_pn)
            .map(|_| {
                let z = normal(&mut rng);
                let c = normal(&mut rng).powi(2) + normal(&mut rng).powi(2) + normal(&mut rng).powi(2);
                0.3 * z / (c / 3.0).sqrt().max(1e-6)
            })
            .collect();
        let mean_y = y_pn.iter().sum::<f64>() / n_pn as f64;
        let var_y = y_pn.iter().map(|&v| (v - mean_y).powi(2)).sum::<f64>() / n_pn as f64;
        let out_pn = AutoModel::fit_with(
            &x_pn,
            &is_cat_pn,
            &y_pn,
            AutoFitOptions::default(),
            &AutoConfig::regression(AutoMode::Fast),
        )
        .unwrap();
        let mse_pn = y_pn.iter().zip(&out_pn.oof).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / n_pn as f64;
        let skill_pn = 1.0 - mse_pn / var_y;
        assert!(skill_pn >= -0.002, "pure-noise heavy-tailed Fast OOF skill={skill_pn:+.5} < -0.002");
    }

    #[test]
    fn auto_fit_respects_tight_time_limit() {
        let mut rng = Rng::new(909);
        let n = 400usize;
        let x: Vec<Vec<f64>> = (0..6).map(|_| (0..n).map(|_| normal(&mut rng)).collect()).collect();
        let y: Vec<f64> = (0..n).map(|i| 1.5 * x[0][i] - 0.7 * x[1][i] + 0.2 * normal(&mut rng)).collect();
        let mut cfg = AutoConfig::regression(AutoMode::Best);
        cfg.n_folds = 3;
        cfg.time_limit = Some(0.05);
        let out = AutoModel::fit_with(&x, &[false; 6], &y, AutoFitOptions::default(), &cfg).unwrap();
        let preds = out.model.predict(&x).unwrap();
        assert_eq!(preds.len(), n);
        assert!(preds.iter().all(|v| v.is_finite()));
        assert!(out.oof.iter().all(|v| v.is_finite()));

        // Huge time_limit must not panic on Duration/Instant overflow.
        cfg.time_limit = Some(1e20);
        cfg.mode = AutoMode::Fast;
        let out_huge = AutoModel::fit_with(&x, &[false; 6], &y, AutoFitOptions::default(), &cfg).unwrap();
        assert_eq!(out_huge.oof.len(), n);

        // Negative or NaN time_limit returns InvalidInput.
        cfg.time_limit = Some(-1.0);
        assert!(AutoModel::fit_with(&x, &[false; 6], &y, AutoFitOptions::default(), &cfg).is_err());
        cfg.time_limit = Some(f64::NAN);
        assert!(AutoModel::fit_with(&x, &[false; 6], &y, AutoFitOptions::default(), &cfg).is_err());
    }

    #[test]
    fn temporal_folds_refit_covers_latest_chunk() {
        // Construct a 10-block temporal series where the 10th (latest) chunk shifts level by +5.0.
        // Without a full-data refit, chunk 10 is never in any fold's training set, so predictions
        // on a test point in the latest regime would stay near 0 instead of ~5.0.
        let mut rng = Rng::new(4242);
        let n_blocks = 10usize;
        let per_block = 40usize;
        let n = n_blocks * per_block;
        let mut time = Vec::with_capacity(n);
        let mut x0 = Vec::with_capacity(n);
        let mut x1 = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for b in 0..n_blocks {
            let level = if b == n_blocks - 1 { 5.0 } else { 0.0 };
            for _ in 0..per_block {
                time.push(b as f64);
                let a = normal(&mut rng);
                let c = normal(&mut rng);
                x0.push(a);
                x1.push(b as f64);
                y.push(level + 0.5 * a + 0.1 * c);
            }
        }
        let folds = make_temporal_folds(&time, 5).unwrap();
        let mut cfg = AutoConfig::regression(AutoMode::Fast);
        cfg.n_folds = 5;
        // Heavy recency weight on the latest chunk so the refitted model tracks the +5.0 shift.
        let weights: Vec<f64> = time
            .iter()
            .map(|&t| if t >= (n_blocks - 1) as f64 { 20.0 } else { 0.05 })
            .collect();
        let out = AutoModel::fit_with(
            &[x0, x1],
            &[false, false],
            &y,
            AutoFitOptions {
                sample_weight: Some(&weights),
                folds: Some(&folds),
                ..Default::default()
            },
            &cfg,
        )
        .unwrap();
        assert_eq!(out.model.folds.len(), 1, "expected single full-data refit FoldGroup for temporal folds");
        let preds = out.model.predict(&[vec![0.0], vec![(n_blocks - 1) as f64]]).unwrap();
        assert!(preds[0] > 3.5, "full-data refit did not learn latest chunk level: pred={:.3}", preds[0]);
    }

    #[test]
    fn auto_fit_with_init_and_oof_cal_slope() {
        let mut rng = Rng::new(777);
        let n = 400usize;
        let x0: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
        let x1: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
        let init: Vec<f64> = x0.iter().map(|&a| 2.0 * a).collect();
        let y: Vec<f64> = (0..n)
            .map(|i| init[i] + 1.5 * x1[i].sin() + 0.1 * normal(&mut rng))
            .collect();

        let mut cfg = AutoConfig::regression(AutoMode::Fast);
        cfg.n_folds = 4;
        let out = AutoModel::fit_with(
            &[x0.clone(), x1.clone()],
            &[false, false],
            &y,
            AutoFitOptions {
                init: Some(&init),
                ..Default::default()
            },
            &cfg,
        )
        .unwrap();

        let summary = out.model.fit_summary();
        let slope = summary.oof_cal_slope.expect("regression summary must include oof_cal_slope");
        assert!((slope - 1.0).abs() < 0.25, "unexpected calibration slope: {slope:.3}");

        let pred_resid = out.model.predict(&[x0, x1]).unwrap();
        let mse_total = y
            .iter()
            .zip(init.iter().zip(&pred_resid))
            .map(|(&yi, (&b, &r))| (yi - (b + r)).powi(2))
            .sum::<f64>()
            / n as f64;
        assert!(mse_total.sqrt() < 0.35, "init + residual rmse too high: {:.4}", mse_total.sqrt());

        // Reject wrong-length or non-finite init, and non-regression tasks.
        assert!(AutoModel::fit_with(&[vec![0.0; 10]], &[false], &vec![0.0; 10], AutoFitOptions { init: Some(&[0.0; 5]), ..Default::default() }, &cfg).is_err());
        assert!(AutoModel::fit_with(&[vec![0.0; 10]], &[false], &vec![0.0; 10], AutoFitOptions { init: Some(&[f64::NAN; 10]), ..Default::default() }, &cfg).is_err());
        let bin_cfg = AutoConfig::binary(AutoMode::Fast);
        assert!(AutoModel::fit_with(&[vec![0.0; 20]], &[false], &vec![0.0; 20], AutoFitOptions { init: Some(&[0.0; 20]), ..Default::default() }, &bin_cfg).is_err());
    }

    #[test]
    fn refit_commit_allowed_and_expired_deadline_preserves_fold_outs() {
        assert!(refit_commit_allowed(&[(0, 0), (12, 12), (8, 9)]));
        assert!(!refit_commit_allowed(&[(12, 12), (8, 2)]));

        let n = 120usize;
        let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let y: Vec<f64> = x.iter().map(|&v| 0.5 * v).collect();
        let folds = make_temporal_folds(&x, 3).unwrap();
        let mut cfg = AutoConfig::regression(AutoMode::Fast);
        cfg.n_folds = 3;
        cfg.time_limit = Some(0.0);
        let out = AutoModel::fit_with(
            &[x],
            &[false],
            &y,
            AutoFitOptions {
                folds: Some(&folds),
                ..Default::default()
            },
            &cfg,
        )
        .unwrap();
        let summary = out.model.fit_summary();
        assert!(summary.full_refit_discarded, "expired deadline must preserve CV fold ensemble");
        assert_eq!(out.model.folds.len(), 3);
    }

    fn fold_slices(cols: &[Vec<f64>], folds: &[(Vec<usize>, Vec<usize>)]) -> Vec<(Vec<Vec<f64>>, Vec<Vec<f64>>)> {
        folds
            .iter()
            .map(|(tr, va)| {
                let pick = |idx: &[usize]| cols.iter().map(|c| idx.iter().map(|&i| c[i]).collect()).collect();
                (pick(tr), pick(va))
            })
            .collect()
    }

    #[test]
    fn fold_cols_and_fold_init_equal_to_global_values_change_nothing() {
        let mut rng = Rng::new(901);
        let n = 300usize;
        let x0: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
        let x1: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
        let init: Vec<f64> = x0.iter().map(|&a| 2.0 * a).collect();
        let y: Vec<f64> = (0..n).map(|i| init[i] + x1[i].sin() + 0.1 * normal(&mut rng)).collect();
        let mut cfg = AutoConfig::regression(AutoMode::Fast);
        cfg.n_folds = 4;
        let folds = make_folds(&y, 4, Task::Regression, 3);
        let x = vec![x0, x1];
        let fold_cols = fold_slices(&x[1..], &folds);
        let fold_init = fold_slices(&[init.clone()], &folds)
            .into_iter()
            .map(|(mut tr, mut va)| (tr.remove(0), va.remove(0)))
            .collect::<Vec<_>>();
        let base = AutoFitOptions { folds: Some(&folds), init: Some(&init), ..Default::default() };
        let plain = AutoModel::fit_with(&x, &[false, false], &y, base, &cfg).unwrap();
        let per_fold = AutoModel::fit_with(
            &x,
            &[false, false],
            &y,
            AutoFitOptions { fold_cols: Some(&fold_cols), fold_init: Some(&fold_init), ..base },
            &cfg,
        )
        .unwrap();
        assert_eq!(plain.oof, per_fold.oof);
        assert_eq!(plain.model.predict(&x).unwrap(), per_fold.model.predict(&x).unwrap());
    }

    #[test]
    fn fold_cols_stop_out_of_fold_feature_leak_and_keep_predict_layout() {
        // Pure-noise target with a leave-one-out target mean as a stacked column: computed on all rows it
        // encodes each row's own y, and trees decode it on validation rows. Per fold, training rows get the
        // leave-one-out mean of that fold's training rows and validation rows get their plain mean.
        let mut rng = Rng::new(902);
        let n = 400usize;
        let noise: Vec<Vec<f64>> = (0..3).map(|_| (0..n).map(|_| normal(&mut rng)).collect()).collect();
        let y: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
        let total: f64 = y.iter().sum();
        let leaky: Vec<f64> = y.iter().map(|&v| (total - v) / (n - 1) as f64).collect();
        let folds = make_folds(&y, 4, Task::Regression, 5);
        let honest: Vec<(Vec<Vec<f64>>, Vec<Vec<f64>>)> = folds
            .iter()
            .map(|(tr, va)| {
                let s: f64 = tr.iter().map(|&i| y[i]).sum();
                let m = tr.len() as f64;
                (vec![tr.iter().map(|&i| (s - y[i]) / (m - 1.0)).collect()], vec![vec![s / m; va.len()]])
            })
            .collect();
        let mut x = noise.clone();
        x.push(leaky);
        let mut cfg = AutoConfig::regression(AutoMode::Fast);
        cfg.n_folds = 4;
        let is_cat = [false; 4];
        let oof_mse = |oof: &[f64]| oof.iter().zip(&y).map(|(p, t)| (p - t).powi(2)).sum::<f64>() / n as f64;
        let var_y = {
            let m = total / n as f64;
            y.iter().map(|v| (v - m).powi(2)).sum::<f64>() / n as f64
        };
        let opts = AutoFitOptions { folds: Some(&folds), ..Default::default() };
        let leaked = AutoModel::fit_with(&x, &is_cat, &y, opts, &cfg).unwrap();
        assert!(oof_mse(&leaked.oof) < 0.5 * var_y, "global stacked column should leak: {:.3}", oof_mse(&leaked.oof));
        let clean = AutoModel::fit_with(&x, &is_cat, &y, AutoFitOptions { fold_cols: Some(&honest), ..opts }, &cfg).unwrap();
        assert!(oof_mse(&clean.oof) > 0.95 * var_y, "per-fold column leaked: {:.3} vs var {:.3}", oof_mse(&clean.oof), var_y);
        assert_eq!(clean.model.predict(&x).unwrap().len(), n);
        assert!(clean.model.predict(&x[..3]).is_err(), "predict must take the full-model column too");
    }

    #[test]
    fn fold_init_sets_the_oof_target_per_fold_and_is_validated() {
        let mut rng = Rng::new(903);
        let n = 300usize;
        let x0: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
        let init: Vec<f64> = x0.iter().map(|&a| 2.0 * a).collect();
        let y: Vec<f64> = (0..n).map(|i| init[i] + 0.1 * normal(&mut rng)).collect();
        let folds = make_folds(&y, 4, Task::Regression, 7);
        let mut cfg = AutoConfig::regression(AutoMode::Fast);
        cfg.n_folds = 4;
        let x = vec![x0];
        // Validation bases shifted by 5: OOF residual predictions stay near 0, so they miss the target by 5.
        let shifted: Vec<(Vec<f64>, Vec<f64>)> = folds
            .iter()
            .map(|(tr, va)| (tr.iter().map(|&i| init[i]).collect(), va.iter().map(|&i| init[i] + 5.0).collect()))
            .collect();
        let opts = AutoFitOptions { folds: Some(&folds), init: Some(&init), fold_init: Some(&shifted), ..Default::default() };
        let out = AutoModel::fit_with(&x, &[false], &y, opts, &cfg).unwrap();
        assert!(out.oof.iter().all(|p| p.abs() < 0.5), "OOF residuals should stay near 0");
        assert!((out.model.oof_error - 5.0).abs() < 0.5, "oof_error must score against y - init_va: {}", out.model.oof_error);

        let bad = |o: AutoFitOptions<'_>| AutoModel::fit_with(&x, &[false], &y, o, &cfg).is_err();
        assert!(bad(AutoFitOptions { init: Some(&init), fold_init: Some(&shifted), ..Default::default() }), "needs custom folds");
        assert!(bad(AutoFitOptions { folds: Some(&folds), fold_init: Some(&shifted), ..Default::default() }), "needs init");
        assert!(bad(AutoFitOptions { fold_init: Some(&shifted[..3]), ..opts }), "one pair per fold");
        let short = vec![(vec![0.0], vec![0.0]); 4];
        assert!(bad(AutoFitOptions { fold_init: Some(&short), ..opts }), "lengths must match the fold");
        let cols = vec![(vec![vec![0.0; 2]], vec![vec![0.0; 2]]); 4];
        assert!(bad(AutoFitOptions { fold_cols: Some(&cols), ..opts }), "fold_cols lengths must match the fold");
    }
}
