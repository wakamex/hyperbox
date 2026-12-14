<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hyperbox-banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/hyperbox-banner-light.svg">
    <img alt="hyperbox - Gradient-boosted trees in pure Rust. No tuning required." src="assets/hyperbox-banner-dark.svg" width="680">
  </picture>
</p>

hyperbox is a pure-Rust, CPU Gradient-Boosted Decision Tree (GBDT) library built around a single column-major quantized engine (`src/vgbt.rs`) with zero C++ dependencies and only [Rayon](https://github.com/rayon-rs/rayon) required by default. It combines leaf-wise and oblivious tree topologies, vector-leaf and per-class scalar multiclass trees, extrapolation-safe branch-feature linear leaves, histogram-native piecewise-linear and continuous-hinge split gains, global smooth trend initialization, native categorical splitting, shared-memory multi-chain automatic ensembling (`src/auto.rs`), an opt-in Step-0 swappable external entity sufficient-statistic store (`src/entity.rs`), an optional distributional heavy-tail head, and an exact Rust Bradley-Terry Elo evaluator (`src/elo.rs`).

## Motivation

Standard tabular workflows in Rust either bind out to C++ toolchains (LightGBM, XGBoost, CatBoost) or spend hours running external Hyperparameter Optimization (HPO) searches across hundreds of trials on every dataset. hyperbox is built so Rust services and offline pipelines can get competitive CPU GBDT accuracy from `cargo add hyperbox` alone: one pure-Rust dependency tree (`rayon`, plus optional `serde`), fold-shared quantization (`BinnedData` computed once per fold), and built-in multi-chain Out-of-Fold (OOF) ensembling across `AutoMode::Fast`, `AutoMode::Standard`, and `AutoMode::Best`.

## Installation

### Rust

Add `hyperbox` to `Cargo.toml` (requires Rust 1.85+):

```sh
cargo add hyperbox
```

Enable optional versioned JSON serialization (`to_json` / `from_json`) with the `serde` feature:

```sh
cargo add hyperbox --features serde
```

### Python (from source)

Python bindings (requires Python 3.10+ and Rust 1.85+) live in `python/` and build with [PyO3](https://pyo3.rs/) and [maturin](https://www.maturin.rs/):

```sh
cd python
uv venv .venv
uv pip install --python .venv/bin/python maturin numpy
.venv/bin/maturin develop --release
```

Optional integrations work out of the box when [scikit-learn](https://scikit-learn.org/), [pandas](https://pandas.pydata.org/), [Polars](https://pola.rs/), or [PyArrow](https://arrow.apache.org/docs/python/) are installed alongside [NumPy](https://numpy.org/).

## Quick usage

### Python (scikit-learn, pandas, Polars)

`HyperboxRegressor` and `HyperboxClassifier` accept NumPy arrays, pandas DataFrames, Polars DataFrames, and PyArrow tables. String, categorical, and object columns are auto-detected as categorical (with unseen categories at predict time mapped to missing), `bool` columns are treated as numeric `0.0/1.0`, `NaN` values are supported natively, and integer-coded categoricals can be declared with `cat_features`.

```python
import pandas as pd
from hyperbox import HyperboxClassifier, HyperboxRegressor

clf = HyperboxClassifier(mode="standard", n_folds=5, cat_features=["zip_code"], n_jobs=8)
clf.fit(X_train, y_train, groups=fold_groups, sample_weight=weights)

oof_proba = clf.oof_              # out-of-fold predictions (n_samples,) or (n_samples, n_classes)
covered = clf.oof_covered_        # boolean mask of rows covered by validation folds
probs = clf.predict_proba(X_test) # (n_test, 2) for binary, (n_test, n_classes) for multiclass
preds = clf.predict(X_test)       # mapped back to clf.classes_

summary = clf.fit_summary()       # chosen ensemble chains, weights, and diagnostics
payload = clf.to_json()           # portable JSON envelope + model weights
clf2 = HyperboxClassifier.from_json(payload)
```

Both estimators implement `BaseEstimator` (`clone`, `Pipeline`, `cross_val_score`), `pickle`, `mode="fast" | "standard" | "best"`, and custom `folds` generators.

### Rust

Features `x` are passed column-major as `&[Vec<f64>]` (one `Vec<f64>` of length `n_rows` per feature). For `Loss::MultiL2 { n_outputs }`, targets `y` are passed row-major as `&[f64]` of length `n_rows * n_outputs` (with `f64::NAN` allowed for missing target entries).

```rust
use hyperbox::auto::{AutoConfig, AutoFitOptions, AutoMode, AutoModel};

// x_tr: column-major &[Vec<f64>] of shape [n_features][n_rows]
let cfg = AutoConfig::regression(AutoMode::Standard);
let model = AutoModel::fit(&x_tr, &is_cat, &y_tr, &cfg)?;
let preds = model.predict(&x_te)?;

// Grouped K-fold CV (and optional sample weights / custom temporal folds) with OOF predictions:
let out = AutoModel::fit_with(
    &x_tr,
    &is_cat,
    &y_tr,
    AutoFitOptions { groups: Some(&date_groups), ..Default::default() },
    &cfg,
)?;
let (grouped_model, oof, oof_covered) = (out.model, out.oof, out.oof_covered);
```

## Held-out external benchmark (24 untouched OpenML tasks)

To test generalization without selection bias from [TabArena](https://github.com/autogluon/tabarena), hyperbox was evaluated once on a pre-registered 24-task [OpenML](https://www.openml.org/) holdout suite disjoint from TabArena v0.1 (16 OpenML-CC18 classification tasks with `n <= 10,000` and 8 OpenML-CTR23 regression tasks, deterministic 5-fold Cross-Validation (CV), zero external HPO or peeking). Metrics match TabArena (`1 - ROC-AUC` for binary classification, multi-class log-loss for multiclass, Root Mean Squared Error (RMSE) for regression; log-ratio skill is `ln(max(err_ref, 1e-5) / max(err_cand, 1e-5))`, positive favors hyperbox).

On this untouched suite, `AutoMode::Standard` beat default CPU [CatBoost](https://catboost.ai/) 1.2.10 on 20/24 tasks (+0.1881 mean / +0.1165 median log-ratio skill), and `AutoMode::Fast` beat default CatBoost on 20/24 tasks (+0.1610 mean / +0.1155 median) in roughly equal CPU wall time (1,148 s vs 1,034 s). These external baselines are single default CPU CatBoost models, not multi-hour tuned ensembles.

| Slice | Standard vs CatBoost default (wins) | Standard vs CatBoost default (mean / median skill) | Fast vs CatBoost default (wins) | Wall time (CatBoost / Fast / Standard) |
| --- | --- | --- | --- | --- |
| Binary (7 tasks) | 4/7 | -0.1093 / +0.0328 | 5/7 | 165 s / 73 s / 115 s |
| Multiclass (9 tasks) | 9/9 | +0.3072 / +0.1803 | 8/9 | 684 s / 934 s / 1,466 s |
| Regression (8 tasks) | 7/8 | +0.3142 / +0.1107 | 7/8 | 186 s / 141 s / 681 s |
| All 24 tasks | 20/24 | +0.1881 / +0.1165 | 20/24 | 1,034 s / 1,148 s / 2,262 s |

## TabArena (v0.1) development benchmark and estimated Dec 2, 2026 frontier

hyperbox's multi-chain portfolios (`AutoMode::{Fast, Standard, Best}`) were developed on the 51-task TabArena v0.1 suite (13 regression, 30 binary classification, and 8 multiclass classification tasks). To project onto the Dec 2, 2026 TabArena leaderboard (which adds newer baselines and scales RandomForest default to 1,000 Elo), each preset was run across all 51 fold-0 tasks on 4 cores / 8 threads (`CLOCK_PROCESS_CPUTIME_ID / 8`), anchor-calibrated linearly against shared TabArena baselines, and scaled by 2.82x to match AWS 8-vCPU CatBoost timings on the same tasks.

![hyperbox TabArena CPU-only inference and training efficient frontiers](assets/hyperbox-frontier.png)

| Preset | Local 85-method Elo | Estimated Dec 2 Elo | 4c/8t CPU infer median (bin / mc / reg) | AWS-calibrated infer | 4c/8t CPU train median | AWS-calibrated train |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| `AutoMode::Fast` | 1319.4 | 1353.0 | 2.22 ms/1K (1.21 / 2.81 / 14.03) | 6.3 ms/1K | 0.20 s/1K | 0.55 s/1K |
| `AutoMode::Standard` | 1391.7 | 1422.6 | 7.89 ms/1K (4.93 / 8.53 / 27.16) | 22.2 ms/1K | 0.71 s/1K | 2.00 s/1K |
| `AutoMode::Best` | 1433.0 | 1462.7 | 23.00 ms/1K (14.74 / 40.16 / 196.07) | 64.8 ms/1K | 3.33 s/1K | 9.40 s/1K |

On the full 51-task TabArena v0.1 all-fold evaluation (816 splits, untouched folds `1..K`), `AutoMode::Standard` with zero external HPO is statistically tied with multi-hour tuned-and-ensembled CatBoost (`p = 0.330`) and [LightGBM](https://lightgbm.readthedocs.io/) (`p = 0.759`), ahead of single-model defaults across every major family (`CAT` 31/51, [XGBoost](https://xgboost.readthedocs.io/) 45/51, `GBM` 48/51, `RealMLP_GPU` 42/51, `MNCA_GPU` 40/51, `TabM` 34/51, `XRFM_GPU` 45/51 and 33/51 tuned+ensembled), while trailing `RealMLP (tuned + ensemble)` (`+0.0481`, `p = 0.0018`) and pretrained `TabICLv2 (default)` (`+0.1056` mean / `+0.0331` median, `p < 0.0001`).

For historical reference on the fold-0 TabArena-Lite leaderboard, the v3 balanced portfolio scored ahead of all cached GBDT baselines across all four slices (`1510.9 / 1497.3` in the 9-family arena, `1423.2 / 1416.9` across all 87 cached methods; `0` GBDTs ahead in any slice, trailing only four 4-hour [AutoGluon](https://auto.gluon.ai/) meta-ensembles, pretrained Tabular Foundation Models (TFMs), and 0 to 4 multi-hour GPU neural nets). Fold-0 Elo scores match Python `TabArenaContext.compare` (`only_valid_tasks=True`, `folds=[0]`) to `max |dElo| = 0.0000` via `src/elo.rs`.

| Slice | Balanced (3-tier / solo) | Default M4 | Fast | Best other GBDT (200-cfg tuned+ens) | Best 9-fam neural/PFN (200-cfg) | Balanced median train / infer |
| --- | --- | --- | --- | --- | --- | --- |
| All 51 tasks, 9-family (30 methods) | 1510.9 / 1497.3 (#2 overall, #1 GBDT) | 1457.7 (10.8s) | 1321.9 (3.1s) | GBM 1466.4 (1670s), CAT 1452.3 (4557s) | RealMLP_GPU 1576.5 (12241s), RealMLP tuned 1481.7 | 33.1s / 0.103s |
| All 51 tasks, All-cached (87 methods) | 1423.2 / 1416.9 (#16/87, #1 GBDT) | 1395.8 (10.8s) | 1292.9 (3.1s) | GBM 1393.6, CAT 1389.8, CHIMERA 1367.4, XGB 1350.4 | RealMLP_GPU 1490.5, RealMLP tuned 1418.4, TA-TABM 1402.4 (6753s) | 33.1s / 0.103s |
| Regression (13 tasks), 9-family | 1707.7 / 1694.1 (#2 overall, #1 GBDT) | 1661.8 (14.1s) | 1449.1 (3.5s) | GBM 1684.3 (3069s), CAT 1634.2 (12354s), XGB 1494.3 | RealMLP_GPU 1808.4 (20274s) | 57.3s / 0.990s |
| Regression (13 tasks), All-cached (84) | 1566.6 / 1558.8 (#22/84, #1 GBDT) | 1540.0 (14.1s) | 1382.0 (3.5s) | GBM 1544.8, CAT 1508.4, CHIMERA 1446.3, XGB 1412.3 | RealMLP_GPU 1671.5, MNCA_GPU 1600.4 (16411s) | 57.3s / 0.990s |
| Binary (30 tasks), 9-family | 1462.5 / 1450.7 (#2 overall, #1 GBDT) | 1407.9 (6.2s) | 1298.6 (2.2s) | GBM 1417.1 (1527s), CAT 1408.9 (3164s), XGB 1400.9 | RealMLP_GPU 1542.4, RealMLP tuned 1462.0, TA-TABM 1441.0 | 21.8s / 0.071s |
| Binary (30 tasks), All-cached (85) | 1406.5 / 1401.1 (#18/85, #1 GBDT) | 1376.0 (6.2s) | 1283.1 (2.2s) | CHIMERA 1393.9 (2226s), CAT 1376.8, GBM 1373.3, XGB 1359.5 | RealMLP_GPU 1488.3, RealMLP tuned 1420.7, TA-ILTM 1409.5, TA-TABM 1407.6 | 21.8s / 0.071s |
| Multiclass (8 tasks), 9-family | 1567.3 / 1549.0 (#1 overall, #1 GBDT) | 1504.5 (21.3s) | 1351.1 (6.9s) | CAT 1528.5 (5204s), GBM 1493.9 (1716s), XGB 1419.8 | RealMLP_GPU 1541.9 (5371s), TabPFNv2 1532.9 | 65.5s / 0.080s |
| Multiclass (8 tasks), All-cached (85) | 1467.9 / 1459.6 (#15/85, #1 GBDT) | 1441.1 (21.3s) | 1335.5 (6.9s) | CAT 1457.5, GBM 1428.1, XGB 1365.8, CHIMERA 1305.5 | RealMLP_GPU 1456.0, TabPFNv2 1434.2, TA-TABM 1422.0 | 65.5s / 0.080s |

## Engine capabilities

<p align="center">
  <img src="assets/hyperbox-loop.webp" alt="hyperbox 3D and multi-dimensional ensemble loop" width="260">
</p>

- Column-major quantized histogram engine (`src/vgbt.rs`): 255-bin `u8` quantile quantization (`0..=254`, `255` = missing) with Rayon parallelism, sibling histogram subtraction, compact per-tree `LeafStore` representation, and tiled prediction.
- Unified tree topologies and multi-output layouts: leaf-wise (`TreeType::LeafWise`) and oblivious (`TreeType::Oblivious`) trees in the same engine, shared-split vector-leaf trees (`Loss::MultiL2` with missing-target `NaN` masking, `Loss::Softmax`, `Loss::Ordinal`, `Loss::OrdinalWeighted`, `Loss::HlGauss`), and `K` independent per-class scalar softmax trees (`Config::per_class_trees`) for multiclass classification.
- Hardened branch-feature linear leaves (`Config::linear_safe`, enabled by default): exact training-support clamping `[lo, hi]`, non-missing leaf centering, degenerate feature dropping, Mallows leverage damping when max leverage exceeds 0.5, and non-L2 Hessian-mass, logit-step, zero-sum multiclass, and proportional-odds guards.
- Histogram-native linear-aware split gains: O(1)-per-bin 1D `SplitGainMode::PiecewiseLinear` and closed-form 3x3 arrow-system `SplitGainMode::ContinuousHinge` split scoring computed directly from existing node histograms with zero prediction overhead.
- Global smooth trend initialization (`src/smooth.rs`): n-scaled Generalized Cross-Validation (GCV) / inner-split ridge (`RidgeModel`, switching automatically between Cholesky, Woodbury dual, and warm-started Conjugate Gradient with null-model fallback) and top-32 univariate-screened 12-knot penalized additive piecewise-linear splines (`SplineGamModel`) for regression, plus univariate-score-screened L2 logistic ridge (`LogisticRidgeModel`) and softmax ridge (`SoftmaxRidgeModel`) for classification, passed into boosting via `Model::fit_with` initial margins.
- Native categoricals and high-cardinality encoding: Fisher gradient-sorted splitting up to 32 populated categories with configurable `cat_l2`, `cat_l2_per_level`, and `cat_smooth`, exact 1-vs-rest categorical scanning for cardinality 3..=10 inside `grow_oblivious`, and Ordered Target Encoding (OTE) paired with `log1p(train_count)` frequency features for binary categoricals with cardinality > 16.
- Shared-memory multi-chain `AutoModel` (`src/auto.rs`): bins each fold once into a single `BinnedData` buffer and trains `AutoMode::Fast` (1 chain), `AutoMode::Standard` (default: 5 to 6 regression, 4 binary, or 4 multiclass chains), or `AutoMode::Best` (15 to 17 regression, 12 binary, or 12 multiclass chains). Regression chains are blended with Fast Iterative Shrinkage-Thresholding Algorithm (FISTA) simplex Quadratic Programming (QP) over residual Generalized Pareto Distribution (GPD) stabilized targets; binary and multiclass chains use 40-step Caruana OOF simplex stacking (with smoothing-only `T >= 1.0` OOF temperature calibration for multiclass).
- Specialist heavy-tail distributional head: asymmetric tail-focused ordinal survival bins (`Loss::Ordinal`, `Loss::OrdinalWeighted`), `Loss::Softmax`, and Histogram Loss with Gaussian smoothing (`Loss::HlGauss`) paired with cross-fitted James-Stein-shrunk bounded-gradient GPD upper-tail extrapolation for extreme heavy-tailed regression (excess kurtosis 50 to 5,000+).
- Optional serialization (`--features serde`) and compiled-cache rebuilding: versioned JSON serialization (`to_json` / `from_json` with `ARTIFACT_FORMAT_VERSION` validation) on `AutoModel`, `EntityStoreModel`, `Model`, `TailExtrapolatedModel`, and `Binner`, plus `AutoModel::compile(&mut self)` and `EntityStoreModel::compile(&mut self)` to rebuild `#[serde(skip)]` flat tables and feature masks in place after raw binary deserialization (`bincode`, `postcard`), and `AutoModel::fit_summary()` / `fit_summary_json()` for logging chosen chains and diagnostics.
- Opt-in Step-0 swappable external entity store (`src/entity.rs`, `hyperbox::entity`): separates high-cardinality entity identifiers from `BinnedData` into an external key-value sufficient-statistic store (automatic scalar `(G_e, H_e, n_e)` by default; explicit caller-supplied shift-factor `basis_cols` opt-in) supporting zero-retrain `O(k)` cold-start insertion, `O(k)` exponentially decayed drift updates (`update_entities`), and `O(1)` exact eviction (`remove_entity`, `clear_store`).
- Exact Rust Bradley-Terry Elo scorer (`src/elo.rs`): rank-sufficient Bradley-Terry Maximum Likelihood Estimation (MLE) matching TabArena's `bencheval.elo_utils` to `0.0000` Elo across all slices with optional task-bootstrap 95% confidence intervals, running in 4 to 17 ms per leaderboard with zero extra crate dependencies.

## Limitations

- CPU-only: there is no GPU backend, and very high-dimensional continuous smooth tasks or pretrained foundation-model regimes can favor GPU neural networks or TFMs.
- Tabular numeric and encoded categorical inputs: text, images, and raw sequence modalities must be featurized externally before calling `hyperbox`.
- `AutoMode::Best` fits 12 to 17 diverse chains per fold across 5 folds, which takes noticeably more wall time and memory than `AutoMode::Standard` or `AutoMode::Fast`.

## Repository layout

- `src/lib.rs`: crate root re-exporting core engine types, `VgbtError` / `HyperboxError`, `ARTIFACT_FORMAT_VERSION`, plus modules `auto`, `elo`, `entity`, `smooth`, and `soft`.
- `src/vgbt.rs`: core histogram GBDT engine, `LeafStore`, losses (including `Loss::MultiL2`), split gain modes, linear leaves, categoricals, and distributional/GPD heads.
- `src/smooth.rs`: global smooth `F_0` models (`SplineGamModel`, `RidgeModel`, `LogisticRidgeModel`, `SoftmaxRidgeModel`).
- `src/auto.rs`: `AutoModel`, `AutoMode::{Fast, Standard, Best}`, `RegressionLoss::{Auto, L2, PseudoHuber}`, fold-shared multi-chain portfolios, FISTA QP and Caruana OOF blending, grouped/custom/weighted K-fold CV, `compile(&mut self)`, `fit_summary_json()`, and high-cardinality binary OTE + frequency encoder.
- `src/entity.rs`: opt-in `EntityStoreModel`, `EntityConfig`, and `EntityStoreMode::{AdditiveOnly, Step0ThinDrop}` for zero-retrain `O(k)` entity cold-start, drift updates, and `O(1)` eviction.
- `src/elo.rs`: exact TabArena-compatible Bradley-Terry Elo solver, average rank, winrate, improvability, and task-bootstrap confidence intervals.
- `src/soft.rs`: preserved earlier soft-split oblivious prototype (formerly `softgbm`).
- `python/`: PyO3/maturin Python bindings (`HyperboxRegressor`, `HyperboxClassifier`, NumPy/pandas/Polars/PyArrow coercion, and `unittest` suite), excluded from crates.io packages.
- `assets/`: SVG/PNG logos, favicons, GitHub dark/light banners, social preview, frontier chart (`hyperbox-frontier.png`), seamless animated loop (`hyperbox-loop.webp`), and reproducible generator script (`assets/generate_brand.py`); excluded from crates.io packages by `Cargo.toml`'s `include` list.

## Development checks

Run the release library unit tests (default and optional `serde` round-trip tests), documentation check, crate packaging check, and Python `unittest` suite:

```sh
cargo test --release --locked
cargo test --release --locked --all-features
cargo doc --no-deps --all-features
cargo package --locked
cd python && .venv/bin/maturin develop --release && .venv/bin/python -m unittest discover -s tests -v
```

## License

MIT. See `LICENSE`.
