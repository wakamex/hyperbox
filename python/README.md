# hyperbox-gbdt

Python bindings for [hyperbox](https://github.com/wakamex/hyperbox), a pure-Rust CPU Gradient-Boosted Decision Tree (GBDT) library with fold-shared quantization and zero-Hyperparameter-Optimization (HPO) multi-chain automatic ensembling. Built with [PyO3](https://pyo3.rs/) and [maturin](https://www.maturin.rs/) with zero C++ dependencies.

## Installation

Requires Python 3.10+ and [NumPy](https://numpy.org/):

```sh
pip install hyperbox-gbdt
```

Optional integrations work out of the box when installed:

- [scikit-learn](https://scikit-learn.org/) for `clone`, `Pipeline`, and `cross_val_score` integration
- [pandas](https://pandas.pydata.org/), [Polars](https://pola.rs/), or [PyArrow](https://arrow.apache.org/docs/python/) for DataFrame and Table inputs

To build from source (requires Rust 1.85+):

```sh
cd python
uv venv .venv
uv pip install --python .venv/bin/python maturin numpy
.venv/bin/maturin develop --release
```

## Quickstart

```python
from hyperbox_gbdt import HyperboxClassifier, HyperboxRegressor

reg = HyperboxRegressor(mode="standard", n_folds=5, loss="auto", random_state=42, n_jobs=-1)
reg.fit(X_train, y_train, groups=groups, sample_weight=sample_weight)
oof = reg.oof_
preds = reg.predict(X_test)
```

For binary or multiclass classification (supporting arbitrary label types including strings and negative integers):

```python
clf = HyperboxClassifier(mode="standard", n_folds=5, metric="roc_auc", cat_features=["store_id"])
clf.fit(X_train, y_train)
probs = clf.predict_proba(X_test)  # shape (n_samples, 2) or (n_samples, n_classes)
preds = clf.predict(X_test)        # mapped back to clf.classes_
```

## Features for tabular workflows

- Presets: `mode="fast"` (1 chain), `mode="standard"` (default multi-chain ensemble), and `mode="best"` (largest portfolio).
- Out-of-fold (OOF) diagnostics: `oof_` (`(n_samples,)` for regression/binary, `(n_samples, n_classes)` for multiclass), `oof_covered_` boolean mask for partial/custom folds, `oof_error_`, and `fit_summary()`.
- Cross-validation controls: `groups` (strings or integers), `sample_weight`, and custom `folds` iterables/generators yielding `(train_idx, val_idx)` pairs.
- DataFrame and categorical handling: accepts NumPy arrays, pandas DataFrames, Polars DataFrames, and PyArrow Tables; reorders DataFrame columns at predict time by name; auto-detects string, categorical, enum, and object columns as categorical; keeps `bool` columns numeric (`0.0`/`1.0`); treats `NaN`, non-finite floats in categorical columns, and unseen predict-time categories as missing (`NaN`). Integer-coded categoricals can be passed via `cat_features` (column indices or names).
- Serialization: standard `pickle` (`__reduce__`) and portable `to_json()` / `from_json()` saving the fitted Rust model, schema, category maps, and estimator parameters (`oof_` and `oof_covered_` are omitted from JSON).

## Limitations

- CPU-only: there is no GPU backend.
- Tabular numeric and categorical inputs: text, images, and raw sequences must be featurized before fitting.
- `mode="best"` fits 12 to 17 diverse chains per fold (default `n_folds=8`), which uses noticeably more wall time and memory than `mode="standard"` or `mode="fast"`.

## Tests

```sh
cd python
.venv/bin/maturin develop --release
.venv/bin/python -m unittest discover -s tests -v
```

## License

MIT. See https://github.com/wakamex/hyperbox/blob/main/LICENSE.
