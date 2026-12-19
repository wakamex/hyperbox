"""Scikit-learn compatible estimators for hyperbox."""

from __future__ import annotations

import json
from time import monotonic as _monotonic
from typing import Any, Iterable, Sequence

import numpy as np

from ._coerce import (
    CoercedSchema,
    _is_missing_scalar,
    coerce_folds,
    coerce_groups,
    coerce_predict_features,
    coerce_sample_weight,
    coerce_train_features,
    make_temporal_folds,
    to_numpy_1d,
)
from ._hyperbox import _AutoModel

try:
    from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
    from sklearn.exceptions import NotFittedError

    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False

    class NotFittedError(ValueError, AttributeError):
        """Raised when predict/summary is called before fit."""

    class BaseEstimator:
        """Minimal fallback when scikit-learn is not installed."""

        def get_params(self, deep: bool = True) -> dict[str, Any]:
            import inspect

            sig = inspect.signature(self.__init__)
            return {
                name: getattr(self, name)
                for name in sig.parameters
                if name != "self"
            }

        def set_params(self, **params: Any) -> Any:
            valid = self.get_params(deep=False)
            for k, v in params.items():
                if k not in valid:
                    raise ValueError(f"Invalid parameter {k!r} for {type(self).__name__}")
                setattr(self, k, v)
            return self

    class RegressorMixin:
        pass

    class ClassifierMixin:
        pass


def _n_rows_of(x_data: list[np.ndarray] | np.ndarray) -> int:
    if isinstance(x_data, list):
        return len(x_data[0]) if x_data else 0
    return int(x_data.shape[0])


def _json_safe_param(val: Any) -> Any:
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.floating):
        return float(val)
    if isinstance(val, tuple):
        return [_json_safe_param(v) for v in val]
    if isinstance(val, list):
        return [_json_safe_param(v) for v in val]
    return val


class _BaseHyperboxEstimator(BaseEstimator):
    """Shared fit-metadata, serialization, and sklearn-tag plumbing."""

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags

    def _more_tags(self) -> dict[str, Any]:
        return {"allow_nan": True}

    def _check_fitted(self) -> None:
        if not hasattr(self, "_model") or not hasattr(self, "_schema"):
            raise NotFittedError(
                f"This {type(self).__name__} instance is not fitted yet. Call 'fit' first."
            )

    def _store_schema_attrs(self, schema: CoercedSchema) -> None:
        self._schema = schema
        self.n_features_in_ = schema.n_features
        self.is_cat_ = schema.is_cat.copy()
        if schema.feature_names is not None:
            self.feature_names_in_ = np.asarray(schema.feature_names, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            delattr(self, "feature_names_in_")

    def fit_summary(self) -> dict[str, Any]:
        """Return the Rust AutoFitSummary as a parsed dictionary."""
        self._check_fitted()
        return json.loads(self._model.fit_summary_json())

    def to_json(self) -> str:
        """Serialize the fitted estimator, schema, and Rust model to JSON."""
        self._check_fitted()
        params = {
            k: _json_safe_param(v) for k, v in self.get_params(deep=False).items()
        }
        payload: dict[str, Any] = {
            "format": "hyperbox-gbdt-v1",
            "estimator": type(self).__name__,
            "params": params,
            "schema": self._schema.to_dict(),
            "classes": self.classes_.tolist() if hasattr(self, "classes_") else None,
            "oof_error": float(self.oof_error_),
            "model_json": self._model.to_json(),
        }
        return json.dumps(payload)

    @classmethod
    def from_json(cls, json_str: str) -> Any:
        """Deserialize an estimator previously saved with to_json()."""
        payload = json.loads(json_str)
        if payload.get("format") != "hyperbox-gbdt-v1":
            raise ValueError(f"Unsupported hyperbox JSON format: {payload.get('format')!r}")
        est_name = payload.get("estimator")
        if est_name != cls.__name__:
            raise ValueError(
                f"JSON contains {est_name!r}, cannot load as {cls.__name__}"
            )
        est = cls(**payload["params"])
        est._model = _AutoModel.from_json(payload["model_json"])
        est._store_schema_attrs(CoercedSchema.from_dict(payload["schema"]))
        est.oof_error_ = float(payload["oof_error"])
        if payload.get("classes") is not None:
            est.classes_ = np.asarray(payload["classes"])
        return est


class HyperboxRegressor(_BaseHyperboxEstimator, RegressorMixin):
    """Tabular regression estimator backed by hyperbox AutoModel."""

    def __init__(
        self,
        mode: str = "standard",
        n_folds: int = 8,
        loss: str = "auto",
        huber_delta: float | None = None,
        ensemble_steps: int = 40,
        prune_oof_rel_tol: float | None = None,
        cat_features: Sequence[int | str] | np.ndarray | None = None,
        random_state: int = 42,
        n_jobs: int | None = None,
        time_limit: float | None = None,
    ) -> None:
        self.mode = mode
        self.n_folds = n_folds
        self.loss = loss
        self.huber_delta = huber_delta
        self.ensemble_steps = ensemble_steps
        self.prune_oof_rel_tol = prune_oof_rel_tol
        self.cat_features = cat_features
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.time_limit = time_limit

    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: Any = None,
        *,
        groups: Any = None,
        time: Any = None,
        folds: Iterable[tuple[Iterable[int], Iterable[int]]] | None = None,
        init: Any = None,
        time_limit: float | None = None,
    ) -> HyperboxRegressor:
        fit_t0 = _monotonic()
        x_data, is_cat, schema = coerce_train_features(X, cat_features=self.cat_features)
        n_rows = _n_rows_of(x_data)
        y_arr = np.ascontiguousarray(to_numpy_1d(y), dtype=np.float64)
        if y_arr.ndim != 1 or len(y_arr) != n_rows:
            raise ValueError(
                f"y must be 1D of length {n_rows}, got shape {y_arr.shape}"
            )

        if time is not None and (groups is not None or folds is not None):
            raise ValueError("time cannot be combined with groups or folds")

        resolved_tl = self.time_limit if time_limit is None else time_limit
        if resolved_tl is not None and (not np.isfinite(resolved_tl) or resolved_tl < 0):
            raise ValueError(f"time_limit must be finite and >= 0, got {resolved_tl!r}")

        groups_arr = coerce_groups(groups, n_rows)
        sw_arr = coerce_sample_weight(sample_weight, n_rows)
        init_arr = None
        if init is not None:
            init_arr = np.ascontiguousarray(to_numpy_1d(init), dtype=np.float64)
            if init_arr.ndim != 1 or len(init_arr) != n_rows:
                raise ValueError(
                    f"init must be 1D of length {n_rows}, got shape {init_arr.shape}"
                )
        folds_list = (
            make_temporal_folds(time, n_folds=self.n_folds, expected_len=n_rows)
            if time is not None
            else coerce_folds(folds)
        )

        rust_tl = None if resolved_tl is None else max(0.0, float(resolved_tl) - (_monotonic() - fit_t0))

        model, oof, oof_covered = _AutoModel.fit(
            x_data,
            is_cat,
            y_arr,
            task="regression",
            mode=self.mode,
            n_folds=self.n_folds,
            ensemble_steps=self.ensemble_steps,
            seed=int(self.random_state),
            prune_oof_rel_tol=self.prune_oof_rel_tol,
            use_default_prune_tol=self.prune_oof_rel_tol is None,
            regression_loss=self.loss,
            huber_delta=self.huber_delta,
            groups=groups_arr,
            sample_weight=sw_arr,
            folds=folds_list,
            init=init_arr,
            time_limit=rust_tl,
            n_jobs=self.n_jobs,
            skip_smooth_cols=schema.skip_smooth_cols(),
        )
        self._model = model
        self._store_schema_attrs(schema)
        self.oof_ = oof
        self.oof_covered_ = oof_covered
        self.oof_error_ = model.oof_error
        return self

    def predict(self, X: Any, *, n_jobs: int | None = None) -> np.ndarray:
        self._check_fitted()
        x_data = coerce_predict_features(X, self._schema)
        jobs = self.n_jobs if n_jobs is None else n_jobs
        return self._model.predict(x_data, n_jobs=jobs)


class HyperboxClassifier(_BaseHyperboxEstimator, ClassifierMixin):
    """Tabular binary/multiclass classifier backed by hyperbox AutoModel."""

    def __init__(
        self,
        mode: str = "standard",
        n_folds: int = 8,
        metric: str = "roc_auc",
        ensemble_steps: int = 40,
        prune_oof_rel_tol: float | None = None,
        cat_features: Sequence[int | str] | np.ndarray | None = None,
        random_state: int = 42,
        n_jobs: int | None = None,
        time_limit: float | None = None,
    ) -> None:
        self.mode = mode
        self.n_folds = n_folds
        self.metric = metric
        self.ensemble_steps = ensemble_steps
        self.prune_oof_rel_tol = prune_oof_rel_tol
        self.cat_features = cat_features
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.time_limit = time_limit

    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: Any = None,
        *,
        groups: Any = None,
        time: Any = None,
        folds: Iterable[tuple[Iterable[int], Iterable[int]]] | None = None,
        time_limit: float | None = None,
    ) -> HyperboxClassifier:
        fit_t0 = _monotonic()
        x_data, is_cat, schema = coerce_train_features(X, cat_features=self.cat_features)
        n_rows = _n_rows_of(x_data)
        y_raw = to_numpy_1d(y)
        if y_raw.ndim != 1 or len(y_raw) != n_rows:
            raise ValueError(
                f"y must be 1D of length {n_rows}, got shape {y_raw.shape}"
            )
        if np.issubdtype(y_raw.dtype, np.floating):
            if np.any(np.isnan(y_raw)):
                raise ValueError("y contains missing values (NaN)")
        elif y_raw.dtype == object and any(_is_missing_scalar(v) for v in y_raw.tolist()):
            raise ValueError("y contains missing values (None/NaN)")

        classes, y_idx = np.unique(y_raw, return_inverse=True)
        n_classes = len(classes)
        if n_classes < 2:
            raise ValueError(
                f"HyperboxClassifier requires at least 2 classes, got {n_classes}"
            )
        task = "binary" if n_classes == 2 else "multiclass"
        y_arr = np.ascontiguousarray(y_idx, dtype=np.float64)

        if time is not None and (groups is not None or folds is not None):
            raise ValueError("time cannot be combined with groups or folds")

        resolved_tl = self.time_limit if time_limit is None else time_limit
        if resolved_tl is not None and (not np.isfinite(resolved_tl) or resolved_tl < 0):
            raise ValueError(f"time_limit must be finite and >= 0, got {resolved_tl!r}")

        groups_arr = coerce_groups(groups, n_rows)
        sw_arr = coerce_sample_weight(sample_weight, n_rows)
        folds_list = (
            make_temporal_folds(time, n_folds=self.n_folds, y=y_idx, expected_len=n_rows)
            if time is not None
            else coerce_folds(folds)
        )

        rust_tl = None if resolved_tl is None else max(0.0, float(resolved_tl) - (_monotonic() - fit_t0))

        model, oof, oof_covered = _AutoModel.fit(
            x_data,
            is_cat,
            y_arr,
            task=task,
            n_classes=n_classes if n_classes > 2 else None,
            mode=self.mode,
            n_folds=self.n_folds,
            binary_metric=self.metric,
            ensemble_steps=self.ensemble_steps,
            seed=int(self.random_state),
            prune_oof_rel_tol=self.prune_oof_rel_tol,
            use_default_prune_tol=self.prune_oof_rel_tol is None,
            groups=groups_arr,
            sample_weight=sw_arr,
            folds=folds_list,
            time_limit=rust_tl,
            n_jobs=self.n_jobs,
            skip_smooth_cols=schema.skip_smooth_cols(),
        )
        self._model = model
        self._store_schema_attrs(schema)
        self.classes_ = classes
        self.oof_ = oof.reshape((n_rows, n_classes)) if n_classes > 2 else oof
        self.oof_covered_ = oof_covered
        self.oof_error_ = model.oof_error
        return self

    def predict_proba(self, X: Any, *, n_jobs: int | None = None) -> np.ndarray:
        self._check_fitted()
        x_data = coerce_predict_features(X, self._schema)
        jobs = self.n_jobs if n_jobs is None else n_jobs
        return self._model.predict_proba(x_data, n_jobs=jobs)

    def predict(self, X: Any, *, n_jobs: int | None = None) -> np.ndarray:
        proba = self.predict_proba(X, n_jobs=n_jobs)
        return self.classes_[np.argmax(proba, axis=1)]
