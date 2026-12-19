"""Feature, target, and metadata coercion for hyperbox Python bindings."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class CoercedSchema:
    """Fitted column schema and categorical encoding maps."""

    n_features: int
    feature_names: tuple[str, ...] | None
    is_cat: np.ndarray  # 1D bool array of shape (n_features,)
    cat_maps: tuple[dict[str, float] | None, ...]
    datetime_cols: tuple[str, ...] = ()

    def skip_smooth_cols(self) -> list[bool] | None:
        """Mask over the model's expanded columns excluding each monotonic calendar year from F_0."""
        if not self.datetime_cols or self.feature_names is None:
            return None
        mask: list[bool] = []
        for name in self.feature_names:
            mask += [part == "year" for part in _DATETIME_PARTS] if name in self.datetime_cols else [False]
        return mask

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "n_features": self.n_features,
            "feature_names": list(self.feature_names) if self.feature_names is not None else None,
            "is_cat": [bool(x) for x in self.is_cat.tolist()],
            "cat_maps": [dict(m) if m is not None else None for m in self.cat_maps],
        }
        if self.datetime_cols:
            out["datetime_cols"] = list(self.datetime_cols)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CoercedSchema:
        names = data["feature_names"]
        return cls(
            n_features=int(data["n_features"]),
            feature_names=tuple(names) if names is not None else None,
            is_cat=np.asarray(data["is_cat"], dtype=bool),
            cat_maps=tuple(
                {str(k): float(v) for k, v in m.items()} if m is not None else None
                for m in data["cat_maps"]
            ),
            datetime_cols=tuple(data.get("datetime_cols") or ()),
        )


def _is_pandas_df(obj: Any) -> bool:
    mod = getattr(type(obj), "__module__", "")
    return (mod == "pandas" or mod.startswith("pandas.")) and hasattr(obj, "columns") and hasattr(obj, "iloc")


def _is_polars_df(obj: Any) -> bool:
    mod = getattr(type(obj), "__module__", "")
    return (mod == "polars" or mod.startswith("polars.")) and hasattr(obj, "columns") and hasattr(obj, "get_column")


def _is_pyarrow_table(obj: Any) -> bool:
    mod = getattr(type(obj), "__module__", "")
    return (mod == "pyarrow" or mod.startswith("pyarrow.")) and hasattr(obj, "column_names") and hasattr(obj, "column")


def _resolve_cat_indices(
    cat_features: Sequence[int | str] | np.ndarray | None,
    n_features: int,
    feature_names: tuple[str, ...] | None,
) -> set[int]:
    if cat_features is None:
        return set()
    if isinstance(cat_features, np.ndarray):
        items: list[Any] = cat_features.tolist()
    else:
        items = list(cat_features)

    name_to_idx: dict[str, int] | None = None
    if feature_names is not None:
        name_to_idx = {name: i for i, name in enumerate(feature_names)}

    indices: set[int] = set()
    for item in items:
        if isinstance(item, (int, np.integer)) and not isinstance(item, bool):
            idx = int(item)
            if idx < 0 or idx >= n_features:
                raise ValueError(
                    f"cat_features index {idx} out of range for {n_features} features"
                )
            indices.add(idx)
        elif isinstance(item, str):
            if name_to_idx is None:
                raise ValueError(
                    f"cat_features contains column name {item!r}, but X has no column names"
                )
            if item not in name_to_idx:
                raise ValueError(f"cat_features column {item!r} not found in X")
            indices.add(name_to_idx[item])
        else:
            raise TypeError(
                f"cat_features entries must be int or str, got {type(item).__name__}"
            )
    return indices


def _sanitize_numeric_cat(arr: np.ndarray) -> np.ndarray:
    """Replace non-finite floats (+/-inf, NaN) with canonical NaN in categorical numeric columns."""
    out = np.ascontiguousarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(out)):
        out = out.copy()
        out[~np.isfinite(out)] = np.nan
    return out


_DATETIME_PARTS = ("year", "month", "day", "dow", "hour")


def _datetime64_to_epoch_seconds(arr: np.ndarray, *, is_cat: bool) -> np.ndarray:
    """Convert a datetime64 array to float64 UTC epoch seconds with NaT mapped to NaN."""
    dt = np.asarray(arr, dtype="datetime64[us]")
    nat = np.isnat(dt)
    out = dt.view(np.int64).astype(np.float64) / 1_000_000.0
    if np.any(nat):
        out[nat] = np.nan
    out = np.ascontiguousarray(out, dtype=np.float64)
    return _sanitize_numeric_cat(out) if is_cat else out


def _datetime64_to_calendar(arr: np.ndarray, *, is_cat: bool) -> list[np.ndarray]:
    """Expand a UTC-naive datetime64 array into [year, month, day, dow, hour] float64 columns."""
    dt = np.asarray(arr, dtype="datetime64[us]")
    nat = np.isnat(dt)
    has_nat = bool(np.any(nat))
    days = dt.astype("datetime64[D]")
    years_d = dt.astype("datetime64[Y]")
    months_d = dt.astype("datetime64[M]")
    parts = [
        (years_d.view(np.int64) + 1970).astype(np.float64),
        ((months_d.view(np.int64) % 12) + 1).astype(np.float64),
        ((days - months_d.astype("datetime64[D]")).view(np.int64) + 1).astype(np.float64),
        ((days.view(np.int64) + 3) % 7).astype(np.float64),
        ((dt - days.astype("datetime64[us]")).view(np.int64) // 3_600_000_000).astype(np.float64),
    ]
    out: list[np.ndarray] = []
    for p in parts:
        if has_nat:
            p[nat] = np.nan
        c = np.ascontiguousarray(p, dtype=np.float64)
        out.append(_sanitize_numeric_cat(c) if is_cat else c)
    return out


def _pandas_datetime_to_arr(series: Any) -> np.ndarray:
    import pandas as pd

    dtype = series.dtype
    if isinstance(dtype, pd.DatetimeTZDtype) or getattr(dtype, "tz", None) is not None:
        return series.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(dtype="datetime64[us]")
    return series.to_numpy(dtype="datetime64[us]")


def _polars_datetime_to_arr(col: Any) -> np.ndarray:
    import polars as pl

    dtype = col.dtype
    if isinstance(dtype, pl.Datetime) and dtype.time_zone is not None:
        col = col.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
    return col.cast(pl.Datetime("us")).to_numpy()


def _pyarrow_datetime_to_arr(col: Any) -> np.ndarray:
    import pyarrow as pa

    t = col.type
    if pa.types.is_timestamp(t) and t.tz is not None:
        return col.cast(pa.timestamp("us", tz="UTC")).to_numpy(zero_copy_only=False)
    return col.cast(pa.timestamp("us")).to_numpy(zero_copy_only=False)


def _pandas_datetime_to_epoch(series: Any, *, is_cat: bool) -> np.ndarray:
    return _datetime64_to_epoch_seconds(_pandas_datetime_to_arr(series), is_cat=is_cat)


def _polars_datetime_to_epoch(col: Any, *, is_cat: bool) -> np.ndarray:
    return _datetime64_to_epoch_seconds(_polars_datetime_to_arr(col), is_cat=is_cat)


def _pyarrow_datetime_to_epoch(col: Any, *, is_cat: bool) -> np.ndarray:
    return _datetime64_to_epoch_seconds(_pyarrow_datetime_to_arr(col), is_cat=is_cat)


def _is_missing_scalar(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and np.isnan(val):
        return True
    if isinstance(val, (np.floating,)) and np.isnan(val):
        return True
    # pandas.NA / NaT
    if type(val).__name__ in ("NAType", "NaTType"):
        return True
    return False


def _encode_strings_train(values: Iterable[Any]) -> tuple[np.ndarray, dict[str, float]]:
    cat_map: dict[str, float] = {}
    out: list[float] = []
    for v in values:
        if _is_missing_scalar(v):
            out.append(np.nan)
        else:
            key = str(v)
            code = cat_map.get(key)
            if code is None:
                code = float(len(cat_map))
                cat_map[key] = code
            out.append(code)
    return np.asarray(out, dtype=np.float64), cat_map


def _encode_strings_predict(values: Iterable[Any], cat_map: dict[str, float]) -> np.ndarray:
    out: list[float] = []
    for v in values:
        if _is_missing_scalar(v):
            out.append(np.nan)
        else:
            code = cat_map.get(str(v))
            out.append(code if code is not None else np.nan)
    return np.asarray(out, dtype=np.float64)


# (values, is_cat, cat_map), where a datetime column's values are its list of calendar parts.
TrainColumn = tuple[np.ndarray | list[np.ndarray], bool, dict[str, float] | None]


def _coerce_pandas_col_train(series: Any, explicit_cat: bool) -> TrainColumn:
    import pandas as pd

    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        arr = np.ascontiguousarray(
            series.to_numpy(dtype=np.float64, na_value=np.nan), dtype=np.float64
        )
        return arr, explicit_cat, None

    if isinstance(dtype, pd.CategoricalDtype):
        codes = series.cat.codes.to_numpy()
        cats = [str(c) for c in series.cat.categories]
        cat_map = {c: float(i) for i, c in enumerate(cats)}
        out = np.where(codes >= 0, codes.astype(np.float64), np.nan)
        return np.ascontiguousarray(out, dtype=np.float64), True, cat_map

    if isinstance(dtype, pd.ArrowDtype):
        import pyarrow as pa

        pa_type = dtype.pyarrow_dtype
        if pa.types.is_timestamp(pa_type) or pa.types.is_date(pa_type):
            arrs = _datetime64_to_calendar(_pyarrow_datetime_to_arr(series.array.__arrow_array__()), is_cat=explicit_cat)
            return arrs, explicit_cat, None

    if isinstance(dtype, pd.DatetimeTZDtype) or pd.api.types.is_datetime64_any_dtype(dtype):
        return _datetime64_to_calendar(_pandas_datetime_to_arr(series), is_cat=explicit_cat), explicit_cat, None

    if pd.api.types.is_string_dtype(dtype) or dtype == object:
        arr, cat_map = _encode_strings_train(series.tolist())
        return arr, True, cat_map

    if pd.api.types.is_numeric_dtype(dtype):
        arr = np.ascontiguousarray(
            series.to_numpy(dtype=np.float64, na_value=np.nan), dtype=np.float64
        )
        if explicit_cat:
            return _sanitize_numeric_cat(arr), True, None
        return arr, False, None

    # Fallback (e.g. datetime/other): encode string representation as categorical
    arr, cat_map = _encode_strings_train(series.tolist())
    return arr, True, cat_map


def _coerce_object_numeric(values: list[Any], is_cat: bool) -> np.ndarray:
    out: list[float] = []
    for v in values:
        if _is_missing_scalar(v):
            out.append(np.nan)
        elif isinstance(v, (bool, np.bool_)):
            out.append(1.0 if v else 0.0)
        elif isinstance(v, (int, float, np.number)):
            out.append(float(v))
        else:
            raise ValueError(f"Expected numeric value at predict time, got {v!r}")
    arr = np.asarray(out, dtype=np.float64)
    return _sanitize_numeric_cat(arr) if is_cat else arr


def _coerce_pandas_col_predict(
    series: Any, is_cat: bool, cat_map: dict[str, float] | None
) -> np.ndarray:
    import pandas as pd

    dtype = series.dtype
    if cat_map is not None:
        if isinstance(dtype, pd.CategoricalDtype):
            if len(series.cat.categories) == 0:
                return np.full(len(series), np.nan, dtype=np.float64)
            codes = series.cat.codes.to_numpy()
            lookup = np.array(
                [cat_map.get(str(c), np.nan) for c in series.cat.categories],
                dtype=np.float64,
            )
            out = np.where(codes >= 0, lookup[np.maximum(codes, 0)], np.nan)
            return np.ascontiguousarray(out, dtype=np.float64)
        return _encode_strings_predict(series.tolist(), cat_map)

    if isinstance(dtype, pd.ArrowDtype):
        import pyarrow as pa

        pa_type = dtype.pyarrow_dtype
        if pa.types.is_timestamp(pa_type) or pa.types.is_date(pa_type):
            return _pyarrow_datetime_to_epoch(series.array.__arrow_array__(), is_cat=is_cat)

    if isinstance(dtype, pd.DatetimeTZDtype) or pd.api.types.is_datetime64_any_dtype(dtype):
        return _pandas_datetime_to_epoch(series, is_cat=is_cat)

    if pd.api.types.is_bool_dtype(dtype) or pd.api.types.is_numeric_dtype(dtype):
        arr = np.ascontiguousarray(
            series.to_numpy(dtype=np.float64, na_value=np.nan), dtype=np.float64
        )
        return _sanitize_numeric_cat(arr) if is_cat else arr

    if dtype == object:
        return _coerce_object_numeric(series.tolist(), is_cat)

    raise ValueError(
        f"Expected numeric column at predict time, got pandas dtype {dtype!r}"
    )


def _coerce_polars_col_train(col: Any, explicit_cat: bool) -> TrainColumn:
    import polars as pl

    dtype = col.dtype
    if dtype == pl.Boolean:
        arr = np.ascontiguousarray(col.cast(pl.Float64).to_numpy(), dtype=np.float64)
        return arr, explicit_cat, None

    if isinstance(dtype, pl.Datetime) or dtype == pl.Date:
        return _datetime64_to_calendar(_polars_datetime_to_arr(col), is_cat=explicit_cat), explicit_cat, None

    if isinstance(dtype, (pl.Categorical, pl.Enum)) or dtype in (pl.String, pl.Utf8):
        # Never use .to_physical() for Polars Categorical: physical u32 codes are per-Series.
        arr, cat_map = _encode_strings_train(col.cast(pl.String).to_list())
        return arr, True, cat_map

    if dtype.is_numeric():
        arr = np.ascontiguousarray(col.cast(pl.Float64).to_numpy(), dtype=np.float64)
        if explicit_cat:
            return _sanitize_numeric_cat(arr), True, None
        return arr, False, None

    if dtype == pl.Null:
        return np.full(len(col), np.nan, dtype=np.float64), explicit_cat, None

    arr, cat_map = _encode_strings_train(col.cast(pl.String).to_list())
    return arr, True, cat_map


def _coerce_polars_col_predict(
    col: Any, is_cat: bool, cat_map: dict[str, float] | None
) -> np.ndarray:
    import polars as pl

    dtype = col.dtype
    if cat_map is not None:
        return _encode_strings_predict(col.cast(pl.String).to_list(), cat_map)

    if isinstance(dtype, pl.Datetime) or dtype == pl.Date:
        return _polars_datetime_to_epoch(col, is_cat=is_cat)

    if dtype == pl.Null:
        return np.full(len(col), np.nan, dtype=np.float64)

    if dtype == pl.Boolean or dtype.is_numeric():
        arr = np.ascontiguousarray(col.cast(pl.Float64).to_numpy(), dtype=np.float64)
        return _sanitize_numeric_cat(arr) if is_cat else arr

    raise ValueError(
        f"Expected numeric column at predict time, got polars dtype {dtype!r}"
    )


def _coerce_pyarrow_col_train(col: Any, explicit_cat: bool) -> TrainColumn:
    import pyarrow as pa

    t = col.type
    if pa.types.is_boolean(t):
        arr = col.cast(pa.float64()).to_numpy(zero_copy_only=False)
        return np.ascontiguousarray(arr, dtype=np.float64), explicit_cat, None

    if pa.types.is_timestamp(t) or pa.types.is_date(t):
        return _datetime64_to_calendar(_pyarrow_datetime_to_arr(col), is_cat=explicit_cat), explicit_cat, None

    if (
        pa.types.is_string(t)
        or pa.types.is_large_string(t)
        or pa.types.is_dictionary(t)
    ):
        arr, cat_map = _encode_strings_train(col.cast(pa.string()).to_pylist())
        return arr, True, cat_map

    if pa.types.is_integer(t) or pa.types.is_floating(t) or pa.types.is_decimal(t):
        arr = col.cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        arr = np.ascontiguousarray(arr, dtype=np.float64)
        if explicit_cat:
            return _sanitize_numeric_cat(arr), True, None
        return arr, False, None

    if pa.types.is_null(t):
        return np.full(len(col), np.nan, dtype=np.float64), explicit_cat, None

    arr, cat_map = _encode_strings_train(col.cast(pa.string()).to_pylist())
    return arr, True, cat_map


def _coerce_pyarrow_col_predict(
    col: Any, is_cat: bool, cat_map: dict[str, float] | None
) -> np.ndarray:
    import pyarrow as pa

    t = col.type
    if cat_map is not None:
        return _encode_strings_predict(col.cast(pa.string()).to_pylist(), cat_map)

    if pa.types.is_timestamp(t) or pa.types.is_date(t):
        return _pyarrow_datetime_to_epoch(col, is_cat=is_cat)

    if pa.types.is_null(t):
        return np.full(len(col), np.nan, dtype=np.float64)

    if (
        pa.types.is_boolean(t)
        or pa.types.is_integer(t)
        or pa.types.is_floating(t)
        or pa.types.is_decimal(t)
    ):
        arr = col.cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False)
        arr = np.ascontiguousarray(arr, dtype=np.float64)
        return _sanitize_numeric_cat(arr) if is_cat else arr

    raise ValueError(
        f"Expected numeric column at predict time, got pyarrow type {t!r}"
    )


def _build_df_train_schema(
    names: tuple[str, ...], columns: list[TrainColumn]
) -> tuple[list[np.ndarray], np.ndarray, CoercedSchema]:
    cols: list[np.ndarray] = []
    expanded_is_cat: list[bool] = []
    for values, is_cat, _ in columns:
        parts = values if isinstance(values, list) else [values]
        cols.extend(parts)
        expanded_is_cat.extend([is_cat] * len(parts))
    schema = CoercedSchema(
        n_features=len(names),
        feature_names=names,
        is_cat=np.asarray([is_cat for _, is_cat, _ in columns], dtype=bool),
        cat_maps=tuple(cat_map for _, _, cat_map in columns),
        datetime_cols=tuple(
            name for name, (values, _, _) in zip(names, columns) if isinstance(values, list)
        ),
    )
    return cols, np.asarray(expanded_is_cat, dtype=bool), schema


def _pandas_expand_datetime(series: Any, is_cat: bool) -> list[np.ndarray]:
    import pandas as pd

    dtype = series.dtype
    if isinstance(dtype, pd.ArrowDtype):
        return _datetime64_to_calendar(_pyarrow_datetime_to_arr(series.array.__arrow_array__()), is_cat=is_cat)
    return _datetime64_to_calendar(_pandas_datetime_to_arr(series), is_cat=is_cat)


def _polars_expand_datetime(col: Any, is_cat: bool) -> list[np.ndarray]:
    return _datetime64_to_calendar(_polars_datetime_to_arr(col), is_cat=is_cat)


def _pyarrow_expand_datetime(col: Any, is_cat: bool) -> list[np.ndarray]:
    return _datetime64_to_calendar(_pyarrow_datetime_to_arr(col), is_cat=is_cat)


def coerce_train_features(
    X: Any,
    cat_features: Sequence[int | str] | np.ndarray | None = None,
) -> tuple[list[np.ndarray] | np.ndarray, np.ndarray, CoercedSchema]:
    """Coerce training features into Rust-ready arrays and fit a CoercedSchema."""
    if _is_pandas_df(X):
        feature_names = tuple(str(c) for c in X.columns)
        if len(set(feature_names)) != len(feature_names):
            raise ValueError("Duplicate column names in X are not supported")
        n_features = len(feature_names)
        cat_indices = _resolve_cat_indices(cat_features, n_features, feature_names)
        raw_results = [
            _coerce_pandas_col_train(X.iloc[:, i], i in cat_indices)
            for i in range(n_features)
        ]
        return _build_df_train_schema(feature_names, raw_results)

    if _is_polars_df(X):
        feature_names = tuple(X.columns)
        n_features = len(feature_names)
        cat_indices = _resolve_cat_indices(cat_features, n_features, feature_names)
        raw_results = [
            _coerce_polars_col_train(X.get_column(name), i in cat_indices)
            for i, name in enumerate(feature_names)
        ]
        return _build_df_train_schema(feature_names, raw_results)

    if _is_pyarrow_table(X):
        feature_names = tuple(X.column_names)
        if len(set(feature_names)) != len(feature_names):
            raise ValueError("Duplicate column names in X are not supported")
        n_features = len(feature_names)
        cat_indices = _resolve_cat_indices(cat_features, n_features, feature_names)
        raw_results = [
            _coerce_pyarrow_col_train(X.column(i), i in cat_indices)
            for i in range(n_features)
        ]
        return _build_df_train_schema(feature_names, raw_results)

    # NumPy array / array-like fallback
    arr = np.asarray(X)
    if arr.dtype.kind in ("U", "S") and isinstance(X, (list, tuple)):
        arr = np.asarray(X, dtype=object)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array for X, got {arr.ndim}D")
    n_rows, n_features = arr.shape
    cat_indices = _resolve_cat_indices(cat_features, n_features, None)

    if arr.dtype.kind in ("U", "S", "O"):
        cols = []
        is_cat = np.zeros(n_features, dtype=bool)
        cat_maps = []
        for i in range(n_features):
            col_vals = arr[:, i].tolist()
            if arr.dtype.kind == "O" and all(
                _is_missing_scalar(v) or isinstance(v, (bool, int, float, np.bool_, np.number))
                for v in col_vals
            ):
                col_arr = _coerce_object_numeric(col_vals, i in cat_indices)
                cols.append(col_arr)
                is_cat[i] = i in cat_indices
                cat_maps.append(None)
            else:
                col_arr, c_map = _encode_strings_train(col_vals)
                cols.append(col_arr)
                is_cat[i] = True
                cat_maps.append(c_map)
        schema = CoercedSchema(
            n_features=n_features,
            feature_names=None,
            is_cat=is_cat,
            cat_maps=tuple(cat_maps),
        )
        return cols, is_cat, schema

    if np.issubdtype(arr.dtype, np.bool_):
        f_arr = np.ascontiguousarray(arr, dtype=np.float64)
        is_cat = np.zeros(n_features, dtype=bool)
        for idx in cat_indices:
            is_cat[idx] = True
        schema = CoercedSchema(
            n_features=n_features,
            feature_names=None,
            is_cat=is_cat,
            cat_maps=(None,) * n_features,
        )
        return f_arr, is_cat, schema

    if not np.issubdtype(arr.dtype, np.number):
        raise TypeError(f"Unsupported array dtype {arr.dtype!r} for X")

    is_cat = np.zeros(n_features, dtype=bool)
    for idx in cat_indices:
        is_cat[idx] = True

    if cat_indices:
        cols = []
        for i in range(n_features):
            col_f = np.ascontiguousarray(arr[:, i], dtype=np.float64)
            if i in cat_indices:
                col_f = _sanitize_numeric_cat(col_f)
            cols.append(col_f)
        schema = CoercedSchema(
            n_features=n_features,
            feature_names=None,
            is_cat=is_cat,
            cat_maps=(None,) * n_features,
        )
        return cols, is_cat, schema

    # Pure numeric 2D fast path: preserve F-order or C-order float64 directly
    if arr.dtype == np.float64 and (arr.flags.f_contiguous or arr.flags.c_contiguous):
        f_arr = arr
    else:
        f_arr = np.ascontiguousarray(arr, dtype=np.float64)
    schema = CoercedSchema(
        n_features=n_features,
        feature_names=None,
        is_cat=is_cat,
        cat_maps=(None,) * n_features,
    )
    return f_arr, is_cat, schema


def _reorder_dataframe_cols(
    col_names: tuple[str, ...], schema: CoercedSchema
) -> list[int]:
    if schema.feature_names is None:
        if len(col_names) != schema.n_features:
            raise ValueError(
                f"X has {len(col_names)} features, expected {schema.n_features}"
            )
        return list(range(schema.n_features))

    if len(col_names) != schema.n_features:
        raise ValueError(
            f"X has {len(col_names)} features, expected {schema.n_features}"
        )
    if len(set(col_names)) != len(col_names):
        raise ValueError("Duplicate column names in X are not supported")
    name_to_pos = {name: i for i, name in enumerate(col_names)}
    order: list[int] = []
    for expected in schema.feature_names:
        pos = name_to_pos.get(expected)
        if pos is None:
            raise ValueError(f"Missing expected column {expected!r} in X")
        order.append(pos)
    return order


def _coerce_df_predict(
    col_names: tuple[str, ...],
    get_col: Any,
    coerce_col: Any,
    expand_dt_col: Any,
    schema: CoercedSchema,
) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for i, pos in enumerate(_reorder_dataframe_cols(col_names, schema)):
        is_cat = bool(schema.is_cat[i])
        if col_names[pos] in schema.datetime_cols:
            out.extend(expand_dt_col(get_col(pos), is_cat))
        else:
            out.append(coerce_col(get_col(pos), is_cat, schema.cat_maps[i]))
    return out


def coerce_predict_features(
    X: Any, schema: CoercedSchema
) -> list[np.ndarray] | np.ndarray:
    """Coerce prediction features using a previously fitted CoercedSchema."""
    if _is_pandas_df(X):
        col_names = tuple(str(c) for c in X.columns)
        return _coerce_df_predict(
            col_names,
            lambda pos: X.iloc[:, pos],
            _coerce_pandas_col_predict,
            _pandas_expand_datetime,
            schema,
        )

    if _is_polars_df(X):
        col_names = tuple(X.columns)
        return _coerce_df_predict(
            col_names,
            lambda pos: X.get_column(col_names[pos]),
            _coerce_polars_col_predict,
            _polars_expand_datetime,
            schema,
        )

    if _is_pyarrow_table(X):
        col_names = tuple(X.column_names)
        return _coerce_df_predict(
            col_names,
            lambda pos: X.column(pos),
            _coerce_pyarrow_col_predict,
            _pyarrow_expand_datetime,
            schema,
        )

    if schema.datetime_cols:
        raise ValueError("Model was fitted on datetime columns; X must be a DataFrame or Table")

    arr = np.asarray(X)
    if arr.dtype.kind in ("U", "S") and isinstance(X, (list, tuple)):
        arr = np.asarray(X, dtype=object)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array for X, got {arr.ndim}D")
    _, n_features = arr.shape
    if n_features != schema.n_features:
        raise ValueError(
            f"X has {n_features} features, expected {schema.n_features}"
        )

    if any(m is not None for m in schema.cat_maps) or arr.dtype.kind == "O":
        cols: list[np.ndarray] = []
        for i in range(n_features):
            c_map = schema.cat_maps[i]
            if c_map is not None:
                cols.append(_encode_strings_predict(arr[:, i].tolist(), c_map))
            elif arr.dtype.kind == "O":
                cols.append(_coerce_object_numeric(arr[:, i].tolist(), bool(schema.is_cat[i])))
            else:
                col_f = np.ascontiguousarray(arr[:, i], dtype=np.float64)
                if schema.is_cat[i]:
                    col_f = _sanitize_numeric_cat(col_f)
                cols.append(col_f)
        return cols

    if np.issubdtype(arr.dtype, np.bool_):
        return np.ascontiguousarray(arr, dtype=np.float64)

    if not np.issubdtype(arr.dtype, np.number):
        raise TypeError(f"Unsupported array dtype {arr.dtype!r} for X")

    if np.any(schema.is_cat):
        cols = []
        for i in range(n_features):
            col_f = np.ascontiguousarray(arr[:, i], dtype=np.float64)
            if schema.is_cat[i]:
                col_f = _sanitize_numeric_cat(col_f)
            cols.append(col_f)
        return cols

    if arr.dtype == np.float64 and (arr.flags.f_contiguous or arr.flags.c_contiguous):
        return arr
    return np.ascontiguousarray(arr, dtype=np.float64)


def _hash_u64(val: Any) -> int:
    digest = hashlib.sha256(str(val).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def to_numpy_1d(obj: Any) -> np.ndarray:
    """Convert 1D Series/Array/array-like (NumPy, pandas, Polars, PyArrow) to 1D ndarray."""
    mod = getattr(type(obj), "__module__", "")
    if (mod == "pyarrow" or mod.startswith("pyarrow.")) and hasattr(obj, "to_numpy"):
        return obj.to_numpy(zero_copy_only=False)
    if hasattr(obj, "to_numpy"):
        return obj.to_numpy()
    return np.asarray(obj)


def coerce_groups(groups: Any, n_rows: int) -> np.ndarray | None:
    if groups is None:
        return None
    arr = to_numpy_1d(groups)
    if arr.ndim != 1:
        raise ValueError(f"groups must be 1D, got {arr.ndim}D")
    if len(arr) != n_rows:
        raise ValueError(f"groups length {len(arr)} != n_rows {n_rows}")

    if arr.dtype == np.uint64:
        return np.ascontiguousarray(arr, dtype=np.uint64)
    if np.issubdtype(arr.dtype, np.integer) and (len(arr) == 0 or int(arr.min()) >= 0):
        return np.ascontiguousarray(arr, dtype=np.uint64)

    hashed = [_hash_u64(v) for v in arr.tolist()]
    return np.asarray(hashed, dtype=np.uint64)


def coerce_sample_weight(sample_weight: Any, n_rows: int) -> np.ndarray | None:
    if sample_weight is None:
        return None
    arr = np.ascontiguousarray(to_numpy_1d(sample_weight), dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"sample_weight must be 1D, got {arr.ndim}D")
    if len(arr) != n_rows:
        raise ValueError(f"sample_weight length {len(arr)} != n_rows {n_rows}")
    return arr


def coerce_folds(
    folds: Iterable[tuple[Iterable[int], Iterable[int]]] | None,
) -> list[tuple[list[int], list[int]]] | None:
    if folds is None:
        return None
    out: list[tuple[list[int], list[int]]] = []
    for pair in folds:
        tr_raw, va_raw = pair
        tr = [int(i) for i in tr_raw]
        va = [int(i) for i in va_raw]
        if (tr and min(tr) < 0) or (va and min(va) < 0):
            raise ValueError("fold indices must be non-negative")
        out.append((tr, va))
    return out


def _coerce_time_values(time: Any, n_rows: int) -> np.ndarray:
    # Normalize tz-aware pandas Series/DatetimeIndex to UTC naive datetime64 before to_numpy_1d.
    tz = getattr(getattr(time, "dt", None), "tz", None)
    if tz is not None:
        time = time.dt.tz_convert("UTC").dt.tz_localize(None)
    arr = to_numpy_1d(time)
    if arr.ndim != 1 or len(arr) != n_rows:
        raise ValueError(f"time must be 1D of length {n_rows}, got shape {arr.shape}")
    if np.issubdtype(arr.dtype, np.bool_):
        raise ValueError("time cannot be boolean")
    if np.issubdtype(arr.dtype, np.complexfloating):
        raise ValueError("time cannot be complex")
    if np.issubdtype(arr.dtype, np.datetime64):
        if np.any(np.isnat(arr)):
            raise ValueError("time contains missing values (NaT)")
        return arr
    if np.issubdtype(arr.dtype, np.integer):
        return arr
    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            raise ValueError("time contains non-finite values (NaN/Inf)")
        return arr

    if arr.dtype == object:
        items = arr.tolist()
        if any(_is_missing_scalar(v) for v in items):
            raise ValueError("time contains missing values (None/NaN/NaT)")
        if items and all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in items):
            return np.asarray(items, dtype=np.int64)
        if items and all(isinstance(v, (int, float, np.number)) and not isinstance(v, (bool, complex)) for v in items):
            vals = np.asarray(items, dtype=np.float64)
            if not np.all(np.isfinite(vals)):
                raise ValueError("time contains non-finite values (NaN/Inf)")
            return vals

    dt: np.ndarray | None = None
    try:
        dt = np.asarray(arr, dtype="datetime64[ns]")
    except (ValueError, TypeError):
        dt = None
    if dt is not None:
        if np.any(np.isnat(dt)):
            raise ValueError("time contains missing values (NaT)")
        return dt

    try:
        import pandas as pd  # type: ignore[import-not-found]
    except ImportError:
        pd = None
    if pd is not None:
        parsed = pd.to_datetime(time, errors="coerce", utc=True)
        if parsed.isna().any():
            raise ValueError("time contains unparseable or missing values")
        return parsed.dt.tz_localize(None).to_numpy(dtype="datetime64[ns]")

    vals = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(vals)):
        raise ValueError("time contains non-finite values (NaN/Inf)")
    return vals


def make_temporal_folds(
    time: Any,
    n_folds: int = 8,
    *,
    y: Any = None,
    expected_len: int | None = None,
) -> list[tuple[list[int], list[int]]]:
    """Build deterministic expanding-window temporal ``(train_idx, val_idx)`` folds.

    Rows are ordered chronologically by ``time`` while keeping equal timestamps together
    in the same block. When ``y`` is provided, the initial training prefix is expanded if
    needed so every class in ``y`` appears in the first fold's training split.
    """
    if n_folds < 2:
        raise ValueError(f"temporal CV requires n_folds >= 2, got {n_folds}")
    arr = to_numpy_1d(time)
    n_rows = len(arr) if expected_len is None else expected_len
    time_vals = _coerce_time_values(time, n_rows)

    order = np.argsort(time_vals, kind="mergesort")
    sorted_t = time_vals[order]
    uniq_t, starts = np.unique(sorted_t, return_index=True)
    if len(uniq_t) < 2:
        raise ValueError(
            f"temporal CV requires at least 2 distinct timestamps, got {len(uniq_t)}"
        )

    blocks = np.split(order, starts[1:])
    n_chunks = min(n_folds + 1, len(blocks))
    target_size = n_rows / n_chunks

    chunks: list[list[int]] = []
    cur: list[int] = []
    for i, blk in enumerate(blocks):
        cur.extend(blk.tolist())
        remaining_blocks = len(blocks) - 1 - i
        remaining_chunks = n_chunks - len(chunks) - 1
        if remaining_chunks > 0 and (
            len(cur) >= target_size or remaining_blocks <= remaining_chunks
        ):
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)

    train_acc: list[int] = list(chunks[0])
    start_chunk = 1
    if y is not None:
        y_arr = to_numpy_1d(y)
        if len(y_arr) != n_rows:
            raise ValueError(f"y length {len(y_arr)} != time length {n_rows}")
        all_classes = set(np.unique(y_arr).tolist())
        while start_chunk < len(chunks) and set(np.unique(y_arr[train_acc]).tolist()) != all_classes:
            train_acc.extend(chunks[start_chunk])
            start_chunk += 1
        if start_chunk >= len(chunks):
            raise ValueError(
                "temporal CV could not cover all classes in any training prefix"
            )

    folds: list[tuple[list[int], list[int]]] = []
    for ch in chunks[start_chunk:]:
        folds.append((list(train_acc), ch))
        train_acc.extend(ch)
    return folds
