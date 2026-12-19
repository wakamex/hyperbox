"""Unit tests for hyperbox Python bindings."""

from __future__ import annotations

import pickle
import unittest

import numpy as np

from hyperbox_gbdt import HyperboxClassifier, HyperboxRegressor, __version__
from hyperbox_gbdt._hyperbox import _AutoModel

try:
    import sklearn  # noqa: F401
    from sklearn.base import clone
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    import pandas as pd

    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

try:
    import polars as pl

    HAS_POLARS = True
except ImportError:
    HAS_POLARS = False

try:
    import pyarrow as pa

    HAS_PYARROW = True
except ImportError:
    HAS_PYARROW = False


def _make_reg_data(n: int = 80, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    y = 2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.5 * X[:, 2] + rng.normal(scale=0.1, size=n)
    return X, y


def _make_binary_data(n: int = 90, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    y = ((X[:, 0] + 0.8 * X[:, 1]) > 0.0).astype(int)
    return X, y


def _make_multiclass_data(n: int = 120, seed: int = 2) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    score = X[:, 0] + 0.5 * X[:, 1]
    y = np.where(score < -0.5, 0, np.where(score < 0.5, 1, 2))
    return X, y


class TestHyperbox(unittest.TestCase):
    def test_regression_basic_pickle_json_summary_n_jobs(self) -> None:
        X, y = _make_reg_data()
        X_nan = X.copy()
        X_nan[0, 0] = np.nan
        X_nan[5, 2] = np.nan

        reg = HyperboxRegressor(mode="fast", n_folds=3, random_state=7, n_jobs=2)
        reg.fit(X_nan, y)

        self.assertEqual(reg.n_features_in_, 4)
        self.assertEqual(reg.oof_.shape, (len(y),))
        self.assertEqual(reg.oof_covered_.shape, (len(y),))
        self.assertTrue(np.all(reg.oof_covered_))
        self.assertIsInstance(reg.oof_error_, float)

        preds = reg.predict(X_nan, n_jobs=2)
        self.assertEqual(preds.shape, (len(y),))
        self.assertTrue(np.all(np.isfinite(preds)))

        # Fortran-order array path
        preds_f = reg.predict(np.asfortranarray(X_nan))
        np.testing.assert_allclose(preds, preds_f, rtol=1e-12, atol=1e-12)

        # Pickle roundtrip
        reg_pkl = pickle.loads(pickle.dumps(reg))
        np.testing.assert_allclose(preds, reg_pkl.predict(X_nan), rtol=1e-9, atol=1e-9)

        # JSON roundtrip
        reg_json = HyperboxRegressor.from_json(reg.to_json())
        np.testing.assert_allclose(preds, reg_json.predict(X_nan), rtol=1e-9, atol=1e-9)

        # Summary
        summary = reg.fit_summary()
        self.assertIsInstance(summary, dict)
        self.assertEqual(summary["task"], "regression")
        self.assertEqual(summary["n_features"], 4)

    def test_binary_nonstandard_labels(self) -> None:
        X, y01 = _make_binary_data()
        for labels in (np.where(y01 == 0, -1, 1), np.where(y01 == 0, 1, 2)):
            clf = HyperboxClassifier(mode="fast", n_folds=3, random_state=3)
            clf.fit(X, labels)
            proba = clf.predict_proba(X)
            self.assertEqual(proba.shape, (len(X), 2))
            np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)
            preds = clf.predict(X)
            self.assertTrue(set(preds.tolist()).issubset(set(labels.tolist())))

    def test_multiclass_string_labels_and_oof_shape(self) -> None:
        X, y_int = _make_multiclass_data()
        label_names = np.array(["cat", "dog", "fox"])[y_int]

        clf = HyperboxClassifier(mode="fast", n_folds=3, random_state=11)
        clf.fit(X, label_names)

        self.assertEqual(list(clf.classes_), ["cat", "dog", "fox"])
        self.assertEqual(clf.oof_.shape, (len(X), 3))

        proba = clf.predict_proba(X)
        self.assertEqual(proba.shape, (len(X), 3))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)

        preds = clf.predict(X)
        self.assertEqual(preds.shape, (len(X),))
        self.assertTrue(set(preds.tolist()).issubset({"cat", "dog", "fox"}))

        clf_pkl = pickle.loads(pickle.dumps(clf))
        np.testing.assert_allclose(proba, clf_pkl.predict_proba(X), rtol=1e-12, atol=1e-12)

        clf_json = HyperboxClassifier.from_json(clf.to_json())
        np.testing.assert_allclose(proba, clf_json.predict_proba(X), rtol=1e-9, atol=1e-9)
        self.assertEqual(list(clf_json.classes_), ["cat", "dog", "fox"])

    def test_bool_and_categorical_features_unseen_and_inf(self) -> None:
        rng = np.random.default_rng(5)
        n = 80
        num = rng.normal(size=n)
        num[0] = np.nan
        cat_num = rng.integers(0, 4, size=n).astype(float)
        cat_num[1] = np.inf
        cat_num[2] = -np.inf
        cat_num[3] = np.nan
        y = np.where(np.isnan(num), 0.0, num) + (cat_num == 1.0).astype(float) + rng.normal(scale=0.1, size=n)

        X = np.column_stack([num, cat_num])
        reg = HyperboxRegressor(mode="fast", n_folds=3, cat_features=[1], random_state=5)
        reg.fit(X, y)
        self.assertEqual(reg.is_cat_.tolist(), [False, True])

        # Unseen category + inf at predict time must not crash
        X_test = np.array([[0.5, 999.0], [np.nan, np.inf], [-0.2, 1.0]])
        preds = reg.predict(X_test)
        self.assertEqual(preds.shape, (3,))
        self.assertTrue(np.all(np.isfinite(preds)))

        # Bool array must be numeric (is_cat == False)
        X_bool = rng.integers(0, 2, size=(n, 3)).astype(bool)
        y_bool = X_bool[:, 0].astype(float) + rng.normal(scale=0.1, size=n)
        reg_b = HyperboxRegressor(mode="fast", n_folds=3)
        reg_b.fit(X_bool, y_bool)
        self.assertEqual(reg_b.is_cat_.tolist(), [False, False, False])

    def test_groups_sample_weight_and_folds_generator(self) -> None:
        X, y = _make_reg_data(n=60, seed=9)
        groups = [f"grp_{i % 6}" for i in range(60)]
        sw = np.linspace(0.5, 2.0, 60)

        reg_g = HyperboxRegressor(mode="fast", n_folds=3)
        reg_g.fit(X, y, groups=groups, sample_weight=sw)
        self.assertEqual(reg_g.predict(X).shape, (60,))

        # Custom folds generator leaving out rows 0..4 from validation
        def gen_folds():
            yield list(range(0, 40)), list(range(40, 60))
            yield list(range(20, 60)), list(range(5, 20))

        reg_f = HyperboxRegressor(mode="fast")
        reg_f.fit(X, y, folds=gen_folds())
        expected_covered = np.zeros(60, dtype=bool)
        expected_covered[5:20] = True
        expected_covered[40:60] = True
        np.testing.assert_array_equal(reg_f.oof_covered_, expected_covered)
        np.testing.assert_array_equal(reg_f.oof_[~expected_covered], 0.0)

    @unittest.skipUnless(HAS_PANDAS, "pandas not installed")
    def test_pandas_dataframe_reordering_cat_and_bool(self) -> None:
        rng = np.random.default_rng(12)
        n = 80
        df = pd.DataFrame(
            {
                "num": rng.normal(size=n),
                "flag": pd.Series(rng.integers(0, 2, size=n).astype(bool), dtype="boolean"),
                "color": pd.Series(
                    rng.choice(["red", "blue", "green", None], size=n), dtype="object"
                ),
                "cat_code": pd.Series(
                    rng.choice(["a", "b", "c"], size=n), dtype="category"
                ),
            }
        )
        y = df["num"].to_numpy() + rng.normal(scale=0.1, size=n)

        reg = HyperboxRegressor(mode="fast", n_folds=3, random_state=12)
        reg.fit(df, y)
        self.assertEqual(reg.is_cat_.tolist(), [False, False, True, True])
        self.assertEqual(list(reg.feature_names_in_), ["num", "flag", "color", "cat_code"])

        preds = reg.predict(df)
        # Reorder columns + introduce unseen categories
        df_reordered = df[["cat_code", "color", "num", "flag"]].copy()
        preds_reordered = reg.predict(df_reordered)
        np.testing.assert_allclose(preds, preds_reordered, rtol=1e-12, atol=1e-12)

        df_unseen = df.iloc[:3].copy()
        df_unseen["color"] = ["purple", "red", None]
        df_unseen["cat_code"] = pd.Series(["z", "a", None], dtype="category")
        preds_unseen = reg.predict(df_unseen)
        self.assertTrue(np.all(np.isfinite(preds_unseen)))

    @unittest.skipUnless(HAS_POLARS, "polars not installed")
    def test_polars_dataframe_reordering_cat_and_bool(self) -> None:
        rng = np.random.default_rng(13)
        n = 80
        df = pl.DataFrame(
            {
                "num": rng.normal(size=n),
                "flag": rng.integers(0, 2, size=n).astype(bool).tolist(),
                "city": pl.Series(
                    rng.choice(["ny", "sf", "la", None], size=n).tolist(),
                    dtype=pl.Categorical,
                ),
            }
        )
        y = df["num"].to_numpy() + rng.normal(scale=0.1, size=n)

        reg = HyperboxRegressor(mode="fast", n_folds=3, random_state=13)
        reg.fit(df, y)
        self.assertEqual(reg.is_cat_.tolist(), [False, False, True])

        preds = reg.predict(df)
        df_reordered = df.select(["city", "num", "flag"])
        np.testing.assert_allclose(preds, reg.predict(df_reordered), rtol=1e-12, atol=1e-12)

        # Unseen category in fresh polars Series (different physical u32 codes)
        df_fresh = pl.DataFrame(
            {
                "num": [0.1, -0.2],
                "flag": [True, False],
                "city": pl.Series(["la", "tokyo"], dtype=pl.Categorical),
            }
        )
        preds_fresh = reg.predict(df_fresh)
        self.assertEqual(preds_fresh.shape, (2,))
        self.assertTrue(np.all(np.isfinite(preds_fresh)))

    @unittest.skipUnless(HAS_SKLEARN, "scikit-learn not installed")
    def test_sklearn_clone_pipeline_and_cv(self) -> None:
        X, y = _make_reg_data(n=60, seed=14)
        reg = HyperboxRegressor(mode="fast", n_folds=3, cat_features=None, random_state=14)
        cloned = clone(reg)
        self.assertIsNone(cloned.cat_features)

        pipe = Pipeline([("scaler", StandardScaler()), ("model", cloned)])
        scores = cross_val_score(pipe, X, y, cv=2)
        self.assertEqual(len(scores), 2)
        self.assertTrue(np.all(np.isfinite(scores)))

    def test_n_jobs_positional_weight_missing_y_and_mixed_list(self) -> None:
        self.assertTrue(isinstance(__version__, str) and len(__version__) > 0)
        self.assertEqual(_AutoModel.__module__, "hyperbox_gbdt._hyperbox")

        X, y = _make_reg_data(n=50, seed=15)
        sw = np.ones(len(y))
        reg = HyperboxRegressor(mode="fast", n_folds=3, n_jobs=-1)
        reg.fit(X, y, sw)
        self.assertEqual(reg.predict(X, n_jobs=-1).shape, (len(y),))

        with self.assertRaises(ValueError):
            HyperboxRegressor(mode="fast", n_folds=3, n_jobs=0).fit(X, y)
        with self.assertRaises(ValueError):
            HyperboxRegressor(mode="fast", n_folds=3, n_jobs=-2).fit(X, y)

        # Classifier rejects NaN / None in y
        X_c, y_c = _make_binary_data(n=40, seed=16)
        y_nan = y_c.astype(float)
        y_nan[0] = np.nan
        with self.assertRaises(ValueError):
            HyperboxClassifier(mode="fast", n_folds=3).fit(X_c, y_nan)

        y_obj = np.array(["a", None] * 20, dtype=object)
        with self.assertRaises(ValueError):
            HyperboxClassifier(mode="fast", n_folds=3).fit(X_c, y_obj)

        # Mixed Python list preserves numeric column as numeric
        X_mix = [[float(i), "red" if i % 2 == 0 else "blue"] for i in range(40)]
        y_mix = np.array([float(i) + (1.0 if i % 2 == 0 else 0.0) for i in range(40)])
        reg_mix = HyperboxRegressor(mode="fast", n_folds=3).fit(X_mix, y_mix)
        self.assertEqual(reg_mix.is_cat_.tolist(), [False, True])
        self.assertEqual(reg_mix.predict([[1.0, "red"], [None, "green"]]).shape, (2,))

    @unittest.skipUnless(HAS_PANDAS, "pandas not installed")
    def test_pandas_empty_cat_all_null_and_duplicate_cols(self) -> None:
        rng = np.random.default_rng(17)
        df = pd.DataFrame(
            {
                "num": rng.normal(size=40),
                "cat": pd.Series(["a", "b"] * 20, dtype="category"),
            }
        )
        y = df["num"].to_numpy() + rng.normal(scale=0.1, size=40)
        reg = HyperboxRegressor(mode="fast", n_folds=3).fit(df, y)

        df_pred = pd.DataFrame(
            {
                "num": pd.Series([None, None], dtype=object),
                "cat": pd.Series([None, None], dtype="category"),
            }
        )
        preds = reg.predict(df_pred)
        self.assertEqual(preds.shape, (2,))
        self.assertTrue(np.all(np.isfinite(preds)))

        df_dup = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]], columns=["a", "a"])
        with self.assertRaises(ValueError):
            HyperboxRegressor(mode="fast", n_folds=2).fit(df_dup, [1.0, 2.0])

    @unittest.skipUnless(HAS_POLARS, "polars not installed")
    def test_polars_series_sw_groups_and_all_null(self) -> None:
        rng = np.random.default_rng(18)
        df = pl.DataFrame({"x1": rng.normal(size=40), "x2": rng.normal(size=40)})
        y = pl.Series("y", rng.normal(size=40))
        sw = pl.Series("sw", np.ones(40))
        grp = pl.Series("grp", [f"g{i % 5}" for i in range(40)])
        reg = HyperboxRegressor(mode="fast", n_folds=3).fit(df, y, sw, groups=grp)

        df_null = pl.DataFrame({"x1": [None, None], "x2": [0.1, -0.1]})
        preds = reg.predict(df_null)
        self.assertEqual(preds.shape, (2,))
        self.assertTrue(np.all(np.isfinite(preds)))

    @unittest.skipUnless(HAS_PYARROW, "pyarrow not installed")
    def test_pyarrow_table_and_series(self) -> None:
        rng = np.random.default_rng(19)
        tbl = pa.table(
            {
                "num": pa.array(rng.normal(size=40).tolist(), type=pa.float64()),
                "flag": pa.array([i % 2 == 0 for i in range(40)], type=pa.bool_()),
                "city": pa.array(["ny" if i % 2 == 0 else "sf" for i in range(40)], type=pa.string()),
            }
        )
        y = pa.array(rng.normal(size=40).tolist(), type=pa.float64())
        sw = pa.array([1.0] * 40, type=pa.float64())
        grp = pa.array([f"g{i % 4}" for i in range(40)], type=pa.string())

        reg = HyperboxRegressor(mode="fast", n_folds=3).fit(tbl, y, sw, groups=grp)
        self.assertEqual(reg.is_cat_.tolist(), [False, False, True])

        tbl_pred = pa.table(
            {
                "city": pa.array(["sf", None], type=pa.string()),
                "flag": pa.array([True, None], type=pa.bool_()),
                "num": pa.array([None, None], type=pa.null()),
            }
        )
        preds = reg.predict(tbl_pred)
        self.assertEqual(preds.shape, (2,))
        self.assertTrue(np.all(np.isfinite(preds)))

    def test_temporal_folds_and_time_fit(self) -> None:
        from hyperbox_gbdt import make_temporal_folds

        rng = np.random.default_rng(7)
        n = 60
        time_num = np.repeat(np.arange(15)[::-1], 4)
        X = rng.normal(size=(n, 3))
        y = 1.5 * X[:, 0] - 0.7 * X[:, 1] + 0.05 * time_num + rng.normal(scale=0.1, size=n)

        folds = make_temporal_folds(time_num, n_folds=4)
        self.assertEqual(len(folds), 4)
        for tr, va in folds:
            self.assertLess(np.max(time_num[tr]), np.min(time_num[va]))

        reg = HyperboxRegressor(mode="fast", n_folds=4).fit(X, y, time=time_num)
        preds = reg.predict(X[:5])
        self.assertEqual(preds.shape, (5,))
        self.assertFalse(np.all(reg.oof_covered_))
        self.assertTrue(np.any(reg.oof_covered_))

        dates = np.array([f"2026-01-{int(d) + 1:02d}" for d in time_num])
        y_cls = np.where(time_num < 3, 0, (X[:, 0] > 0).astype(int))
        clf = HyperboxClassifier(mode="fast", n_folds=4).fit(X, y_cls, time=dates)
        proba = clf.predict_proba(X[:5])
        self.assertEqual(proba.shape, (5, 2))

        with self.assertRaises(ValueError):
            HyperboxRegressor(mode="fast").fit(X, y, time=time_num, groups=time_num)
        with self.assertRaises(ValueError):
            HyperboxRegressor(mode="fast").fit(X, y, time=time_num, folds=folds)
        with self.assertRaises(ValueError):
            HyperboxRegressor(mode="fast").fit(X, y, time=time_num[:-1])
        with self.assertRaises(ValueError):
            make_temporal_folds(np.array(["2026-01-01", None, "2026-01-03"], dtype=object))
        with self.assertRaises(ValueError):
            make_temporal_folds(np.array([1 + 2j, 3 + 4j]))

        # Nanosecond precision above 2^53 must not collapse distinct timestamps
        ns_times = np.array(
            ["2026-01-01T00:00:00.000000001", "2026-01-01T00:00:00.000000100", "2026-01-01T00:00:00.000000200"],
            dtype="datetime64[ns]",
        )
        ns_folds = make_temporal_folds(ns_times, n_folds=2)
        self.assertEqual(len(ns_folds), 2)

    def test_time_limit_fit(self) -> None:
        rng = np.random.default_rng(11)
        X = rng.normal(size=(120, 4))
        y = 1.5 * X[:, 0] - 0.5 * X[:, 1] + rng.normal(scale=0.1, size=120)
        reg = HyperboxRegressor(mode="standard", n_folds=3, time_limit=0.05).fit(X, y)
        preds = reg.predict(X[:5])
        self.assertEqual(preds.shape, (5,))
        self.assertTrue(np.all(np.isfinite(preds)))

        y_cls = (X[:, 0] > 0).astype(int)
        clf = HyperboxClassifier(mode="standard", n_folds=3).fit(X, y_cls, time_limit=0.05)
        proba = clf.predict_proba(X[:5])
        self.assertEqual(proba.shape, (5, 2))
        self.assertTrue(np.all(np.isfinite(proba)))

        with self.assertRaises(ValueError):
            HyperboxRegressor(mode="fast", time_limit=-1.0).fit(X, y)
        with self.assertRaises(ValueError):
            HyperboxClassifier(mode="fast").fit(X, y_cls, time_limit=float("nan"))

    def test_init_margin_and_cal_slope(self) -> None:
        rng = np.random.default_rng(23)
        n = 160
        X = rng.normal(size=(n, 3))
        init = 2.0 * X[:, 0]
        y = init + np.sin(X[:, 1]) + rng.normal(scale=0.1, size=n)

        reg = HyperboxRegressor(mode="fast", n_folds=4).fit(X, y, init=init)
        summary = reg.fit_summary()
        self.assertIsNotNone(summary["oof_cal_slope"])
        self.assertAlmostEqual(summary["oof_cal_slope"], 1.0, delta=0.35)
        preds = init[:10] + reg.predict(X[:10])
        self.assertLess(np.sqrt(np.mean((y[:10] - preds) ** 2)), 0.5)

        with self.assertRaises(ValueError):
            HyperboxRegressor(mode="fast").fit(X, y, init=init[:-1])

    @unittest.skipUnless(
        HAS_PANDAS and HAS_POLARS and HAS_PYARROW,
        "pandas, polars, and pyarrow required",
    )
    def test_datetime_coercion_all_backends(self) -> None:
        import datetime as dt
        from hyperbox_gbdt._coerce import coerce_predict_features, coerce_train_features

        d0 = dt.datetime(2020, 1, 1, 0, 0, 0)
        d1 = dt.datetime(2020, 1, 2, 12, 0, 0)
        exp0 = [2020.0, 1.0, 1.0, 2.0, 0.0]
        exp1_ts = [2020.0, 1.0, 2.0, 3.0, 12.0]
        exp1_dt = [2020.0, 1.0, 2.0, 3.0, 0.0]

        def check_expanded(cols_list, offset: int, exp1: list[float]) -> None:
            for p_idx in range(5):
                col = cols_list[offset + p_idx]
                self.assertEqual(col[0], exp0[p_idx])
                self.assertEqual(col[1], exp1[p_idx])
                self.assertTrue(np.isnan(col[2]))

        # Pandas: naive, tz-aware, ArrowDtype timestamp/date, NaT, explicit_cat
        df_pd = pd.DataFrame(
            {
                "naive": pd.to_datetime([d0, d1, pd.NaT]),
                "tz": pd.to_datetime([d0, d1, pd.NaT], utc=True).tz_convert("US/Eastern"),
                "arrow_ts": pd.Series(
                    pa.array([d0, d1, None], type=pa.timestamp("ms", tz="UTC")),
                    dtype=pd.ArrowDtype(pa.timestamp("ms", tz="UTC")),
                ),
                "arrow_dt": pd.Series(
                    pa.array([d0.date(), d1.date(), None], type=pa.date32()),
                    dtype=pd.ArrowDtype(pa.date32()),
                ),
            }
        )
        cols, is_cat, schema = coerce_train_features(df_pd, cat_features=["naive"])
        self.assertEqual(len(cols), 20)
        self.assertEqual(is_cat.tolist(), [True] * 5 + [False] * 15)
        self.assertTrue(all(m is None for m in schema.cat_maps))
        self.assertEqual(schema.datetime_cols, ("naive", "tz", "arrow_ts", "arrow_dt"))
        for col_idx, exp1 in [(0, exp1_ts), (1, exp1_ts), (2, exp1_ts), (3, exp1_dt)]:
            check_expanded(cols, col_idx * 5, exp1)
        # Reordered columns + schema JSON roundtrip at predict time.
        pcols = coerce_predict_features(df_pd[["arrow_dt", "tz", "naive", "arrow_ts"]], schema.from_dict(schema.to_dict()))
        self.assertEqual(len(pcols), 20)
        for j in range(20):
            np.testing.assert_allclose(pcols[j], cols[j], equal_nan=True)

        # Polars: Datetime, Date, tz-aware Datetime
        df_pl = pl.DataFrame(
            {
                "pl_ts": pl.Series([d0, d1, None], dtype=pl.Datetime("ms")),
                "pl_tz": pl.Series([d0, d1, None], dtype=pl.Datetime("us")).dt.replace_time_zone("UTC").dt.convert_time_zone("Europe/Berlin"),
                "pl_date": pl.Series([d0.date(), d1.date(), None], dtype=pl.Date),
            }
        )
        cols_pl, is_cat_pl, schema_pl = coerce_train_features(df_pl)
        self.assertEqual(len(cols_pl), 15)
        self.assertEqual(is_cat_pl.tolist(), [False] * 15)
        for col_idx, exp1 in [(0, exp1_ts), (1, exp1_ts), (2, exp1_dt)]:
            check_expanded(cols_pl, col_idx * 5, exp1)
        pcols_pl = coerce_predict_features(df_pl, schema_pl)
        for j in range(15):
            np.testing.assert_allclose(pcols_pl[j], cols_pl[j], equal_nan=True)

        # PyArrow: date32, date64, naive timestamp, tz-aware timestamp
        tbl_pa = pa.table(
            {
                "pa_d32": pa.array([d0.date(), d1.date(), None], type=pa.date32()),
                "pa_d64": pa.array([d0.date(), d1.date(), None], type=pa.date64()),
                "pa_ts": pa.array([d0, d1, None], type=pa.timestamp("s")),
                "pa_tz": pa.array([d0, d1, None], type=pa.timestamp("us", tz="UTC")),
            }
        )
        cols_pa, is_cat_pa, schema_pa = coerce_train_features(tbl_pa)
        self.assertEqual(len(cols_pa), 20)
        self.assertEqual(is_cat_pa.tolist(), [False] * 20)
        for col_idx, exp1 in [(0, exp1_dt), (1, exp1_dt), (2, exp1_ts), (3, exp1_ts)]:
            check_expanded(cols_pa, col_idx * 5, exp1)
        pcols_pa = coerce_predict_features(tbl_pa, schema_pa)
        for j in range(20):
            np.testing.assert_allclose(pcols_pa[j], cols_pa[j], equal_nan=True)

    @unittest.skipUnless(HAS_PANDAS, "pandas not installed")
    def test_datetime_temporal_split_and_012_compat(self) -> None:
        from hyperbox_gbdt._coerce import CoercedSchema, coerce_predict_features

        dates = pd.date_range("2020-01-01", periods=100, freq="D")
        df_tr = pd.DataFrame({"dt": dates[:80], "x": np.linspace(0.0, 1.0, 80)})
        y_tr = np.linspace(0.0, 8.0, 80) + 0.05 * np.sin(np.arange(80))
        df_te = pd.DataFrame({"dt": dates[80:], "x": np.linspace(0.0, 1.0, 20)})

        reg = HyperboxRegressor(mode="fast", n_folds=4).fit(df_tr, y_tr, time=df_tr["dt"])
        preds = reg.predict(df_te)
        # Future timestamps are ordered > train timestamps, so predictions must stay above early-train mean.
        self.assertGreater(float(np.mean(preds)), float(np.mean(y_tr[:40])) + 1.0)

        self.assertEqual(reg.n_features_in_, 2)
        self.assertEqual(list(reg.feature_names_in_), ["dt", "x"])
        loaded = HyperboxRegressor.from_json(reg.to_json())
        np.testing.assert_allclose(loaded.predict(df_te[["x", "dt"]]), preds, rtol=1e-12)
        with self.assertRaisesRegex(ValueError, "datetime columns"):
            reg.predict(np.zeros((2, 2)))

        # 0.1.2 saved schema compatibility: cat_map present for a datetime column.
        legacy_schema = CoercedSchema(
            n_features=1,
            feature_names=("dt",),
            is_cat=np.array([True]),
            cat_maps=({str(dates[0]): 0.0},),
        )
        out = coerce_predict_features(df_tr[["dt"]].iloc[:2], legacy_schema)
        self.assertEqual(out[0][0], 0.0)
        self.assertTrue(np.isnan(out[0][1]))

    @unittest.skipUnless(HAS_PANDAS, "pandas not installed")
    def test_datetime_parts_do_not_collide_with_user_columns(self) -> None:
        from hyperbox_gbdt._coerce import coerce_predict_features, coerce_train_features

        df = pd.DataFrame({"d": pd.to_datetime(["2020-01-01", "2021-01-01"]), "d__year": [7.0, 8.0]})
        cols, _, schema = coerce_train_features(df)
        self.assertEqual(schema.skip_smooth_cols(), [True, False, False, False, False, False])
        pcols = coerce_predict_features(df, schema)
        self.assertEqual(cols[5].tolist(), [7.0, 8.0])
        self.assertEqual(pcols[5].tolist(), [7.0, 8.0])

    @unittest.skipUnless(HAS_PYARROW, "pyarrow not installed")
    def test_pyarrow_null_and_fallback_columns(self) -> None:
        from hyperbox_gbdt._coerce import coerce_train_features

        tbl = pa.table({"null": pa.nulls(2), "time": pa.array([1, 2], pa.time32("s"))})
        cols, is_cat, _ = coerce_train_features(tbl)
        self.assertTrue(np.isnan(cols[0]).all())
        self.assertEqual(is_cat.tolist(), [False, True])


if __name__ == "__main__":
    unittest.main()
