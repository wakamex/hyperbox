use hyperbox::HyperboxError;
use hyperbox::auto::{
    AutoConfig, AutoFitOptions, AutoMode, AutoModel, BinaryMetric, RegressionLoss, Task,
};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

fn map_hyperbox_err(err: HyperboxError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn with_n_jobs<R: Send>(n_jobs: Option<isize>, f: impl FnOnce() -> R + Send) -> PyResult<R> {
    match n_jobs {
        None | Some(-1) => Ok(f()),
        Some(n) if n > 0 => {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n as usize)
                .build()
                .map_err(|e| PyRuntimeError::new_err(format!("failed to build thread pool: {e}")))?;
            Ok(pool.install(f))
        }
        Some(n) => Err(PyValueError::new_err(format!(
            "n_jobs must be >= 1, -1, or None, got {n}"
        ))),
    }
}

fn parse_task(task: &str, n_classes: Option<usize>) -> PyResult<Task> {
    match task {
        "regression" => Ok(Task::Regression),
        "binary" => Ok(Task::Binary),
        "multiclass" => {
            let k = n_classes.ok_or_else(|| {
                PyValueError::new_err("n_classes is required when task='multiclass'")
            })?;
            if k < 2 {
                return Err(PyValueError::new_err(format!(
                    "n_classes must be >= 2 for multiclass (got {k})"
                )));
            }
            Ok(Task::Multiclass { n_classes: k })
        }
        other => Err(PyValueError::new_err(format!(
            "unknown task '{other}' (expected 'regression', 'binary', or 'multiclass')"
        ))),
    }
}

fn parse_mode(mode: &str) -> PyResult<AutoMode> {
    match mode {
        "fast" => Ok(AutoMode::Fast),
        "standard" => Ok(AutoMode::Standard),
        "best" => Ok(AutoMode::Best),
        other => Err(PyValueError::new_err(format!(
            "unknown mode '{other}' (expected 'fast', 'standard', or 'best')"
        ))),
    }
}

fn parse_binary_metric(metric: &str) -> PyResult<BinaryMetric> {
    match metric {
        "roc_auc" => Ok(BinaryMetric::RocAuc),
        "log_loss" => Ok(BinaryMetric::LogLoss),
        other => Err(PyValueError::new_err(format!(
            "unknown binary_metric '{other}' (expected 'roc_auc' or 'log_loss')"
        ))),
    }
}

fn parse_regression_loss(loss: &str, huber_delta: Option<f64>) -> PyResult<RegressionLoss> {
    match loss {
        "auto" => Ok(RegressionLoss::Auto),
        "l2" => Ok(RegressionLoss::L2),
        "pseudo_huber" => Ok(RegressionLoss::PseudoHuber { delta: huber_delta }),
        other => Err(PyValueError::new_err(format!(
            "unknown regression_loss '{other}' (expected 'auto', 'l2', or 'pseudo_huber')"
        ))),
    }
}

/// Fast blocked transpose from a C-contiguous `(n_rows, n_cols)` slice into column-major `Vec<Vec<f64>>`.
fn transpose_c_order(data: &[f64], n_rows: usize, n_cols: usize) -> Vec<Vec<f64>> {
    let mut cols: Vec<Vec<f64>> = (0..n_cols).map(|_| vec![0.0; n_rows]).collect();
    const BLK_R: usize = 64;
    const BLK_C: usize = 16;
    for r0 in (0..n_rows).step_by(BLK_R) {
        let r1 = (r0 + BLK_R).min(n_rows);
        for c0 in (0..n_cols).step_by(BLK_C) {
            let c1 = (c0 + BLK_C).min(n_cols);
            for c in c0..c1 {
                let dst = &mut cols[c][r0..r1];
                for (di, r) in (r0..r1).enumerate() {
                    dst[di] = data[r * n_cols + c];
                }
            }
        }
    }
    cols
}

enum FeatureMatrix<'py> {
    /// Zero-copy 1D contiguous column arrays (from DataFrame columns or list of 1D arrays).
    Cols(Vec<PyReadonlyArray1<'py, f64>>),
    /// Zero-copy Fortran-order 2D array `(n_rows, n_cols)` or single-copy C-order transpose.
    Array2D(PyReadonlyArray2<'py, f64>),
}

fn extract_feature_matrix<'py>(obj: &Bound<'py, PyAny>) -> PyResult<FeatureMatrix<'py>> {
    if let Ok(arr2) = obj.extract::<PyReadonlyArray2<'py, f64>>() {
        return Ok(FeatureMatrix::Array2D(arr2));
    }
    let list: Vec<PyReadonlyArray1<'py, f64>> = obj.extract()?;
    for col in &list {
        if !col.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "every feature column array must be contiguous float64",
            ));
        }
    }
    Ok(FeatureMatrix::Cols(list))
}

fn with_col_slices<'py, R>(
    mat: &'py FeatureMatrix<'py>,
    f: impl FnOnce(&[&[f64]]) -> PyResult<R>,
) -> PyResult<R> {
    match mat {
        FeatureMatrix::Cols(cols) => {
            let mut slices = Vec::with_capacity(cols.len());
            for c in cols {
                slices.push(c.as_slice()?);
            }
            f(&slices)
        }
        FeatureMatrix::Array2D(arr2) => {
            let shape = arr2.shape();
            let (n_rows, n_cols) = (shape[0], shape[1]);
            if arr2.is_fortran_contiguous() {
                let raw = arr2.as_slice()?;
                let mut slices = Vec::with_capacity(n_cols);
                for j in 0..n_cols {
                    slices.push(&raw[j * n_rows..(j + 1) * n_rows]);
                }
                f(&slices)
            } else if arr2.is_c_contiguous() {
                let raw = arr2.as_slice()?;
                let owned = transpose_c_order(raw, n_rows, n_cols);
                let slices: Vec<&[f64]> = owned.iter().map(Vec::as_slice).collect();
                f(&slices)
            } else {
                Err(PyValueError::new_err(
                    "2D feature array must be C-contiguous or Fortran-contiguous float64",
                ))
            }
        }
    }
}

#[pyclass(frozen, module = "hyperbox_gbdt._hyperbox", name = "_AutoModel")]
pub struct PyAutoModel {
    inner: AutoModel,
}

#[pymethods]
impl PyAutoModel {
    #[staticmethod]
    #[pyo3(signature = (
        x,
        is_cat,
        y,
        *,
        task = "regression",
        n_classes = None,
        mode = "standard",
        n_folds = 8,
        binary_metric = "roc_auc",
        ensemble_steps = 40,
        seed = 42,
        prune_oof_rel_tol = None,
        use_default_prune_tol = true,
        regression_loss = "auto",
        huber_delta = None,
        groups = None,
        sample_weight = None,
        folds = None,
        init = None,
        time_limit = None,
        n_jobs = None,
        skip_smooth_cols = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn fit<'py>(
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        is_cat: Vec<bool>,
        y: PyReadonlyArray1<'py, f64>,
        task: &str,
        n_classes: Option<usize>,
        mode: &str,
        n_folds: usize,
        binary_metric: &str,
        ensemble_steps: usize,
        seed: u64,
        prune_oof_rel_tol: Option<f64>,
        use_default_prune_tol: bool,
        regression_loss: &str,
        huber_delta: Option<f64>,
        groups: Option<PyReadonlyArray1<'py, u64>>,
        sample_weight: Option<PyReadonlyArray1<'py, f64>>,
        folds: Option<Vec<(Vec<usize>, Vec<usize>)>>,
        init: Option<PyReadonlyArray1<'py, f64>>,
        time_limit: Option<f64>,
        n_jobs: Option<isize>,
        skip_smooth_cols: Option<Vec<bool>>,
    ) -> PyResult<(Self, Py<PyArray1<f64>>, Py<PyArray1<bool>>)> {
        let task_parsed = parse_task(task, n_classes)?;
        let mode_parsed = parse_mode(mode)?;
        let metric_parsed = parse_binary_metric(binary_metric)?;
        let reg_loss_parsed = parse_regression_loss(regression_loss, huber_delta)?;
        let tol = if use_default_prune_tol && prune_oof_rel_tol.is_none() {
            match mode_parsed {
                AutoMode::Standard => Some(0.001),
                AutoMode::Fast | AutoMode::Best => None,
            }
        } else {
            prune_oof_rel_tol
        };

        // Exhaustive struct literal so any new Rust AutoConfig field is caught at compile time.
        let cfg = AutoConfig {
            task: task_parsed,
            mode: mode_parsed,
            n_folds,
            binary_metric: metric_parsed,
            ensemble_steps,
            seed,
            prune_oof_rel_tol: tol,
            regression_loss: reg_loss_parsed,
            time_limit,
        };

        let mat = extract_feature_matrix(x)?;
        let y_slice = y.as_slice()?;
        let groups_slice = groups.as_ref().map(|g| g.as_slice()).transpose()?;
        let sw_slice = sample_weight.as_ref().map(|w| w.as_slice()).transpose()?;
        let init_slice = init.as_ref().map(|v| v.as_slice()).transpose()?;
        let opts = AutoFitOptions {
            groups: groups_slice,
            sample_weight: sw_slice,
            folds: folds.as_deref(),
            init: init_slice,
            skip_smooth_cols: skip_smooth_cols.as_deref(),
            ..Default::default()
        };

        let fit_out = with_col_slices(&mat, |cols| {
            py.allow_threads(|| with_n_jobs(n_jobs, || AutoModel::fit_with_cols(cols, &is_cat, y_slice, opts, &cfg)))
        })?
        .map_err(map_hyperbox_err)?;

        let oof_arr = fit_out.oof.into_pyarray(py).unbind();
        let cov_arr = fit_out.oof_covered.into_pyarray(py).unbind();
        Ok((Self { inner: fit_out.model }, oof_arr, cov_arr))
    }

    #[pyo3(signature = (x, *, n_jobs = None))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        n_jobs: Option<isize>,
    ) -> PyResult<Py<PyArray1<f64>>> {
        let mat = extract_feature_matrix(x)?;
        let preds = with_col_slices(&mat, |cols| {
            py.allow_threads(|| with_n_jobs(n_jobs, || self.inner.predict_cols(cols)))
        })?
        .map_err(map_hyperbox_err)?;
        Ok(preds.into_pyarray(py).unbind())
    }

    #[pyo3(signature = (x, *, n_jobs = None))]
    fn predict_proba<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        n_jobs: Option<isize>,
    ) -> PyResult<Py<PyArray2<f64>>> {
        let mat = extract_feature_matrix(x)?;
        let (probs, n_classes) = with_col_slices(&mat, |cols| {
            py.allow_threads(|| with_n_jobs(n_jobs, || self.inner.predict_proba_cols(cols)))
        })?
        .map_err(map_hyperbox_err)?;
        let n_rows = if n_classes > 0 { probs.len() / n_classes } else { 0 };
        let arr2 = ndarray_from_row_major(py, probs, n_rows, n_classes)?;
        Ok(arr2)
    }

    fn fit_summary_json(&self) -> PyResult<String> {
        self.inner
            .fit_summary_json()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner
            .to_json()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        let model = AutoModel::from_json(json_str)
            .map_err(|e| PyValueError::new_err(format!("invalid hyperbox model JSON: {e}")))?;
        Ok(Self { inner: model })
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Py<PyAny>, (Py<PyBytes>,))> {
        let raw = serde_json::to_vec(&self.inner)
            .map_err(|e| PyRuntimeError::new_err(format!("pickle encode failed: {e}")))?;
        let unpickler = py.import("hyperbox_gbdt._hyperbox")?.getattr("_unpickle_auto_model")?;
        Ok((unpickler.unbind(), (PyBytes::new(py, &raw).unbind(),)))
    }

    #[getter]
    fn oof_error(&self) -> f64 {
        self.inner.oof_error
    }

    #[getter]
    fn train_s(&self) -> f64 {
        self.inner.train_s
    }

    #[getter]
    fn temp(&self) -> f64 {
        self.inner.temp
    }

    #[getter]
    fn n_features(&self) -> usize {
        self.inner.profile.k
    }

    #[getter]
    fn n_classes(&self) -> usize {
        match self.inner.task {
            Task::Regression => 0,
            Task::Binary => 2,
            Task::Multiclass { n_classes } => n_classes,
        }
    }

    #[getter]
    fn task(&self) -> &'static str {
        match self.inner.task {
            Task::Regression => "regression",
            Task::Binary => "binary",
            Task::Multiclass { .. } => "multiclass",
        }
    }

    #[getter]
    fn selected_configs(&self) -> Vec<(String, f64)> {
        self.inner.selected_configs.clone()
    }
}

fn ndarray_from_row_major<'py>(
    py: Python<'py>,
    data: Vec<f64>,
    n_rows: usize,
    n_cols: usize,
) -> PyResult<Py<PyArray2<f64>>> {
    let arr1 = PyArray1::from_vec(py, data);
    let reshaped = arr1
        .reshape([n_rows, n_cols])
        .map_err(|e| PyRuntimeError::new_err(format!("reshape failed: {e}")))?;
    Ok(reshaped.unbind())
}

#[pyfunction]
fn _unpickle_auto_model(raw: &[u8]) -> PyResult<PyAutoModel> {
    let mut model: AutoModel = serde_json::from_slice(raw)
        .map_err(|e| PyValueError::new_err(format!("pickle decode failed: {e}")))?;
    model.compile();
    Ok(PyAutoModel { inner: model })
}

#[pymodule]
fn _hyperbox(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyAutoModel>()?;
    m.add_function(wrap_pyfunction!(_unpickle_auto_model, m)?)?;
    Ok(())
}
