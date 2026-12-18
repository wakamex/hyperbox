from __future__ import annotations

from typing import Sequence
import numpy as np
import numpy.typing as npt

FeatureInput = Sequence[npt.NDArray[np.float64]] | npt.NDArray[np.float64]

class _AutoModel:
    @staticmethod
    def fit(
        x: FeatureInput,
        is_cat: Sequence[bool],
        y: npt.NDArray[np.float64],
        *,
        task: str = "regression",
        n_classes: int | None = None,
        mode: str = "standard",
        n_folds: int = 8,
        binary_metric: str = "roc_auc",
        ensemble_steps: int = 40,
        seed: int = 42,
        prune_oof_rel_tol: float | None = None,
        use_default_prune_tol: bool = True,
        regression_loss: str = "auto",
        huber_delta: float | None = None,
        groups: npt.NDArray[np.uint64] | None = None,
        sample_weight: npt.NDArray[np.float64] | None = None,
        folds: Sequence[tuple[Sequence[int], Sequence[int]]] | None = None,
        init: npt.NDArray[np.float64] | None = None,
        time_limit: float | None = None,
        n_jobs: int | None = None,
    ) -> tuple[_AutoModel, npt.NDArray[np.float64], npt.NDArray[np.bool_]]: ...
    def predict(
        self,
        x: FeatureInput,
        *,
        n_jobs: int | None = None,
    ) -> npt.NDArray[np.float64]: ...
    def predict_proba(
        self,
        x: FeatureInput,
        *,
        n_jobs: int | None = None,
    ) -> npt.NDArray[np.float64]: ...
    def fit_summary_json(self) -> str: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> _AutoModel: ...
    @property
    def oof_error(self) -> float: ...
    @property
    def train_s(self) -> float: ...
    @property
    def temp(self) -> float: ...
    @property
    def n_features(self) -> int: ...
    @property
    def n_classes(self) -> int: ...
    @property
    def task(self) -> str: ...
    @property
    def selected_configs(self) -> list[tuple[str, float]]: ...

def _unpickle_auto_model(raw: bytes) -> _AutoModel: ...
