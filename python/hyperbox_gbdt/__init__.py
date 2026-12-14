"""Python bindings for hyperbox tabular gradient boosting."""

from importlib.metadata import PackageNotFoundError, version

from ._coerce import make_temporal_folds
from ._hyperbox import _AutoModel
from .sklearn import HyperboxClassifier, HyperboxRegressor

try:
    __version__ = version("hyperbox-gbdt")
except PackageNotFoundError:
    __version__ = "0.1.0"

__all__ = [
    "HyperboxClassifier",
    "HyperboxRegressor",
    "__version__",
    "make_temporal_folds",
]
