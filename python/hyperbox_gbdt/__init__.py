"""Python bindings for hyperbox tabular gradient boosting."""

from ._hyperbox import _AutoModel
from .sklearn import HyperboxClassifier, HyperboxRegressor

__all__ = [
    "HyperboxClassifier",
    "HyperboxRegressor",
    "_AutoModel",
]
