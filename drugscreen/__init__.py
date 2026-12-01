"""Bayesian spike-and-slab screening of many drugs in self-controlled claims data.

The model and the selection rule follow Sahu, Hur, Bhaumik and Gibbons, "Bayesian multiple
testing for suicide risk in pharmacoepidemiology: leveraging co-prescription patterns",
Harvard Data Science Review.
"""

from .data import ScreenData, prepare_data
from .model import build_model, fit
from .selection import (
    DEFAULT_THRESHOLDS,
    choose_threshold,
    fdr_curve,
    inclusion_probabilities,
    plot_fdr_curve,
    select,
)
from .coprescription import coprescription_matrix, nearest_correlation

__version__ = "0.1.0"

__all__ = [
    "ScreenData",
    "prepare_data",
    "build_model",
    "fit",
    "DEFAULT_THRESHOLDS",
    "inclusion_probabilities",
    "fdr_curve",
    "choose_threshold",
    "select",
    "plot_fdr_curve",
    "coprescription_matrix",
    "nearest_correlation",
]
