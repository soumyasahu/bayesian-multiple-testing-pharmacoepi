"""Checking the input table and building the arrays used by the model."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ScreenData:
    """Arrays for the model, as built by :func:`prepare_data`.

    Attributes
    ----------
    drugs : list
        Drug labels in the order of their first appearance in the input table.
    drug_index : ndarray of int
        Position of each row's drug in ``drugs``.
    X : ndarray
        Fixed-effect design: a column of ones, the covariates, and the period indicator last.
    fixed_names : list of str
        Column names of ``X``.
    period : ndarray
        0 for the pre-exposure window, 1 for the post-exposure window.
    n : ndarray of int
        Number of people in the stratum.
    events : ndarray of int
        Number of people with the event in the window.
    """

    drugs: list
    drug_index: np.ndarray
    X: np.ndarray
    fixed_names: list
    period: np.ndarray
    n: np.ndarray
    events: np.ndarray

    @property
    def n_drugs(self):
        return len(self.drugs)


def _as_count(values, name):
    v = pd.to_numeric(values, errors="raise").to_numpy(dtype=float)
    if np.any(v != np.round(v)):
        raise ValueError(f"column '{name}' must hold whole numbers")
    return v.astype(np.int64)


def prepare_data(df, drug, period, n, events, covariates=()):
    """Check the input table and build the arrays for the model.

    The table has one row per drug, stratum and window. A stratum is a combination of covariate
    values (for example an age group and sex). Each drug needs rows for both windows.

    Parameters
    ----------
    df : pandas.DataFrame
        The input table.
    drug : str
        Column with the drug identifier.
    period : str
        Column coded 0 for the pre-exposure window and 1 for the post-exposure window.
    n : str
        Column with the number of people in the stratum.
    events : str
        Column with the number of those people who had the event in the window.
    covariates : sequence of str, optional
        Numeric columns that enter the model as fixed effects, for example indicators of an
        age group and of sex and their product.

    Returns
    -------
    ScreenData
    """
    covariates = list(covariates)
    needed = [drug, period, n, events] + covariates
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise KeyError(f"columns not found: {missing}")
    if drug in covariates or period in covariates:
        raise ValueError("the drug and period columns must not be listed as covariates")
    if df[needed].isna().any().any():
        bad = df[needed].columns[df[needed].isna().any()].tolist()
        raise ValueError(f"missing values in columns: {bad}")

    per = pd.to_numeric(df[period], errors="raise").to_numpy()
    if not np.isin(per, (0, 1)).all():
        raise ValueError(f"column '{period}' must be coded 0 (pre-exposure) or 1 (post-exposure)")
    size = _as_count(df[n], n)
    y = _as_count(df[events], events)
    if np.any(size < 1):
        raise ValueError(f"column '{n}' must be at least 1 in every row")
    if np.any(y < 0) or np.any(y > size):
        raise ValueError(f"column '{events}' must lie between 0 and '{n}'")

    codes, labels = pd.factorize(df[drug])
    windows = pd.DataFrame({"d": codes, "p": per}).groupby("d")["p"].nunique()
    one_window = [labels[i] for i in windows.index[windows < 2]]
    if one_window:
        raise ValueError(f"these drugs have rows for only one window: {one_window[:10]}")

    cov = df[covariates].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    X = np.column_stack([np.ones(len(df)), cov, per.astype(float)])
    return ScreenData(
        drugs=list(labels),
        drug_index=codes.astype(np.int64),
        X=X,
        fixed_names=["intercept"] + covariates + [period],
        period=per.astype(float),
        n=size,
        events=y,
    )
