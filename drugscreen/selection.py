"""Bayesian false discovery rate selection based on posterior inclusion probabilities."""

import warnings

import numpy as np
import pandas as pd

# Thresholds on the posterior inclusion probability searched in the paper.
DEFAULT_THRESHOLDS = np.linspace(0.70, 0.99, 100)


def _hdi(draws, prob):
    """Shortest interval holding a fraction prob of the draws in each row, as in arviz.hdi.

    exp(theta) has a point mass at 1 from the draws with delta_i = 0. A highest-density interval
    can leave it out when it is below 1 - prob; an equal-tailed interval cannot once it exceeds
    (1 - prob) / 2.
    """
    x = np.sort(draws, axis=1)
    n = x.shape[1]
    k = int(np.floor(prob * n))
    i = np.argmin(x[:, k:] - x[:, : n - k], axis=1)
    rows = np.arange(x.shape[0])
    return x[rows, i], x[rows, i + k]


def inclusion_probabilities(idata):
    """Posterior inclusion probability of each drug, the posterior mean of delta."""
    pip = idata.posterior["delta"].mean(dim=("chain", "draw"))
    return pd.Series(pip.values, index=pip["drug"].values, name="pip")


def fdr_curve(pip, thresholds=None):
    """Posterior expected FDR and FNR, and the number of drugs selected, at each threshold.

    A drug is selected at threshold t when its inclusion probability exceeds t. The posterior
    expected FDR of the selected set is the mean of (1 - PIP) over the selected drugs, and the
    posterior expected FNR is the mean PIP over the drugs not selected.

    Parameters
    ----------
    pip : pandas.Series or arviz.InferenceData
        Inclusion probabilities, or a fit from which to compute them.
    thresholds : sequence of float, optional
        Thresholds to evaluate, in increasing order. Defaults to ``DEFAULT_THRESHOLDS``
        (100 values from 0.70 to 0.99).

    Returns
    -------
    pandas.DataFrame with columns threshold, n_selected, posterior_fdr, posterior_fnr.
    """
    if not isinstance(pip, pd.Series):
        pip = inclusion_probabilities(pip)
    t = DEFAULT_THRESHOLDS if thresholds is None else np.sort(np.asarray(thresholds, dtype=float))
    v = pip.to_numpy()
    rows = []
    for ti in t:
        chosen = v > ti
        r = int(chosen.sum())
        fdr = float((1.0 - v[chosen]).sum() / r) if r > 0 else 0.0
        m = len(v) - r
        fnr = float(v[~chosen].sum() / m) if m > 0 else 0.0
        rows.append((float(ti), r, fdr, fnr))
    return pd.DataFrame(rows, columns=["threshold", "n_selected", "posterior_fdr", "posterior_fnr"])


def choose_threshold(curve, alpha_r):
    """Smallest threshold in the curve whose posterior expected FDR is below alpha_r.

    If no threshold qualifies, the largest one is returned with a warning.
    """
    ok = np.flatnonzero(curve["posterior_fdr"].to_numpy() < alpha_r)
    if len(ok) == 0:
        warnings.warn(
            "no threshold in the grid gives a posterior expected FDR below alpha_r; "
            "the largest threshold is used"
        )
        return float(curve["threshold"].iloc[-1])
    return float(curve["threshold"].iloc[ok[0]])


def select(idata, alpha_r, thresholds=None, interval=0.95):
    """Select drugs at a chosen level alpha_r of the posterior expected FDR.

    There is no default for alpha_r. Look at :func:`plot_fdr_curve` first, and keep in mind that
    a bound on the posterior expected FDR is not a guarantee of frequentist FDR control; the
    paper calibrated alpha_r by simulation.

    Parameters
    ----------
    idata : arviz.InferenceData
        Output of :func:`fit`.
    alpha_r : float
        Upper bound for the posterior expected FDR of the selected set.
    thresholds : sequence of float, optional
        Thresholds searched; see :func:`fdr_curve`.
    interval : float
        Probability of the credible intervals.

    Returns
    -------
    pandas.DataFrame, one row per drug, sorted by inclusion probability, with columns
    drug, pip, theta_mean, relative_or (posterior mean of exp(theta)), lower and upper
    (highest-density credible interval of exp(theta)), selected and direction. ``attrs`` holds
    the threshold, alpha_r and the posterior expected FDR of the selected set.
    """
    pip = inclusion_probabilities(idata)
    curve = fdr_curve(pip, thresholds)
    t = choose_threshold(curve, alpha_r)

    theta = idata.posterior["theta"].stack(sample=("chain", "draw")).transpose("drug", "sample")
    rel = np.exp(theta)
    lower, upper = _hdi(rel.values, interval)
    table = pd.DataFrame(
        {
            "drug": pip.index,
            "pip": pip.to_numpy(),
            "theta_mean": theta.mean("sample").values,
            "relative_or": rel.mean("sample").values,
            "lower": lower,
            "upper": upper,
        }
    )
    table["selected"] = table["pip"] > t
    table["direction"] = np.where(
        ~table["selected"], "", np.where(table["relative_or"] > 1.0, "increased", "decreased")
    )
    chosen = table["selected"].to_numpy()
    table = table.sort_values("pip", ascending=False).reset_index(drop=True)
    table.attrs.update(
        threshold=t,
        alpha_r=alpha_r,
        posterior_fdr=float((1.0 - pip.to_numpy()[chosen]).mean()) if chosen.any() else 0.0,
    )
    return table


def plot_fdr_curve(curve, alpha_r=None, ax=None):
    """Plot the posterior expected FDR and the number of drugs selected against the threshold.

    With alpha_r given, a dashed line marks it and a dotted line marks the threshold that
    :func:`select` would use.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
    else:
        fig = ax.figure
    ax.plot(curve["threshold"], curve["posterior_fdr"], color="black")
    ax.set_xlabel("Threshold on the posterior inclusion probability")
    ax.set_ylabel("Posterior expected FDR")
    right = ax.twinx()
    right.step(curve["threshold"], curve["n_selected"], where="post", color="tab:blue")
    right.set_ylabel("Number of drugs selected", color="tab:blue")
    right.tick_params(axis="y", colors="tab:blue")
    if alpha_r is not None:
        ax.axhline(alpha_r, linestyle="--", color="grey")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ax.axvline(choose_threshold(curve, alpha_r), linestyle=":", color="grey")
    fig.tight_layout()
    return fig
