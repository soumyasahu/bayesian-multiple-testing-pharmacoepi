"""The hierarchical logistic model with a spike-and-slab prior on the drug-specific changes."""

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from pytensor.tensor.slinalg import kron


def _cholesky_of_sigma_d(sigma_d, data):
    """Check the drug-by-drug correlation matrix and return its Cholesky factor."""
    if isinstance(sigma_d, pd.DataFrame):
        missing = [d for d in data.drugs if d not in sigma_d.index or d not in sigma_d.columns]
        if missing:
            raise KeyError(f"sigma_d has no row or column for these drugs: {missing[:10]}")
        S = sigma_d.loc[data.drugs, data.drugs].to_numpy(dtype=float)
    else:
        S = np.asarray(sigma_d, dtype=float)
    N = data.n_drugs
    if S.shape != (N, N):
        raise ValueError(f"sigma_d must be {N} x {N}, one row and column per drug")
    if not np.allclose(S, S.T):
        raise ValueError("sigma_d must be symmetric")
    if not np.allclose(np.diag(S), 1.0):
        raise ValueError("sigma_d must have ones on the diagonal (a correlation matrix)")
    try:
        return np.linalg.cholesky(S)
    except np.linalg.LinAlgError:
        raise ValueError(
            "sigma_d is not positive definite; nearest_correlation() returns a close matrix that is"
        ) from None


def build_model(data, sigma_d=None):
    """Build the PyMC model.

    For drug i, stratum j and window x (0 before, 1 after the first fill),

        logit p = X beta + gamma_i0 + x * delta_i * gamma_i1,

    where X holds an intercept, the covariates and x, so that the coefficient of x is the change
    common to all drugs. The pairs (gamma_i0, gamma_i1) are bivariate normal with an unknown
    2 x 2 covariance (LKJ prior on the correlation, half-normal priors on the standard
    deviations). Without co-prescription information the drugs are independent; with a
    drug-by-drug correlation matrix sigma_d the stacked vector of pairs has covariance
    kron(sigma_d, 2 x 2 covariance). The inclusion indicator delta_i of drug i is
    Bernoulli(pi_i), with a separate pi_i ~ Beta(1, 1) for each drug, and
    theta_i = delta_i * gamma_i1 is the departure of drug i from the common change.

    Parameters
    ----------
    data : ScreenData
        Output of :func:`prepare_data`.
    sigma_d : array or DataFrame, optional
        Drug-by-drug correlation matrix. A DataFrame is aligned to the drug labels; an array must
        follow the order of ``data.drugs``. Leave it out to treat the drugs as independent.

    Returns
    -------
    pymc.Model
    """
    N = data.n_drugs
    coords = {
        "fixed": data.fixed_names,
        "drug": [str(d) for d in data.drugs],
        "effect": ["intercept", "period"],
    }
    with pm.Model(coords=coords) as model:
        beta_z = pm.Normal("beta_z", mu=0.0, sigma=1.0, dims="fixed")
        beta = pm.Deterministic("beta", 10.0 * beta_z, dims="fixed")
        chol, _, _ = pm.LKJCholeskyCov(
            "chol", n=2, eta=2.0, sd_dist=pm.HalfNormal.dist(sigma=5.0), compute_corr=True
        )
        if sigma_d is None:
            gamma = pm.MvNormal("gamma", mu=np.zeros(2), chol=chol, dims=("drug", "effect"))
        else:
            L_d = pt.as_tensor_variable(_cholesky_of_sigma_d(sigma_d, data))
            gamma_flat = pm.MvNormal("gamma_flat", mu=np.zeros(2 * N), chol=kron(L_d, chol))
            gamma = pm.Deterministic("gamma", gamma_flat.reshape((N, 2)), dims=("drug", "effect"))

        pi = pm.Beta("pi", alpha=1.0, beta=1.0, dims="drug")
        delta = pm.Bernoulli("delta", p=pi, dims="drug")
        theta = pm.Deterministic("theta", delta * gamma[:, 1], dims="drug")

        idx = data.drug_index
        eta = pt.dot(data.X, beta) + gamma[idx, 0] + data.period * theta[idx]
        pm.Binomial("events", n=data.n, logit_p=eta, observed=data.events)
    return model


def fit(data, sigma_d=None, draws=4000, tune=4000, chains=2, **sample_kwargs):
    """Fit the model by Markov chain Monte Carlo.

    PyMC samples the continuous parameters with the No-U-Turn sampler and the inclusion
    indicators with a binary Gibbs-Metropolis step. The paper used 4,000 warmup and 4,000
    retained iterations.

    Parameters
    ----------
    data : ScreenData
    sigma_d : array or DataFrame, optional
        Drug-by-drug correlation matrix; see :func:`build_model`.
    draws, tune, chains : int
        Retained iterations, warmup iterations and number of chains.
    **sample_kwargs
        Passed to ``pymc.sample`` (for example ``cores`` or ``random_seed``).

    Returns
    -------
    arviz.InferenceData
    """
    model = build_model(data, sigma_d)
    with model:
        idata = pm.sample(draws=draws, tune=tune, chains=chains, **sample_kwargs)
    return idata
