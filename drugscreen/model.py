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


def build_model(data, sigma_d=None, random="all"):
    """Build the PyMC model.

    For drug i, stratum j and window x (0 before, 1 after the first fill),

        logit p = X beta + Z b_i + x * delta_i * g_i,

    where X holds an intercept, the covariates and x, so that the coefficient of x is the change
    common to all drugs. Z holds the columns of X other than x that have drug-specific effects:
    the intercept and the covariates with random="all" (the claims-data model of Section 3.2 of
    the paper), or the intercept alone with random="intercept_period" (the simulations of
    Section 3.5). The vector (b_i, g_i) of drug i is multivariate normal with an unknown
    covariance (LKJ prior with shape 2 on the correlation matrix, half-normal priors with scale 5
    on the standard deviations). Without co-prescription information the drugs are independent;
    with a drug-by-drug correlation matrix sigma_d the stacked vector of all drugs has covariance
    kron(sigma_d, that covariance). The inclusion indicator delta_i of drug i is Bernoulli(pi_i),
    with a separate pi_i ~ Beta(1, 1) for each drug, and theta_i = delta_i * g_i is the departure
    of drug i from the common change.

    Parameters
    ----------
    data : ScreenData
        Output of :func:`prepare_data`.
    sigma_d : array or DataFrame, optional
        Drug-by-drug correlation matrix. A DataFrame is aligned to the drug labels; an array must
        follow the order of ``data.drugs``. Leave it out to treat the drugs as independent.
    random : {"all", "intercept_period"}
        Terms with drug-specific random effects: every column of X ("all", as in the claims-data
        analyses of the paper) or the intercept and the period only ("intercept_period", as in
        the simulations).

    Returns
    -------
    pymc.Model
    """
    if random == "all":
        cols = list(range(data.X.shape[1]))
    elif random == "intercept_period":
        cols = [0, data.X.shape[1] - 1]
    else:
        raise ValueError("random must be 'all' or 'intercept_period'")
    k = len(cols)
    Z = data.X[:, cols[:-1]]
    N = data.n_drugs
    coords = {
        "fixed": data.fixed_names,
        "drug": [str(d) for d in data.drugs],
        "effect": [data.fixed_names[c] for c in cols],
    }
    with pm.Model(coords=coords) as model:
        beta_z = pm.Normal("beta_z", mu=0.0, sigma=1.0, dims="fixed")
        beta = pm.Deterministic("beta", 10.0 * beta_z, dims="fixed")
        chol, _, _ = pm.LKJCholeskyCov(
            "chol", n=k, eta=2.0, sd_dist=pm.HalfNormal.dist(sigma=5.0), compute_corr=True
        )
        if sigma_d is None:
            gamma = pm.MvNormal("gamma", mu=np.zeros(k), chol=chol, dims=("drug", "effect"))
        else:
            L_d = pt.as_tensor_variable(_cholesky_of_sigma_d(sigma_d, data))
            gamma_flat = pm.MvNormal("gamma_flat", mu=np.zeros(k * N), chol=kron(L_d, chol))
            gamma = pm.Deterministic("gamma", gamma_flat.reshape((N, k)), dims=("drug", "effect"))

        pi = pm.Beta("pi", alpha=1.0, beta=1.0, dims="drug")
        delta = pm.Bernoulli("delta", p=pi, dims="drug")
        theta = pm.Deterministic("theta", delta * gamma[:, -1], dims="drug")

        idx = data.drug_index
        eta = (
            pt.dot(data.X, beta)
            + (gamma[idx, :-1] * Z).sum(axis=1)
            + data.period * theta[idx]
        )
        pm.Binomial("events", n=data.n, logit_p=eta, observed=data.events)
    return model


def fit(data, sigma_d=None, random="all", draws=4000, tune=4000, chains=2, **sample_kwargs):
    """Fit the model by Markov chain Monte Carlo.

    PyMC samples the continuous parameters with the No-U-Turn sampler and the inclusion
    indicators with a binary Gibbs-Metropolis step. The paper used 4,000 warmup and 4,000
    retained iterations.

    Parameters
    ----------
    data : ScreenData
    sigma_d : array or DataFrame, optional
        Drug-by-drug correlation matrix; see :func:`build_model`.
    random : {"all", "intercept_period"}
        Terms with drug-specific random effects; see :func:`build_model`.
    draws, tune, chains : int
        Retained iterations, warmup iterations and number of chains.
    **sample_kwargs
        Passed to ``pymc.sample`` (for example ``cores`` or ``random_seed``).

    Returns
    -------
    arviz.InferenceData
    """
    model = build_model(data, sigma_d, random)
    with model:
        idata = pm.sample(draws=draws, tune=tune, chains=chains, **sample_kwargs)
    return idata
