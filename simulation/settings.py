"""Constants of the correct-specification simulations in Section 3.5 of the paper."""

import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

# Fixed effects on the logit scale: intercept, age, sex, age x sex, and the common change
# from the pre-exposure to the post-exposure window (time).
INTERCEPT = -9.36
BETA = {"age": 1.10, "sex": -0.212, "age_sex": -0.823, "time": 0.078}

# Setting with 922 drugs: positions (1-based drug numbers in data/strata.csv) of the 90 drugs
# whose post-exposure change departs from the common change, and the size of the departure.
SIGNALS_922 = np.array([
    4, 9, 11, 38, 48, 67, 69, 75, 77, 90, 103, 140,
    141, 142, 144, 171, 174, 178, 186, 191, 197, 198, 216, 218, 231,
    235, 240, 261, 286, 294, 311, 315, 316, 327, 334, 355, 384, 388,
    400, 418, 422, 423, 434, 446, 458, 471, 476, 483, 485, 506, 510,
    511, 542, 561, 577, 589, 590, 595, 604, 621, 638, 647, 652, 666,
    697, 712, 717, 719, 731, 751, 753, 760, 764, 773, 775, 780, 796,
    800, 802, 813, 838, 852, 879, 886, 902, 903, 906, 908, 918, 920]) + 1
EFFECTS_922 = np.concatenate([np.full(10, -1.0), np.full(20, -0.75),
                              np.full(30, -0.5), np.full(30, 0.5)])

# Prior correlation matrix of the co-prescription model with 100 drugs: entries drawn from
# U(0.25, 0.40) among the first 30 drugs, which include the 20 signals, and zero elsewhere.
BLOCK, LOW, HIGH = 30, 0.25, 0.40


def load_strata():
    return pd.read_csv(os.path.join(DATA, "strata.csv"))


def load_intercepts():
    path = os.path.join(DATA, "drug_intercepts.csv")
    if not os.path.exists(path):
        raise SystemExit(f"{path} is missing; it holds the drug-specific intercepts used to "
                         "generate the outcomes (columns drug, intercept)")
    return pd.read_csv(path).sort_values("drug")["intercept"].to_numpy()


def load_design_100():
    return pd.read_csv(os.path.join(DATA, "drugs_100.csv"))


def signals(setting):
    """Drug numbers (as written in the simulated data files) of the true signals."""
    if setting == "922":
        return set(SIGNALS_922.tolist())
    design = load_design_100()
    return set(design.loc[design["effect"] != 0, "id"].tolist())


def prior_correlation_100(n_drugs=100, rng=None):
    """Draw the co-prescription correlation matrix used in the 100-drug setting."""
    rng = np.random.default_rng() if rng is None else rng
    M = np.eye(n_drugs)
    iu = np.triu_indices(BLOCK, k=1)
    values = rng.uniform(LOW, HIGH, size=len(iu[0]))
    M[iu] = values
    M[(iu[1], iu[0])] = values
    return M
