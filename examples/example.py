"""Fit the model to a small simulated data set, choose alpha_R from the FDR curve, and select drugs.

Run from the repository root:

    python examples/example.py

The data are made up: 40 drugs, four strata (two age groups by sex), and a pre-exposure and a
post-exposure window for each stratum. Drugs 1 to 3 raise and drugs 4 to 6 lower the risk in the
post-exposure window relative to the change shared by all drugs.
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from drugscreen import fdr_curve, fit, plot_fdr_curve, prepare_data, select  # noqa: E402

rng = np.random.default_rng()
n_drugs = 40
effect = np.zeros(n_drugs)
effect[:3] = 0.6
effect[3:6] = -0.6
drug_intercept = rng.normal(0.0, 0.3, n_drugs)

rows = []
for i in range(n_drugs):
    for age in (0, 1):
        for sex in (0, 1):
            n = int(rng.integers(5_000, 40_000))
            for period in (0, 1):
                eta = (-6.5 + 0.4 * age - 0.2 * sex - 0.3 * age * sex + drug_intercept[i]
                       + period * (0.08 + effect[i]))
                rows.append(dict(drug=f"drug_{i + 1:02d}", age=age, sex=sex, age_sex=age * sex,
                                 period=period, n=n, events=rng.binomial(n, expit(eta))))
df = pd.DataFrame(rows)
print(df.head(8).to_string(index=False))

data = prepare_data(df, drug="drug", period="period", n="n", events="events",
                    covariates=["age", "sex", "age_sex"])

# Without co-prescription information (drugs independent a priori).
idata = fit(data, draws=1000, tune=1000, chains=2)

# Look at the curve before choosing alpha_R.
curve = fdr_curve(idata)
print(curve.iloc[::11].to_string(index=False))
plot_fdr_curve(curve, alpha_r=0.05).savefig("fdr_curve.png", dpi=150)

table = select(idata, alpha_r=0.05)
print(f"threshold {table.attrs['threshold']:.3f}, "
      f"posterior expected FDR of the selected set {table.attrs['posterior_fdr']:.3f}")
print(table.head(10).to_string(index=False))

# With co-prescription information: a correlation matrix with one row and column per drug, in
# the order of data.drugs (or a DataFrame labelled by drug). Here drugs 1 to 10 are taken to be
# often prescribed to the same patients.
sigma_d = np.eye(n_drugs)
sigma_d[:10, :10] = 0.3
np.fill_diagonal(sigma_d, 1.0)
idata_cp = fit(data, sigma_d=sigma_d, draws=1000, tune=1000, chains=2)
print(select(idata_cp, alpha_r=0.05).head(10).to_string(index=False))
