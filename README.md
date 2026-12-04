# bayesian-multiple-testing-pharmacoepi

Code for

> Sahu, S., Hur, K., Bhaumik, D. K. and Gibbons, R. D. Bayesian multiple testing for suicide risk in pharmacoepidemiology: leveraging co-prescription patterns. Manuscript under revision at *Harvard Data Science Review*.

The method screens many drugs at once for an association with an adverse event in claims data. Each person who starts a drug contributes a window before the first fill and a window of the same length after it, so that each person serves as their own control. A hierarchical logistic model gives every drug a random intercept, random covariate effects and a random change from the pre-exposure to the post-exposure window, as in the claims-data analyses of the paper; the simulations keep only the random intercept and change. A spike-and-slab prior on the change asks whether a drug departs from the change shared by all drugs, and drugs are selected by bounding the posterior expected false discovery rate. Information on which drugs are often prescribed to the same patients can enter the prior as a drug-by-drug correlation matrix.

The repository has two parts.

- `drugscreen/` is a small Python package for fitting the model to your own data and selecting drugs.
- `simulation/` reruns the correct-specification simulations of Section 3.5 of the paper, with 922 drugs and with 100 drugs, for the spike-and-slab model and for the empirical Bayes comparators. See `simulation/README.md`.

## Installation

The package needs Python 3.10 or later and was tested with PyMC 5.26.1. From the repository folder:

```
pip install -e .
```

This also installs ArviZ, NumPy, pandas, SciPy and Matplotlib, at versions that work with PyMC 5.26.1 (ArviZ below 1.0 and NumPy below 2.4). The comparators in `simulation/` need R with the packages glmmTMB, foreach and doParallel.

## Input data

The input is a table with one row per drug, stratum and window. A stratum is a combination of covariate values, such as an age group and sex.

| column | content |
|---|---|
| drug | drug identifier (any labels) |
| period | 0 for the window before the first fill, 1 for the window after it |
| n | number of people in the stratum who started the drug |
| events | number of those people with the event in that window |
| covariates | numeric columns, for example indicators of age group and sex and their product |

The column names are yours to choose; you pass them to `prepare_data`. Every drug needs rows for both windows. Because the same people are followed before and after the fill, n is the same in the two windows of a stratum. A few rows might look like this:

| drug | age | sex | age_sex | period | n | events |
|---|---|---|---|---|---|---|
| A | 1 | 1 | 1 | 0 | 1520 | 2 |
| A | 1 | 1 | 1 | 1 | 1520 | 4 |
| A | 1 | 0 | 0 | 0 | 2304 | 1 |
| A | 1 | 0 | 0 | 1 | 2304 | 1 |
| B | 1 | 1 | 1 | 0 | 875 | 0 |

## Fitting the model

```python
import pandas as pd
from drugscreen import prepare_data, fit, fdr_curve, plot_fdr_curve, select

df = pd.read_csv("my_data.csv")
data = prepare_data(df, drug="drug", period="period", n="n", events="events",
                    covariates=["age", "sex", "age_sex"])
idata = fit(data)
```

`fit` runs two chains of 4,000 warmup and 4,000 retained iterations by default; other arguments of `pymc.sample` can be passed through. By default every column of the design (the intercept, the covariates and the period) has a drug-specific random effect, as in the claims-data analyses of the paper; `fit(data, random="intercept_period")` keeps only the random intercept and change, as in the simulations. It returns an ArviZ `InferenceData` object. In its posterior, `theta` is each drug's departure from the common change on the log odds scale, `delta` holds the inclusion indicators, `pi` holds the inclusion probability of each drug (each with a Beta(1, 1) prior), and `beta` holds the fixed effects, the last of which is the common change. Check convergence as for any PyMC fit, for example with `arviz.summary(idata, var_names=["beta", "chol_stds"])`.

## Choosing alpha_R and selecting drugs

A drug is selected when its posterior inclusion probability exceeds a threshold t. For each t on a grid, by default 100 values from 0.70 to 0.99 as in the paper, `fdr_curve` gives the number of drugs selected and the posterior expected false discovery rate of that set. `select` then takes the smallest t whose posterior expected FDR is below the level alpha_R that you give. There is no default for alpha_R, so look at the curve before you choose it.

```python
curve = fdr_curve(idata)
plot_fdr_curve(curve, alpha_r=0.05).savefig("fdr_curve.png")
table = select(idata, alpha_r=0.05)
```

The posterior expected FDR is computed under the model and does not guarantee frequentist FDR control, especially when events are rare or few drugs are screened. In the paper alpha_R was calibrated by simulation: with 922 drugs, alpha_R = 0.02 gave an FDR close to 0.05. The grid can be changed with the `thresholds` argument of `fdr_curve` and `select`.

`select` returns one row per drug with the inclusion probability (`pip`), the posterior mean of theta, the posterior mean of the relative odds ratio exp(theta) with a 95% highest-density credible interval, whether the drug was selected, and the direction of the departure (increased or decreased risk relative to the common change). The threshold used and the posterior expected FDR of the selected set are in `table.attrs`.

## Using co-prescription information

Pass a drug-by-drug correlation matrix to `fit`:

```python
idata = fit(data, sigma_d=sigma_d)
```

`sigma_d` can be a pandas DataFrame whose index and columns are the drug labels, or an array in the order of `data.drugs`. It must be symmetric and positive definite, with ones on the diagonal. Without `sigma_d` the drugs are independent a priori.

To build `sigma_d` from co-prescription counts, as in Section 3.3 of the paper, make a square table with the number of patients who filled each drug on the diagonal and the number who filled both drugs of each pair off the diagonal, and give the total number of patients:

```python
from drugscreen import coprescription_matrix, nearest_correlation

r = coprescription_matrix(counts, n_total=total_patients, measure="tetrachoric")
sigma_d = nearest_correlation(r)
```

`measure` is `"conditional"`, `"pearson"` or `"tetrachoric"`, defined in Supplement S.0 of the paper. The Pearson and tetrachoric matrices are often not positive definite. `nearest_correlation` returns a close matrix that is, and in doing so it can change the sign of small entries.

## Example

`examples/example.py` simulates 40 drugs, fits the model with and without a co-prescription matrix, saves the FDR curve and prints the selected drugs:

```
python examples/example.py
```

## Citation

If you use this code, please cite the paper above.

## License

Released under the MIT License; see LICENSE.
