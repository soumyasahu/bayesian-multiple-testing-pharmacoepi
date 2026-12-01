# Simulations

These scripts rerun the correct-specification simulations of Section 3.5 of the paper.

- Scenario 1: 922 drugs, of which 90 depart from the common change. The spike-and-slab model is fitted without co-prescription information and drugs are selected with alpha_R = 0.02, the value used for a target FDR of 0.05.
- Scenario 2: 100 drugs, of which 20 depart from the common change. The spike-and-slab model is fitted with and without co-prescription information and drugs are selected with alpha_R = 0.15, for a target FDR of 0.15.

The comparators are the empirical Bayes screens with a Bonferroni or Benjamini-Hochberg adjustment.

## Data

`data/strata.csv` lists the 922 drugs (numbered 1 to 922), the age, sex and age-by-sex strata, the window (time = 0 before and 1 after the first fill) and the number of people n in each stratum. It holds no outcome data.

`data/drug_intercepts.csv` gives the drug-specific intercepts on the log odds scale (columns drug and intercept), estimated from the claims data.

`data/drugs_100.csv` lists the 100 drugs of Scenario 2. `drug` refers to `strata.csv`, `id` is the drug number used in the simulated files, and `effect` is the true departure from the common change.

The data are generated from

```
logit p = -9.36 + 1.10 age - 0.212 sex - 0.823 age_sex + 0.078 time + intercept[drug] + time * effect[drug]
```

with the event count in each row drawn from a binomial distribution with size n. In Scenario 1 the 90 signals have effects -1 (10 drugs), -0.75 (20), -0.5 (30) and 0.5 (30); their positions are listed in `settings.py`. In Scenario 2, three signals have effect -0.75 and 17 have effect -0.5. The prior correlation matrix of the co-prescription model has entries drawn from U(0.25, 0.40) among the first 30 drugs, which include the 20 signals, and zeros elsewhere. A new matrix is drawn for each data set.

## Steps

Run the scripts from this folder. Scenario 1:

```
python 01_simulate.py --setting 922 --replicates 1000 --out sim_922
python 02_fit_spike_slab.py --data sim_922 --prior identity --out fits_922
python 03_evaluate.py --pips fits_922 --setting 922 --alpha-r 0.02
Rscript 04_comparators.R sim_922 922 0.05,0.10,0.15
```

Scenario 2:

```
python 01_simulate.py --setting 100 --replicates 1000 --out sim_100
python 02_fit_spike_slab.py --data sim_100 --prior identity --out fits_100_identity
python 02_fit_spike_slab.py --data sim_100 --prior coprescription --out fits_100_coprescription
python 03_evaluate.py --pips fits_100_identity --setting 100 --alpha-r 0.15
python 03_evaluate.py --pips fits_100_coprescription --setting 100 --alpha-r 0.15
Rscript 04_comparators.R sim_100 100 0.15
```

`01_simulate.py` writes one CSV file per replicate. `02_fit_spike_slab.py` fits each replicate with one chain of 4,000 warmup and 4,000 retained iterations, runs one replicate per process (set the number with `--processes`), and saves the posterior inclusion probabilities. If it is stopped, running it again skips the replicates already done. `03_evaluate.py` applies the selection rule and prints the median, MAD, mean and Monte Carlo standard error of the number of drugs selected, the power and the false discovery proportion (FDP). The mean FDP estimates the FDR. `04_comparators.R` prints the same summaries for the comparators at each level given on the command line.
