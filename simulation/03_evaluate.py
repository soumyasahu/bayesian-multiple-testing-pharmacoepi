"""Select drugs in each replicate and summarize the number selected, the power and the FDP.

    python 03_evaluate.py --pips fits_922 --setting 922 --alpha-r 0.02
    python 03_evaluate.py --pips fits_100_identity --setting 100 --alpha-r 0.15
    python 03_evaluate.py --pips fits_100_coprescription --setting 100 --alpha-r 0.15

The threshold on the inclusion probabilities is the smallest value in the grid 0.70, ..., 0.99
whose posterior expected FDR is below alpha_R. The FDP of a replicate with no selections is 0.
The summary gives the median, the median absolute deviation (MAD), the mean, and the Monte Carlo
standard error of the mean (MCSE, standard deviation over replicates divided by the square root
of their number). The mean FDP estimates the FDR.
"""

import argparse
import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from drugscreen import choose_threshold, fdr_curve  # noqa: E402

import settings as S  # noqa: E402


def evaluate(pip, truth, alpha_r):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = choose_threshold(fdr_curve(pip), alpha_r)
    chosen = set(pip.index[pip > t])
    true_pos = len(chosen & truth)
    fdp = (len(chosen) - true_pos) / len(chosen) if chosen else 0.0
    return dict(n_selected=len(chosen), power=true_pos / len(truth), fdp=fdp, threshold=t)


def summarize(results):
    def mad(x):
        return np.median(np.abs(x - np.median(x)))

    r = len(results)
    return pd.DataFrame({
        "median": results.median(),
        "MAD": results.apply(mad),
        "mean": results.mean(),
        "MCSE": results.std(ddof=1) / np.sqrt(r),
    }).T


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pips", required=True, help="folder written by 02_fit_spike_slab.py")
    parser.add_argument("--setting", choices=["922", "100"], required=True)
    parser.add_argument("--alpha-r", type=float, required=True)
    args = parser.parse_args()

    truth = S.signals(args.setting)
    files = sorted(glob.glob(os.path.join(args.pips, "pip_*.csv")))
    if not files:
        raise SystemExit(f"no pip_*.csv files in {args.pips}")
    rows = []
    for f in files:
        pip = pd.read_csv(f, index_col="drug")["pip"]
        rows.append(evaluate(pip, truth, args.alpha_r))
    results = pd.DataFrame(rows)
    results.to_csv(os.path.join(args.pips, "replicates.csv"), index=False)
    summary = summarize(results)
    summary.to_csv(os.path.join(args.pips, "summary.csv"))
    print(f"{len(results)} replicates, alpha_R = {args.alpha_r}")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
