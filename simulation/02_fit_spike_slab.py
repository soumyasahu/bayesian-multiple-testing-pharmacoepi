"""Fit the spike-and-slab model to each simulated data set and save the inclusion probabilities.

    python 02_fit_spike_slab.py --data sim_922 --prior identity --out fits_922
    python 02_fit_spike_slab.py --data sim_100 --prior identity --out fits_100_identity
    python 02_fit_spike_slab.py --data sim_100 --prior coprescription --out fits_100_coprescription

As in the paper, each data set is fit with one chain of 4,000 warmup and 4,000 retained
iterations. With --prior coprescription a new prior correlation matrix is drawn for each data set
(settings.prior_correlation_100). Data sets whose output file already exists are skipped, so an
interrupted run can be restarted.
"""

import argparse
import glob
import os
import sys
from multiprocessing import Pool

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from drugscreen import fit, inclusion_probabilities, prepare_data  # noqa: E402

import settings as S  # noqa: E402


def fit_one(job):
    path, prior, out_dir, draws, tune = job
    out = os.path.join(out_dir, os.path.basename(path).replace("data_", "pip_"))
    if os.path.exists(out):
        return out
    df = pd.read_csv(path)
    data = prepare_data(df, drug="drug", period="time", n="n", events="y",
                        covariates=["age", "sex", "age_sex"])
    sigma_d = S.prior_correlation_100(data.n_drugs) if prior == "coprescription" else None
    idata = fit(data, sigma_d=sigma_d, random="intercept_period", draws=draws, tune=tune,
                chains=1, cores=1, progressbar=False, compute_convergence_checks=False)
    inclusion_probabilities(idata).to_frame().to_csv(out, index_label="drug")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", required=True, help="folder written by 01_simulate.py")
    parser.add_argument("--prior", choices=["identity", "coprescription"], default="identity")
    parser.add_argument("--out", required=True)
    parser.add_argument("--processes", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument("--tune", type=int, default=4000)
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.data, "data_*.csv")))
    if not files:
        raise SystemExit(f"no data_*.csv files in {args.data}")
    os.makedirs(args.out, exist_ok=True)
    jobs = [(f, args.prior, args.out, args.draws, args.tune) for f in files]
    with Pool(args.processes) as pool:
        for i, _ in enumerate(pool.imap_unordered(fit_one, jobs), start=1):
            print(f"{i}/{len(jobs)} done", flush=True)


if __name__ == "__main__":
    main()
