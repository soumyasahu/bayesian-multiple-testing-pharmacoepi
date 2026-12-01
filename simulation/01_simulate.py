"""Generate data sets for the correct-specification simulations of Section 3.5.

    python 01_simulate.py --setting 922 --replicates 1000 --out sim_922
    python 01_simulate.py --setting 100 --replicates 1000 --out sim_100

Each data set keeps the strata and their sizes from data/strata.csv and draws new event counts.
The files have columns drug, age, sex, age_sex, time, n and y.
"""

import argparse
import os

import numpy as np
from scipy.special import expit

import settings as S


def design(setting):
    strata = S.load_strata()
    intercepts = S.load_intercepts()
    if setting == "922":
        effect = np.zeros(922)
        effect[S.SIGNALS_922 - 1] = S.EFFECTS_922
        out = strata.copy()
        drug = out["drug"].to_numpy() - 1
        shift = effect[drug]
    else:
        chosen = S.load_design_100()
        position = dict(zip(chosen["drug"], chosen["id"]))
        out = strata[strata["drug"].isin(position)].copy()
        out["id"] = out["drug"].map(position)
        out = out.sort_values("id", kind="stable")
        drug = out["drug"].to_numpy() - 1
        shift = chosen.set_index("id").loc[out["id"], "effect"].to_numpy()
        out = out.assign(drug=out["id"]).drop(columns="id")
    eta = (S.INTERCEPT + sum(b * out[k].to_numpy() for k, b in S.BETA.items())
           + intercepts[drug] + out["time"].to_numpy() * shift)
    return out.reset_index(drop=True), expit(eta)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--setting", choices=["922", "100"], required=True)
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    base, prob = design(args.setting)
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng()
    width = len(str(args.replicates))
    for r in range(1, args.replicates + 1):
        sim = base.copy()
        sim["y"] = rng.binomial(sim["n"].to_numpy(), prob)
        sim.to_csv(os.path.join(args.out, f"data_{r:0{width}d}.csv"), index=False)
    print(f"{args.replicates} data sets written to {args.out}")


if __name__ == "__main__":
    main()
