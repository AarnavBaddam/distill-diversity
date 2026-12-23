"""Post-hoc check (not pre-registered): how far from zero would H1 and H3 sit if students shared nothing but difficulty?

Each student's error rate per item is modelled per task from the real data (logit of the mean error of the other eight),
plus independent item noise that brings split-half stability near the observed level. 200 simulated data sets."""
import json
from multiprocessing import Pool
import numpy as np
from analyze_v2 import *

A, task, _ = load(GRID)
K = (A != -2).sum(2)
P = err(A)
MU = np.empty(P.shape)
for m in range(9):
    d = (P.sum(0) - P[m] + .5) / 9
    for t in np.unique(task):
        s = task == t
        MU[m, s] = fit_logistic(np.log(d[s] / (1 - d[s])), P[m, s])
L = np.log(MU / (1 - MU))


def one(seed):
    rng = np.random.default_rng(seed)
    p = 1 / (1 + np.exp(-(1.35 * L + 1.5 * rng.normal(size=L.shape))))
    X = np.where(rng.random(A.shape) < p[:, :, None], 1 + rng.integers(0, 5, A.shape), 0)
    X[A == -2] = -2
    return contrast(pair_corr(residual_products(err(X), task))[0]), np.nanmean(h3_items(X))


if __name__ == "__main__":
    with Pool(4) as pool:
        r = np.array(pool.map(one, range(200)))
    o = {"H1_null_mean": r4(r[:, 0].mean()), "H1_null_sd": r4(r[:, 0].std()), "H1_null_max": r4(r[:, 0].max()),
         "H3_null_mean": r4(r[:, 1].mean()), "H3_null_sd": r4(r[:, 1].std())}
    (HERE.parent / "results" / "study2_null_check.json").write_text(json.dumps(o, indent=2))
    print(o)
