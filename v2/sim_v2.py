"""Null bias, false-positive rate, CI coverage and power for the v2 primary contrast, on simulated data only."""
import sys
from multiprocessing import Pool
import numpy as np
from stats_v2 import *
SIZES = [(30, 10), (40, 10), (515, 3), (500, 1), (500, 1)]
CENTER = [1.5, -0.8, 0.8, -1.8, 0.6]                       # rough mean difficulty per task
ABIL = np.array([[1.0, 1.5, 1.4], [-0.6, 0.0, 0.0], [-0.5, 0.1, 0.1]])   # weak teacher 0, large accuracy gaps
task = np.concatenate([[k] * n for k, (n, _) in enumerate(SIZES)])
K = np.concatenate([[k] * n for n, k in SIZES])


def one(a):
    seed, w = a
    rng = np.random.default_rng(seed)
    Q = len(task)
    b = np.array(CENTER)[task] + rng.normal(0, 2, Q)
    te, de = rng.normal(size=(3, Q)), rng.normal(size=(3, Q))
    P = np.empty((9, Q))
    for m in range(9):
        z = ABIL[T(m), D(m)] + b * [1, 1.15, .9][T(m)] + w * te[T(m)] + .5 * de[D(m)] + .7 * rng.normal(size=Q)
        P[m] = rng.binomial(K, 1 / (1 + np.exp(-z))) / K
    R = residual_products(P, task)
    C = pair_corr(R)[0]
    est = contrast(C)
    bs = contrast(pair_corr(R, item_weights(task, 1000, rng)))
    return est, bs.std(), np.mean(bs <= 0), permutation_p(C)[0]


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    with Pool(4) as pool:
        for w in (0, .3, .5, .7):
            r = np.array(pool.map(one, [(s, w) for s in range(n)]))
            print(f"teacher effect sd={w}: mean={r[:,0].mean():+.4f} sd={r[:,0].std():.4f} mean boot se={r[:,1].mean():.4f} "
                  f"boot reject={np.mean(r[:,2]<.05):.3f} perm reject={np.mean(r[:,3]<.05):.3f} both={np.mean((r[:,2]<.05)&(r[:,3]<.05)):.3f}", flush=True)
