"""Worst-case null bias of H1: no shared teacher noise, but teachers differ in student accuracy and difficulty slope."""
from multiprocessing import Pool
import numpy as np
import sim_v2 as S
from stats_v2 import *
SC = {"equal accuracy, equal slopes": (0, (1, 1, 1), .5), "gap 1.5 logits, equal slopes": (1, (1, 1, 1), .5),
      "gap 1.5, slopes 1.15/.9": (1, (1, 1.15, .9), .5), "gap 1.5, slopes 1.3/.8": (1, (1, 1.3, .8), .5),
      "gap 2.25, slopes 1.15/.9": (1.5, (1, 1.15, .9), .5), "gap 1.5, slopes 1.15/.9, no domain noise": (1, (1, 1.15, .9), 0)}


def one(a):
    seed, name = a
    g, sl, dn = SC[name]
    rng = np.random.default_rng(seed)
    Q = len(S.task)
    b = np.array(S.CENTER)[S.task] + rng.normal(0, 2, Q)
    de = rng.normal(size=(3, Q))
    P = np.empty((9, Q))
    for m in range(9):
        z = g * S.ABIL[T(m), D(m)] + b * sl[T(m)] + dn * de[D(m)] + .7 * rng.normal(size=Q)
        P[m] = rng.binomial(S.K, 1 / (1 + np.exp(-z))) / S.K
    C = pair_corr(residual_products(P, S.task))[0]
    return contrast(C), permutation_p(C)[0]


if __name__ == "__main__":
    with Pool(4) as pool:
        for name in SC:
            r = np.array(pool.map(one, [(s, name) for s in range(100)]))
            print(f"{name:<42} mean null contrast={r[:,0].mean():+.4f} sd={r[:,0].std():.4f} perm reject={np.mean(r[:,1]<.05):.2f}", flush=True)
