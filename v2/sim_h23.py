"""Null bias of H2 and H3 when teachers differ in accuracy but share no errors."""
from multiprocessing import Pool
import numpy as np
import sim_v2 as S
from stats_v2 import *


def one(a):
    seed, gap, w = a
    rng = np.random.default_rng(seed)
    Q = len(S.task)
    b = np.array(S.CENTER)[S.task] + rng.normal(0, 2, Q)
    te = rng.normal(size=(3, Q))
    A = []
    pop = rng.dirichlet(np.full(6, .5), Q)                      # item-specific popularity of 6 wrong answers
    tp = rng.dirichlet(np.full(6, .5), (3, Q))                  # teacher-specific preference (used when w > 0)
    for m in range(9):
        z = gap * S.ABIL[T(m), D(m)] + b + w * te[T(m)] + .7 * rng.normal(size=Q)
        wrong = rng.random((Q, 10)) < (1 / (1 + np.exp(-z)))[:, None]
        cdf = ((1 - .5 * w) * pop + .5 * w * tp[T(m)]).cumsum(1)
        cls = 1 + (rng.random((Q, 10))[:, :, None] > cdf[:, None, :]).sum(2).clip(0, 5)
        x = np.where(wrong, cls, 0)
        x[np.arange(10)[None] >= S.K[:, None]] = -2
        A.append(x)
    return np.nanmean(h2_items(A)), np.nanmean(h3_items(A))


if __name__ == "__main__":
    with Pool(4) as pool:
        for gap, w in [(0, 0), (1, 0), (1.5, 0), (1, .3), (1, .6)]:
            r = np.array(pool.map(one, [(s, gap, w) for s in range(100)]))
            print(f"accuracy gap x{gap}, teacher effect {w}: H2 mean={r[:,0].mean():+.4f} sd={r[:,0].std():.4f} | H3 mean={r[:,1].mean():+.4f} sd={r[:,1].std():.4f}", flush=True)
