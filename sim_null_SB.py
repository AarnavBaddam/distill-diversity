import sys, numpy as np
sys.path.insert(0, r"C:\Users\Cherr\OneDrive\Documents\Coding\distill-diversity")
from analyze import resid_corr
rng = np.random.default_rng(3)
def sim(n):
    diff = rng.normal(size=n)
    mk = lambda thr: ((diff + rng.normal(size=n)) > thr).astype(float)
    return np.column_stack([mk(1.2), mk(1.3), mk(1.3), mk(0.2), mk(0.2), mk(0.4), mk(1.1)])
d = np.array([resid_corr(E, 0, 1) - resid_corr(E, 3, 4) for E in (sim(500) for _ in range(300))])
print(f"original S vs B under null: mean DiD={d.mean():+.3f} sd={d.std():.3f} false-positive rate={np.mean(d>1.645*d.std()):.2f}")
