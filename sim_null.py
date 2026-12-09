import sys, numpy as np
sys.path.insert(0, r"C:\Users\Cherr\OneDrive\Documents\Coding\distill-diversity")
from analyze import resid_corr
rng = np.random.default_rng(2)
# columns: 0 anchor (Llama student), 1 same-teacher partner, 2 other-teacher partner, 3-6 others (incl weak instruct)
def sim(n, thr_partner2, w):
    diff, sh = rng.normal(size=n), rng.normal(size=n)
    mk = lambda thr, ws: ((diff + ws * sh + rng.normal(size=n)) > thr).astype(float)
    return np.column_stack([mk(1.2, w), mk(1.3, w), mk(thr_partner2, 0), mk(0.2, 0), mk(0.2, 0), mk(0.4, 0), mk(1.1, 0)])
for thr2, label in [(1.3, "matched"), (1.1, "partner2 ~5pp less accurate"), (1.5, "partner2 ~4pp more accurate")]:
    for w in (0.0, 0.7):
        d = np.array([resid_corr(E, 0, 1) - resid_corr(E, 0, 2) for E in (sim(500, thr2, w) for _ in range(300))])
        print(f"{label:<30} shared_w={w}: mean DiD={d.mean():+.3f}  sd={d.std():.3f}  reject rate (DiD>1.645sd)={np.mean(d > 1.645*d.std() if w==0 else d>0):.2f}")
