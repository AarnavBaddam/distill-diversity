"""Robustness 4: how much does each model agree with itself across seeds? (ceiling for between-model r_adj)
Usage: python seed_ceiling.py   -> results/seed_ceiling.json"""
import json
from pathlib import Path
import numpy as np
from analyze import TAGS, resid_corr, kappa

def load(tag):
    p = Path(f"outputs/{tag}.jsonl")
    return {r["item"]: r for r in map(json.loads, p.open(encoding="utf-8"))} if p.exists() else {}

base = {t: load(t) for t in TAGS}
out = {}
for t in TAGS:
    s1 = load(f"{t}_s1")
    if not s1:
        continue
    items = sorted(set(s1).intersection(*(set(v) for v in base.values())))
    E = np.array([[0 if base[m][it]["correct"] else 1 for m in TAGS] + [0 if s1[it]["correct"] else 1] for it in items], float)
    i, j = TAGS.index(t), len(TAGS)
    out[t] = {"n": len(items), "r_adj_self": round(resid_corr(E, i, j), 4), "kappa_self": round(kappa(E[:, i], E[:, j]), 4),
              "acc_seed0": round(1 - E[:, i].mean(), 4), "acc_seed1": round(1 - E[:, j].mean(), 4)}
Path("results").mkdir(exist_ok=True)
Path("results/seed_ceiling.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
