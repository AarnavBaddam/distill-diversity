"""POST-HOC EXPLORATORY analyses (Addendum A1, written after primary results were seen). Not confirmatory.
  X2: pooled same-wrong-answer share, same-teacher vs different-teacher pairs among the 4 reasoning models.
  X3: ensemble gain over best member for all 35 trios, regressed on 'contains both R1 students'
      plus member accuracy (mean, spread), instead of the 3-point matching rule that left no eligible trios.
Usage: python posthoc.py [--boot 2000] [--selftest]   -> results/posthoc_summary.json"""
import argparse, itertools, json, warnings
from pathlib import Path
import numpy as np
from analyze import TAGS, load, answer_equiv, same_wrong_share, trio_gain

warnings.filterwarnings("ignore")
ti = {t: k for k, t in enumerate(TAGS)}
R1 = ["r1_qwen7b", "r1_llama8b", "ot1_7b"]   # all trained on DeepSeek-R1 traces
SAME = [(ti[a], ti[b]) for a, b in itertools.combinations(R1, 2)]
DIFF = [(ti[a], ti["ot3_7b"]) for a in R1]     # OT3: QwQ-32B teacher
BOTH = {ti["r1_qwen7b"], ti["r1_llama8b"]}


def x2(E, EQ):
    def share(pairs):
        vals = []
        for i, j in pairs:
            sw = np.array([np.nan if E[k, i] == 0 or E[k, j] == 0 else float(EQ[k][(i, j)]) for k in range(len(E))])
            vals.append(same_wrong_share(E, sw, i, j))
        return float(np.nanmean(vals))
    return share(SAME) - share(DIFF)


def x3(E, EQ):
    C = 1 - E
    acc = C.mean(0)
    X, y = [], []
    for trio in itertools.combinations(range(len(TAGS)), 3):
        a = acc[list(trio)]
        X.append([1.0, float(BOTH <= set(trio)), a.mean(), a.max() - a.min()])
        y.append(trio_gain(C, EQ, trio, acc))
    beta, *_ = np.linalg.lstsq(np.array(X), np.array(y), rcond=None)
    return float(beta[1])   # gain difference for trios with both R1 students, accuracy-adjusted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    rows, items = load()
    E = np.array([[0 if rows[t][it]["correct"] else 1 for t in TAGS] for it in items], float)
    EQ = answer_equiv(rows, items)
    n, rng = len(items), np.random.default_rng(0)
    out = {"n_items": n, "label": "POST-HOC EXPLORATORY (Addendum A1)"}
    for name, f, sign in [("X2_pooled_same_wrong", x2, 1), ("X3_trio_gain_adj", x3, -1)]:
        pt = f(E, EQ)
        bs = []
        for _ in range(a.boot):
            idx = rng.integers(0, n, n)
            bs.append(f(E[idx], [EQ[k] for k in idx]))
        bs = np.array(bs)
        bs = bs[~np.isnan(bs)]
        out[name] = {"estimate": round(pt, 4), "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                     "p_one_sided_uncorrected": round(float(np.mean(sign * bs <= 0)), 4)}
    Path("results/posthoc_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def selftest():
    # trios where both R1 students share errors should gain less: build data where cols 0,1 err together
    rng = np.random.default_rng(0)
    n = 400
    base = rng.random((n, len(TAGS))) < 0.15
    base[:, 1] = base[:, 0] | (rng.random(n) < 0.02)
    E = base.astype(float)
    EQ = [{(i, j): bool(E[k, i] == 0 and E[k, j] == 0) for i in range(len(TAGS)) for j in range(len(TAGS))} for k in range(n)]
    for k in range(n):   # correlated errors also give the same wrong answer
        EQ[k][(0, 1)] = EQ[k][(1, 0)] = True if E[k, 0] and E[k, 1] else EQ[k][(0, 1)]
    assert x3(E, EQ) < 0, x3(E, EQ)
    print("posthoc selftest ok, X3 =", round(x3(E, EQ), 4))


if __name__ == "__main__":
    main()
