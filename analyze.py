"""Pre-registered analysis (PREREGISTRATION.md v1.0). Usage: python analyze.py [--boot 10000] [--selftest]

Reads outputs/<tag>.jsonl for the 7 models, keeps items every model has, and writes results/summary.json.
"""
import argparse, json, itertools, warnings
from pathlib import Path
import numpy as np

warnings.filterwarnings("ignore")
TAGS = ["r1_qwen7b", "r1_llama8b", "qwen_math7b_it", "llama31_8b_it", "qwen25_7b_it", "ot1_7b", "ot3_7b"]
S = ("r1_qwen7b", "r1_llama8b")           # same teacher, different architecture
B = ("qwen_math7b_it", "llama31_8b_it")   # architecture-matched, no shared teacher
H4_PAIRS = [("r1_qwen7b", "qwen_math7b_it"), ("ot1_7b", "ot3_7b"), ("ot1_7b", "qwen25_7b_it")]


def logit(p):
    return np.log(p / (1 - p))


def fit_logistic(x, y, ridge=1e-3, iters=25):
    """Newton-Raphson for P(y=1) = sigmoid(a + b*x). Small ridge keeps it finite under separation."""
    X = np.column_stack([np.ones_like(x), x])
    w = np.zeros(2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (y - p) - ridge * w
        H = (X * (p * (1 - p))[:, None]).T @ X + ridge * np.eye(2)
        step = np.linalg.solve(H, g)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return 1 / (1 + np.exp(-X @ w))


def resid_corr(E, i, j):
    """Difficulty-adjusted error correlation for model columns i, j (leave-pair-out difficulty)."""
    others = [k for k in range(E.shape[1]) if k not in (i, j)]
    n = len(others)
    d = (E[:, others].sum(1) + 0.5) / (n + 1)   # smoothed so logit stays finite
    x = logit(d)
    ri = E[:, i] - fit_logistic(x, E[:, i])
    rj = E[:, j] - fit_logistic(x, E[:, j])
    if ri.std() == 0 or rj.std() == 0:
        return np.nan
    return float(np.corrcoef(ri, rj)[0, 1])


def kappa(a, b):
    po = np.mean(a == b)
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else np.nan


def same_wrong_share(E, SW, i, j):
    """Among items both wrong and both parsed, share with equivalent answers. SW[item, pair] precomputed."""
    both = (E[:, i] == 1) & (E[:, j] == 1) & ~np.isnan(SW)
    return float(np.nanmean(SW[both])) if both.any() else np.nan


def trio_gain(C, A, trio, acc):
    """Majority vote: an answer shared by >=2 members wins, else the best member's answer.
    C: items x models correct (0/1). A[item][(m1,m2)] = answers equivalent. Returns ens acc - best member acc."""
    a, b, c = trio
    best = max(trio, key=lambda m: acc[m])
    ens = np.empty(C.shape[0])
    for t in range(C.shape[0]):
        if A[t][(a, b)] or A[t][(a, c)]:
            ens[t] = C[t, a]
        elif A[t][(b, c)]:
            ens[t] = C[t, b]
        else:
            ens[t] = C[t, best]
    return ens.mean() - acc[best]


def load():
    rows = {}
    for tag in TAGS:
        p = Path(f"outputs/{tag}.jsonl")
        rows[tag] = {r["item"]: r for r in map(json.loads, p.open(encoding="utf-8"))} if p.exists() else {}
    items = sorted(set.intersection(*(set(v) for v in rows.values())))
    return rows, items


def answer_equiv(rows, items):
    from grade import is_correct
    eq = []
    for it in items:
        d = {}
        for i, j in itertools.combinations(range(len(TAGS)), 2):
            ai, aj = rows[TAGS[i]][it]["answer"], rows[TAGS[j]][it]["answer"]
            v = ai is not None and aj is not None and is_correct(ai, aj)
            d[(i, j)] = d[(j, i)] = v
        eq.append(d)
    return eq


def stats(E, EQ, idx):
    """All test statistics on an item resample idx."""
    Es = E[idx]
    eqs = [EQ[t] for t in idx]
    ti = {t: k for k, t in enumerate(TAGS)}
    si, bi = (ti[S[0]], ti[S[1]]), (ti[B[0]], ti[B[1]])
    out = {}
    SW = lambda i, j: np.array([np.nan if (Es[k, i] == 0 or Es[k, j] == 0) else float(eqs[k][(i, j)]) for k in range(len(idx))])
    # Amendment v1.1 primary: anchor R1-Llama; partners OT1 (R1 teacher) vs OT3 (QwQ teacher), same base.
    A, P1, P0 = ti["r1_llama8b"], ti["ot1_7b"], ti["ot3_7b"]
    out["r_A_ot1"], out["r_A_ot3"] = resid_corr(Es, A, P1), resid_corr(Es, A, P0)
    out["H1_DiD"] = out["r_A_ot1"] - out["r_A_ot3"]
    out["sw_A_ot1"], out["sw_A_ot3"] = same_wrong_share(Es, SW(A, P1), A, P1), same_wrong_share(Es, SW(A, P0), A, P0)
    out["H2_diff"] = out["sw_A_ot1"] - out["sw_A_ot3"]
    # secondary H1b: partner R1-Qwen (R1 teacher) vs OT3
    out["r_A_r1q"] = resid_corr(Es, A, ti["r1_qwen7b"])
    out["H1b_DiD"] = out["r_A_r1q"] - out["r_A_ot3"]
    # secondary (original v1.0 H1/H2, biased by the accuracy gap between S and B; see amendment)
    out["r_S"], out["r_B"] = resid_corr(Es, *si), resid_corr(Es, *bi)
    out["SB_DiD"] = out["r_S"] - out["r_B"]
    out["sw_S"], out["sw_B"] = same_wrong_share(Es, SW(*si), *si), same_wrong_share(Es, SW(*bi), *bi)
    C = 1 - Es
    acc = C.mean(0)
    gains_with, gains_without = [], []
    for trio in itertools.combinations(range(len(TAGS)), 3):
        if acc[list(trio)].max() - acc[list(trio)].min() > 0.03:   # accuracy-matched within 3 points
            continue
        g = trio_gain(C, eqs, trio, acc)
        (gains_with if set(si) <= set(trio) else gains_without).append(g)
    out["n_trios_with"], out["n_trios_without"] = len(gains_with), len(gains_without)
    out["H3_diff"] = (np.mean(gains_with) - np.mean(gains_without)) if gains_with and gains_without else np.nan
    return out


def holm(pvals):
    order = sorted(pvals, key=pvals.get)
    m, adj, running = len(order), {}, 0
    for k, h in enumerate(order):
        running = max(running, min(1, (m - k) * pvals[h]))
        adj[h] = running
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()

    rows, items = load()
    print(f"items with all {len(TAGS)} models: {len(items)}")
    E = np.array([[0 if rows[t][it]["correct"] else 1 for t in TAGS] for it in items], dtype=float)
    TR = np.array([[rows[t][it]["truncated"] for t in TAGS] for it in items])
    EQ = answer_equiv(rows, items)
    n = len(items)

    summary = {"n_items": n, "models": {}}
    for k, t in enumerate(TAGS):
        summary["models"][t] = {"accuracy": round(1 - E[:, k].mean(), 4), "truncation_rate": round(TR[:, k].mean(), 4),
                                "mean_tokens": round(np.mean([rows[t][it]["tokens"] for it in items]))}

    # full pairwise matrices (raw + adjusted)
    summary["pairs"] = {}
    for i, j in itertools.combinations(range(len(TAGS)), 2):
        summary["pairs"][f"{TAGS[i]}|{TAGS[j]}"] = {
            "r_adj": round(resid_corr(E, i, j), 4), "kappa": round(kappa(E[:, i], E[:, j]), 4),
            "p_both_wrong": round(float(np.mean(E[:, i] * E[:, j])), 4),
            "same_wrong": same_wrong_share(E, np.array([np.nan if E[k, i] == 0 or E[k, j] == 0 else float(EQ[k][(i, j)]) for k in range(n)]), i, j),
        }

    point = stats(E, EQ, np.arange(n))
    rng = np.random.default_rng(0)
    boots = [stats(E, EQ, rng.integers(0, n, n)) for _ in range(a.boot)]
    tests = {}
    for key, sign in [("H1_DiD", 1), ("H2_diff", 1), ("H3_diff", -1)]:
        v = np.array([b[key] for b in boots], dtype=float)
        v = v[~np.isnan(v)]
        if len(v) == 0 or np.isnan(point[key]):
            tests[key] = {"estimate": None, "note": "untestable (no eligible pairs/trios)"}
            continue
        p = float(np.mean(sign * v <= 0))   # one-sided bootstrap p
        tests[key] = {"estimate": round(point[key], 4), "ci95": [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)], "p_one_sided": p}
    adj = holm({k: v["p_one_sided"] for k, v in tests.items() if "p_one_sided" in v})
    for k in adj:
        tests[k]["p_holm"] = round(adj[k], 4)
    tests["H1_DiD"]["meets_practical_0.05"] = tests["H1_DiD"].get("estimate") is not None and tests["H1_DiD"]["estimate"] > 0.05
    for key in ("H1b_DiD", "SB_DiD"):   # secondary, CI only, no Holm
        v = np.array([b[key] for b in boots], dtype=float)
        v = v[~np.isnan(v)]
        tests[key] = {"estimate": round(point[key], 4), "ci95": [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)], "secondary": True}
    summary["point"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in point.items()}
    summary["tests"] = tests

    # robustness 1: drop items truncated for any model in S or B; robustness 3: by level
    ti = {t: k for k, t in enumerate(TAGS)}
    keep = ~TR[:, [ti[m] for m in ("r1_llama8b", "ot1_7b", "ot3_7b")]].any(1)
    rk = ("r_A_ot1", "r_A_ot3", "H1_DiD")
    summary["robust_no_trunc"] = {k: stats(E, EQ, np.where(keep)[0])[k] for k in rk}
    levels = np.array([rows[TAGS[0]][it]["level"] for it in items])
    summary["by_level"] = {name: {k: stats(E, EQ, np.where(np.isin(levels, lv))[0])[k] for k in rk}
                           for name, lv in [("L1-2", [1, 2]), ("L3", [3]), ("L4-5", [4, 5])]}

    Path("results").mkdir(exist_ok=True)
    Path("results/summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({"models": summary["models"], "tests": tests}, indent=2, default=float))


def selftest():
    rng = np.random.default_rng(1)
    n = 2000
    diff = rng.normal(size=n)
    shared = rng.normal(size=n)
    def model(w_shared):
        z = diff + w_shared * shared + rng.normal(size=n)
        return (z > 1.0).astype(float)
    E = np.column_stack([model(1.5), model(1.5)] + [model(0) for _ in range(5)])
    r_shared = resid_corr(E, 0, 1)
    r_indep = resid_corr(E, 2, 3)
    assert r_shared > r_indep + 0.1, (r_shared, r_indep)
    print(f"raw r_adj: shared={r_shared:.3f} independent={r_indep:.3f} (independent > 0 shows the coarse-difficulty bias)")

    assert holm({"a": 0.01, "b": 0.04, "c": 0.03}) == {"a": 0.03, "c": 0.06, "b": 0.06}
    print(f"selftest ok: r_shared={r_shared:.3f} r_indep={r_indep:.3f}")


if __name__ == "__main__":
    main()
