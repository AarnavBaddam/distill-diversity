"""Study 2 analysis (PREREGISTRATION_V2.md, amended v2.1). Reads v2/data/*.json, writes results/study2_summary.json."""
import json
from pathlib import Path
import numpy as np
from stats_v2 import *

HERE = Path(__file__).resolve().parent
TEACHERS, DOMAINS = ["phi", "qwq", "r1"], ["math", "code", "science"]
STEM = {"math": "e1_math_all", "code": "e1_code_fasttext", "science": "e1_science_longest"}
TAIL = {"phi": "phi_eval_636d", "qwq": "qwq_together_eval_636d", "r1": "r1_eval_2e29"}
GRID = [f"{STEM[d]}_{TAIL[t]}" for t in TEACHERS for d in DOMAINS]
TASKS = ["AIME24", "AMC23", "JEEBench", "MATH500", "MMLUPro"]
MARGIN = {"H1": .03, "H2": 0.0, "H3": .015}
MEANINGFUL = {"H1": .05, "H2": .02, "H3": .015}
B, KMAX = 10000, 10
r4 = lambda x: round(float(x), 4)


def load(names, tasks=TASKS):
    data = [json.loads((HERE / "data" / f"{n}.json").read_text(encoding="utf-8")) for n in names]
    items = sorted(set.intersection(*(set(d) for d in data)))
    items = [i for i in items if i.split("|")[0] in tasks]
    A = np.full((len(names), len(items), KMAX), -2)
    for m, d in enumerate(data):
        for q, i in enumerate(items):
            A[m, q, :len(d[i])] = d[i]
    return A, np.array([tasks.index(i.split("|")[0]) for i in items]), items


def err(A, parsed_only=False):
    ok = (A >= 0) if parsed_only else (A != -2)
    return ((A != 0) & ok).sum(2) / np.maximum(ok.sum(2), 1)


def ci(v):
    return [r4(np.percentile(v, 2.5)), r4(np.percentile(v, 97.5))]


def h1(P, task, W, plus=SAME, minus=DIFF):
    R = residual_products(P, task)
    C, bs = pair_corr(R)[0], []
    for k in range(0, len(W), 1000):
        bs.append(contrast(pair_corr(R, W[k:k + 1000]), plus, minus))
    return C, contrast(C, plus, minus), np.concatenate(bs)


def perm_p(A, f):
    """Relabel teachers within domains by reordering students, then recompute f."""
    vals = []
    for perm in relabelings():
        order = [3 * perm[d][t] + d for t in range(NT) for d in range(ND)]
        vals.append(f(A[order]))
    return float(np.mean(np.array(vals) >= vals[0] - 1e-12))


def main():
    A, task, items = load(GRID)
    rng = np.random.default_rng(0)
    W = item_weights(task, B, rng)
    out = {"n_items": len(items), "items_per_task": {t: int((task == k).sum()) for k, t in enumerate(TASKS)}, "students": {}}
    P = err(A)
    for m, n in enumerate(GRID):
        out["students"][f"{TEACHERS[T(m)]}/{DOMAINS[D(m)]}"] = {
            "set": n, "accuracy": {t: r4(1 - P[m, task == k].mean()) for k, t in enumerate(TASKS)}, "accuracy_all_items": r4(1 - P[m].mean()),
            "no_answer": r4(((A[m] == -1).sum(1) / (A[m] != -2).sum(1)).mean())}

    C, e1, b1 = h1(P, task, W)
    d2, d3 = h2_items(A), h3_items(A)
    res = {"H1": (e1, b1, permutation_p(C)[0]),
           "H2": (np.nanmean(d2), wmean(d2, W), perm_p(A, lambda X: np.nanmean(h2_items(X)))),
           "H3": (np.nanmean(d3), wmean(d3, W), perm_p(A, lambda X: np.nanmean(h3_items(X))))}
    ph = holm({h: float(np.mean(v[1] <= MARGIN[h])) for h, v in res.items()})
    out["primary"] = {}
    for h, (e, bs, pp) in res.items():
        hi = np.percentile(bs, 97.5)
        verdict = ("supported" if ph[h] < .05 and pp < .05 and e >= MEANINGFUL[h] else
                   "ruled out at a meaningful size" if hi < MEANINGFUL[h] else "inconclusive")
        out["primary"][h] = {"estimate": r4(e), "ci95": ci(bs), "p_margin": r4(np.mean(bs <= MARGIN[h])), "p_holm": r4(ph[h]),
                             "p_permutation": r4(pp), "p_vs_zero": r4(np.mean(bs <= 0)), "verdict": verdict}
    ix = {p: k for k, p in enumerate(PAIRS)}
    lev = lambda ps: r4(C[[ix[p] for p in ps]].mean())
    sw = lambda ps: r4(np.nanmean(same_wrong_items(A, ps)[~np.isnan(d2)]))
    va = lambda tr: r4(np.mean([np.nanmean(vote_acc(A, t), 1).mean() for t in tr]))
    out["levels"] = {"r": {"same_teacher": lev(SAME), "different": lev(DIFF), "same_questions": lev(QONLY)},
                     "same_wrong": {"same_teacher": sw(SAME), "different": sw(DIFF), "items": int((~np.isnan(d2)).sum())},
                     "vote_accuracy": {"same_teacher": va(TRIO_SAME), "different": va(TRIO_DIFF)}}
    out["pairs_r"] = {f"{i}-{j}": r4(C[k]) for k, (i, j) in enumerate(PAIRS)}

    sec = out["secondary"] = {}
    _, e, bs = h1(P, task, W, QONLY)
    q2 = same_wrong_items(A, QONLY) - same_wrong_items(A, DIFF)
    sec["S1_same_questions"] = {"H1_stat": [r4(e), ci(bs)], "H2_stat": [r4(np.nanmean(q2)), ci(wmean(q2, W))]}
    s = np.isin(task, [0, 1, 2])
    PA = [err(A[:, s][:, :, k::2]) for k in (0, 1)]
    tot = P[:, s].sum(0)
    ceil = {}
    for m in range(9):
        d = (tot - P[m, s] + .5) / 9
        x = np.log(d / (1 - d))
        rs = [np.concatenate([(h[m] - np.zeros(s.sum()))[task[s] == t] - fit_logistic(x[task[s] == t], h[m][task[s] == t]) for t in (0, 1, 2)]) for h in PA]
        ceil[f"{TEACHERS[T(m)]}/{DOMAINS[D(m)]}"] = r4(np.corrcoef(*rs)[0, 1])
    sec["S2_split_half"] = ceil
    # cross-architecture crossover, difficulty from the nine grid students
    names = ["DeepSeek-R1-Distill-Llama-8B_eval_2e29", "openthoughts3_30k_llama3_eval_5554", "OpenThinker-7B_eval_2e29", "openthoughts3_30k_eval_2e29"]
    A4, t4, i4 = load(names + GRID, TASKS[:4])
    P4 = err(A4)
    d = (P4[4:].sum(0) + .5) / 10
    x = np.log(d / (1 - d))
    R = np.zeros((4, len(i4)))
    for t in np.unique(t4):
        for m in range(4):
            R[m, t4 == t] = P4[m, t4 == t] - fit_logistic(x[t4 == t], P4[m, t4 == t])
    W4 = item_weights(t4, B, rng)
    pr = np.array([[R[0], R[2]], [R[1], R[3]], [R[0], R[3]], [R[1], R[2]]])
    f = lambda c: (c[:, 0] + c[:, 1] - c[:, 2] - c[:, 3]) / 2
    sec["S3_cross_architecture"] = {"n_items": len(i4), "r": dict(zip(["R1-R1", "QwQ-QwQ", "R1-QwQ", "QwQ-R1"], map(r4, pair_corr(pr)[0]))),
                                    "crossover": [r4(f(pair_corr(pr))[0]), ci(f(pair_corr(pr, W4)))]}
    sec["S4_by_task"] = {}
    for k, t in enumerate(TASKS):
        s = task == k
        _, e, bs = h1(P[:, s], task[s], W[:, s])
        sec["S4_by_task"][t] = {"H1": [r4(e), ci(bs)], "H2": [r4(np.nanmean(d2[s])), ci(wmean(d2[s], W[:, s]))], "H3": [r4(np.nanmean(d3[s])), ci(wmean(d3[s], W[:, s]))]}
    sec["S4_by_teacher"] = {}
    for t in range(3):
        pl = [p for p in SAME if T(p[0]) == t]
        mi = [p for p in DIFF if t in (T(p[0]), T(p[1]))]
        _, e, bs = h1(P, task, W, pl, mi)
        q = same_wrong_items(A, pl) - same_wrong_items(A, mi)
        sec["S4_by_teacher"][TEACHERS[t]] = {"H1": [r4(e), ci(bs)], "H2": [r4(np.nanmean(q)), ci(wmean(q, W))]}

    rob = out["robustness"] = {}

    def allthree(X, tk, w, parsed_only=False):
        C_, e_, b_ = h1(err(X, parsed_only), tk, w)
        a, b = h2_items(X), h3_items(X)
        return {"n_items": X.shape[1], "H1": [r4(e_), ci(b_), "perm " + str(r4(permutation_p(C_)[0]))],
                "H2": [r4(np.nanmean(a)), ci(wmean(a, w))], "H3": [r4(np.nanmean(b)), ci(wmean(b, w))]}
    for tag, sub in [("R1_first_uploads", {1: GRID[1] + "_early", 2: GRID[2] + "_early"}),
                     ("R2_same_batch_r1", {7: "e1_code_fasttext_r1_eval_636d", 8: "e1_science_longest_r1_eval_636d"})]:
        X, tk, it = load([sub.get(m, n) for m, n in enumerate(GRID)])
        assert it == items
        rob[tag] = allthree(X, tk, W)
    keep = ~(A == -1).any((0, 2))
    rob["R3_drop_any_missing"] = allthree(A[:, keep], task[keep], W[:, keep])
    one = np.full_like(A, -2)
    one[:, :, 0] = A[:, :, 0]
    rob["R4_one_repeat"] = allthree(one, task, W)
    keep = (A >= 0).any(2).all(0)
    rob["R5_parsed_only"] = allthree(A[:, keep], task[keep], W[:, keep], True)
    (HERE.parent / "results" / "study2_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "pairs_r"}, indent=1))


if __name__ == "__main__":
    main()
