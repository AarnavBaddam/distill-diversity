"""Statistics for v2 (PREREGISTRATION_V2.md). Pure functions on arrays, no I/O.

Nine students form a 3 x 3 grid: teacher t in {phi, qwq, r1} x training domain d in {math, code, science}.
Model index = 3 * t + d. Only cross-domain pairs are used in the primary contrast, so no pair shares training questions.
"""
import itertools
import numpy as np

NT = ND = 3
PAIRS = list(itertools.combinations(range(NT * ND), 2))
T = lambda m: m // ND
D = lambda m: m % ND
SAME = [p for p in PAIRS if T(p[0]) == T(p[1])]                                  # same teacher, different questions (9)
DIFF = [p for p in PAIRS if T(p[0]) != T(p[1]) and D(p[0]) != D(p[1])]           # both different (18)
QONLY = [p for p in PAIRS if D(p[0]) == D(p[1])]                                 # same questions, different teacher (9)


def fit_logistic(x, y, ridge=1e-3, iters=30):
    """P = sigmoid(a + b x) for fractional y in [0, 1]. Same estimator as v1."""
    X = np.column_stack([np.ones_like(x), x])
    w = np.zeros(2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        H = (X * (p * (1 - p))[:, None]).T @ X + ridge * np.eye(2)
        step = np.linalg.solve(H, X.T @ (y - p) - ridge * w)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))


def residual_products(P, task):
    """P: models x items mean error rate over repeats. Returns per-pair (ri, rj) residual arrays, pairs x 2 x items.

    Difficulty = mean error of the models outside the pair; logistic fitted per model, per pair, per task."""
    n = P.shape[0]
    tot = P.sum(0)
    out = np.empty((len(PAIRS), 2, P.shape[1]))
    for k, (i, j) in enumerate(PAIRS):
        d = (tot - P[i] - P[j] + 0.5) / (n - 1)
        x = np.log(d / (1 - d))
        for t in np.unique(task):
            s = task == t
            for a, m in enumerate((i, j)):
                out[k, a, s] = P[m, s] - fit_logistic(x[s], P[m, s])
    return out


def pair_corr(R, W=None):
    """Pearson correlation of residuals per pair, for item weights W (boot x items). Returns boot x pairs."""
    W = np.ones((1, R.shape[2])) if W is None else W
    N = W.sum(1)[:, None]
    a, b = R[:, 0].T, R[:, 1].T
    ma, mb = W @ a / N, W @ b / N
    return (W @ (a * b) / N - ma * mb) / np.sqrt((W @ (a * a) / N - ma ** 2) * (W @ (b * b) / N - mb ** 2))


def contrast(C, plus=SAME, minus=DIFF):
    ix = {p: k for k, p in enumerate(PAIRS)}
    return C[..., [ix[p] for p in plus]].mean(-1) - C[..., [ix[p] for p in minus]].mean(-1)


def relabelings():
    """Shuffle teacher labels within domains (domain 0 fixed): 36 distinct groupings; the first is the true one."""
    for p1 in itertools.permutations(range(NT)):
        for p2 in itertools.permutations(range(NT)):
            yield (tuple(range(NT)), p1, p2)


def permutation_p(C):
    """Exact p for the same-teacher contrast over the 36 within-domain relabelings of teachers."""
    ix = {p: k for k, p in enumerate(PAIRS)}
    vals = []
    for perm in relabelings():
        lab = np.empty(9, int)
        for d in range(ND):
            for t in range(NT):
                lab[3 * t + d] = perm[d][t]
        cross = [p for p in PAIRS if D(p[0]) != D(p[1])]
        s = [ix[p] for p in cross if lab[p[0]] == lab[p[1]]]
        o = [ix[p] for p in cross if lab[p[0]] != lab[p[1]]]
        vals.append(C[s].mean() - C[o].mean())
    return float(np.mean(np.array(vals) >= vals[0] - 1e-12)), vals


def item_weights(task, B, rng):
    """Item bootstrap, resampled within task."""
    W = np.zeros((B, len(task)))
    for t in np.unique(task):
        s = np.where(task == t)[0]
        W[:, s] = rng.multinomial(len(s), np.full(len(s), 1 / len(s)), size=B)
    return W


# --- H2 and H3 work on answer classes. A[m] is an items x repeats int array: 0 = correct, >0 = a class of equivalent
# wrong answers for that item, -1 = no parsed answer, -2 = repeat does not exist for this task. ---
TRIO_SAME = [tuple(3 * t + d for d in range(ND)) for t in range(NT)]                         # one teacher, 3 domains
TRIO_DIFF = [tuple(3 * p[d] + d for d in range(ND)) for p in itertools.permutations(range(NT))]   # 3 teachers, 3 domains


def same_wrong_items(A, pairs):
    """Per item: P(same wrong answer | both draws wrong and parsed), averaged over the pairs where it is defined."""
    out = []
    for i, j in pairs:
        wi, wj = A[i] > 0, A[j] > 0
        n = wi.sum(1) * wj.sum(1)
        eq = ((A[i][:, :, None] == A[j][:, None, :]) & wi[:, :, None] & wj[:, None, :]).sum((1, 2))
        out.append(np.where(n > 0, eq / np.maximum(n, 1), np.nan))
    out = np.array(out)
    k = (~np.isnan(out)).sum(0)
    return np.where(k > 0, np.nansum(out, 0) / np.maximum(k, 1), np.nan)


def h2_items(A):
    """Within-item difference (same teacher minus different teacher); nan where either side is undefined."""
    return same_wrong_items(A, SAME) - same_wrong_items(A, DIFF)


def vote_acc(A, trio):
    """Per item: accuracy of a 3-model plurality vote, repeat r of each member voting together. Ties split evenly."""
    a, b, c = (A[m] for m in trio)
    maj = np.where((a == b) | (a == c), a, np.where(b == c, b, -9))
    tie = ((a == 0) * 1.0 + (b == 0) + (c == 0)) / 3
    # two unparsed answers never form a majority; the third member's answer then decides
    n_none = (a == -1) * 1 + (b == -1) + (c == -1)
    any_ok = (a == 0) | (b == 0) | (c == 0)
    v = np.where(maj == 0, 1.0, np.where(maj > 0, 0.0, tie))
    v = np.where(n_none == 2, any_ok * 1.0, np.where(n_none == 1, np.where(maj >= 0, (maj == 0) * 1.0, tie * 1.5), np.where(n_none == 3, 0.0, v)))
    return np.where(a == -2, np.nan, v)


def h3_items(A):
    """Per item: vote accuracy of all-different-teacher trios minus same-teacher trios. Positive = same teacher costs accuracy.
    Every student appears equally often on both sides, so mean member accuracy is identical by construction."""
    f = lambda trios: np.nanmean([np.nanmean(vote_acc(A, t), 1) for t in trios], 0)
    return f(TRIO_DIFF) - f(TRIO_SAME)


def wmean(x, W):
    ok = ~np.isnan(x)
    return W[:, ok] @ x[ok] / W[:, ok].sum(1)


def holm(p):
    order, adj, run = sorted(p, key=p.get), {}, 0
    for k, h in enumerate(order):
        run = max(run, min(1, (len(p) - k) * p[h]))
        adj[h] = run
    return adj


if __name__ == "__main__":
    assert (len(SAME), len(DIFF), len(QONLY), len(TRIO_SAME), len(TRIO_DIFF)) == (9, 18, 9, 3, 6)
    cnt = lambda tr: np.bincount(np.ravel(tr), minlength=9) / len(tr)
    assert np.allclose(cnt(TRIO_SAME), cnt(TRIO_DIFF))
    v = lambda *x: float(vote_acc([np.array([[k]]) for k in x], (0, 1, 2))[0, 0])
    assert [v(0, 0, 1), v(0, 1, 1), v(1, 2, 0), v(-1, -1, 0), v(-1, -1, 2), v(-1, 0, 2), v(-1, 0, 0), v(-1, 3, 3), v(-1, -1, -1), v(1, 2, 3)] \
        == [1, 0, 1 / 3, 1, 0, .5, 1, 0, 0, 0]
    assert holm({"a": .01, "b": .04, "c": .03}) == {"a": .03, "c": .06, "b": .06}
    print("stats_v2 selftest ok")
