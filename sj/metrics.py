"""Ranking metrics: resolvable-pair accuracy (primary), Kendall tau-b, top-1 regret."""
import itertools
import numpy as np
from scipy.stats import kendalltau, norm


def resolvable(p1, p2, n1, n2, alpha=0.05):
    """Two-proportion z-test: are two true success rates different at level alpha?"""
    pp = (p1 * n1 + p2 * n2) / (n1 + n2)
    se = np.sqrt(max(pp * (1 - pp) * (1 / n1 + 1 / n2), 1e-12))
    return 2 * (1 - norm.cdf(abs(p1 - p2) / se)) < alpha


def rpa(true, pred, n_true, ids):
    """Share of resolvable pairs ranked in the right order. Ties in pred count half."""
    good, tot = 0.0, 0
    for a, b in itertools.combinations(ids, 2):
        if not resolvable(true[a], true[b], n_true[a], n_true[b]):
            continue
        tot += 1
        d = (pred[a] - pred[b]) * (true[a] - true[b])
        good += 1.0 if d > 0 else (0.5 if pred[a] == pred[b] else 0.0)
    return (good / tot if tot else float("nan")), tot


def tau(true, pred, ids):
    if len(ids) < 3:
        return float("nan")
    return float(kendalltau([true[i] for i in ids], [pred[i] for i in ids], variant="b").statistic)


def regret(true, pred, ids):
    best = max(true[i] for i in ids)
    pick = max(ids, key=lambda i: pred[i])
    return best - true[pick]


def bootstrap_ci(x, n=2000, seed=0):
    x = np.asarray([v for v in x if not np.isnan(v)])
    if len(x) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
