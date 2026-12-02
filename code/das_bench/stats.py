from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


def cluster_bootstrap_ci(y_true: np.ndarray, proba: np.ndarray,
                         groups: Sequence[str], score_fn: Callable,
                         n_boot: int = 1000, alpha: float = 0.05,
                         seed: int = 0) -> Dict[str, float]:
    y = np.asarray(y_true)
    p = np.asarray(proba)
    g = np.asarray(groups).astype(str)
    uniq = np.unique(g)
    idx_by_group = {u: np.where(g == u)[0] for u in uniq}
    rng = np.random.default_rng(seed)

    point = float(score_fn(y, p))
    boots: List[float] = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_group[u] for u in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        try:
            boots.append(float(score_fn(y[idx], p[idx])))
        except Exception:
            continue
    if not boots:
        return dict(point=point, lo=np.nan, hi=np.nan, n_boot=0)
    b = np.asarray(boots)
    return dict(point=point,
                lo=float(np.percentile(b, 100 * alpha / 2)),
                hi=float(np.percentile(b, 100 * (1 - alpha / 2))),
                se=float(b.std(ddof=1)), n_boot=len(b))


def paired_group_bootstrap(y_true: np.ndarray, proba_a: np.ndarray,
                           proba_b: np.ndarray, groups: Sequence[str],
                           score_fn: Callable, n_boot: int = 1000,
                           seed: int = 0) -> Dict[str, float]:
    y = np.asarray(y_true)
    pa, pb = np.asarray(proba_a), np.asarray(proba_b)
    g = np.asarray(groups).astype(str)
    uniq = np.unique(g)
    idx_by_group = {u: np.where(g == u)[0] for u in uniq}
    rng = np.random.default_rng(seed)

    point = float(score_fn(y, pa)) - float(score_fn(y, pb))
    diffs: List[float] = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_group[u] for u in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        try:
            diffs.append(float(score_fn(y[idx], pa[idx])) - float(score_fn(y[idx], pb[idx])))
        except Exception:
            continue
    if not diffs:
        return dict(diff=point, lo=np.nan, hi=np.nan, p_value=np.nan, n_boot=0)
    d = np.asarray(diffs)
    p_two = 2.0 * min((d <= 0).mean(), (d >= 0).mean())
    return dict(diff=point, lo=float(np.percentile(d, 2.5)),
                hi=float(np.percentile(d, 97.5)),
                p_value=float(min(1.0, p_two)), n_boot=len(d))


def holm_correction(p_values: Sequence[float], alpha: float = 0.05) -> Dict[str, np.ndarray]:
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n, dtype=float)
    running = 0.0
    for rank, i in enumerate(order):
        val = (n - rank) * p[i]
        running = max(running, val)
        adj[i] = min(1.0, running)
    return dict(p_adjusted=adj, reject=adj < alpha)


def rank_agreement(scores_a: Dict[str, float], scores_b: Dict[str, float],
                   top_k: int = 3) -> Dict[str, float]:
    from scipy.stats import spearmanr, kendalltau
    keys = sorted(set(scores_a) & set(scores_b))
    if len(keys) < 3:
        return dict(spearman=np.nan, kendall=np.nan, top_k_overlap=np.nan, n=len(keys))
    a = np.array([scores_a[k] for k in keys])
    b = np.array([scores_b[k] for k in keys])
    rho, _ = spearmanr(a, b)
    tau, _ = kendalltau(a, b)
    ta = set(sorted(keys, key=lambda k: -scores_a[k])[:top_k])
    tb = set(sorted(keys, key=lambda k: -scores_b[k])[:top_k])
    return dict(spearman=float(rho), kendall=float(tau),
                top_k_overlap=len(ta & tb) / float(top_k), n=len(keys))


def split_sensitivity(scores_by_ratio: Dict[str, float]) -> float:
    v = np.asarray([s for s in scores_by_ratio.values() if np.isfinite(s)])
    return float(v.max() - v.min()) if len(v) else float("nan")


def rank_variance(ranks: Sequence[float]) -> float:
    r = np.asarray([x for x in ranks if np.isfinite(x)], dtype=float)
    return float(r.var(ddof=0)) if len(r) else float("nan")


def standardized_effect(scores: Sequence[float], baseline: Sequence[float]) -> float:
    a = np.asarray(scores, dtype=float)
    b = np.asarray(baseline, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 2:
        return float("nan")
    d = a[m] - b[m]
    return float(d.mean() / (d.std(ddof=1) + 1e-12))


def mixed_effects(df: "object", score: str = "test_primary",
                  fixed: str = "pipeline", group: str = "dataset") -> Optional["object"]:
    try:
        import statsmodels.formula.api as smf
    except Exception:
        return None
    d = df[[score, fixed, group]].dropna().copy()
    if d[fixed].nunique() < 2 or d[group].nunique() < 2 or len(d) < 20:
        return None
    d = d.rename(columns={score: "y", fixed: "x", group: "g"})
    try:
        return smf.mixedlm("y ~ C(x)", d, groups=d["g"]).fit(reml=False)
    except Exception:
        return None


def summarize_ci(rows: List[Dict], key: str = "point") -> str:
    out = []
    for r in rows:
        out.append("%.3f [%.3f, %.3f]" % (r.get(key, np.nan), r.get("lo", np.nan),
                                          r.get("hi", np.nan)))
    return "; ".join(out)


def format_ci(d: Dict[str, float], digits: int = 3) -> str:
    f = "%%.%df [%%.%df, %%.%df]" % (digits, digits, digits)
    return f % (d.get("point", np.nan), d.get("lo", np.nan), d.get("hi", np.nan))
