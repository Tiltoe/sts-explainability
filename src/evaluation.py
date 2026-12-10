"""Score metrics, significance tests and breakdowns.

Everything here works from saved predictions (``results/predictions/*.csv``),
so every table of the report can be recomputed on CPU without model weights.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

from src.preprocessing import score_bin


def pearson(y: Sequence[float], p: Sequence[float]) -> float:
    """Pearson correlation (NaN-safe: returns 0 for constant input)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    if y.std() == 0 or p.std() == 0:
        return 0.0
    return float(stats.pearsonr(y, p)[0])


def spearman(y: Sequence[float], p: Sequence[float]) -> float:
    """Spearman rank correlation (0 for constant input)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    if y.std() == 0 or p.std() == 0:
        return 0.0
    return float(stats.spearmanr(y, p)[0])


def mse(y: Sequence[float], p: Sequence[float]) -> float:
    """Mean squared error."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean((y - p) ** 2))


def score_metrics(y: Sequence[float], p: Sequence[float]) -> dict[str, float]:
    """Pearson, Spearman (x100) and MSE of a prediction vector."""
    return {"pearson": 100 * pearson(y, p), "spearman": 100 * spearman(y, p), "mse": mse(y, p), "n": len(y)}


def paws_metrics(label: Sequence[int], p: Sequence[float]) -> dict[str, float]:
    """PAWS stress-test metrics: ROC-AUC, accuracy at 2.5 and mean scores per class."""
    label, p = np.asarray(label, int), np.asarray(p, float)
    return {
        "auc": 100 * float(roc_auc_score(label, p)),
        "acc@2.5": 100 * float(np.mean((p >= 2.5) == (label == 1))),
        "mean_pos": float(p[label == 1].mean()),
        "mean_neg": float(p[label == 0].mean()),
        "n": len(label),
    }


def mean_std(values: Sequence[float]) -> tuple[float, float]:
    """Mean and sample standard deviation (``ddof=1``; 0 for one value)."""
    v = np.asarray(values, float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def paired_bootstrap(
    y: Sequence[float],
    pa: Sequence[float],
    pb: Sequence[float],
    metric: Callable[[np.ndarray, np.ndarray], float] = spearman,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Paired bootstrap of ``metric(A) - metric(B)`` over test examples.

    The same resampled indices are used for both systems, which accounts for
    the correlation between their errors.

    Returns:
        Dict with the observed difference, its 95 % percentile CI, the CI of
        each system and a two-sided bootstrap p-value.
    """
    y, pa, pb = (np.asarray(a, float) for a in (y, pa, pb))
    rng = np.random.default_rng(seed)
    n = len(y)
    ma, mb, diffs = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        ma[i], mb[i] = metric(y[idx], pa[idx]), metric(y[idx], pb[idx])
        diffs[i] = ma[i] - mb[i]
    obs = metric(y, pa) - metric(y, pb)
    p = 2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))
    return {
        "diff": 100 * obs,
        "diff_lo": 100 * float(np.percentile(diffs, 2.5)),
        "diff_hi": 100 * float(np.percentile(diffs, 97.5)),
        "a_lo": 100 * float(np.percentile(ma, 2.5)),
        "a_hi": 100 * float(np.percentile(ma, 97.5)),
        "b_lo": 100 * float(np.percentile(mb, 2.5)),
        "b_hi": 100 * float(np.percentile(mb, 97.5)),
        "p_value": float(min(1.0, p)),
    }


def williams_test(r12: float, r13: float, r23: float, n: int) -> tuple[float, float]:
    """Williams' t-test for two dependent correlations sharing one variable.

    Tests ``H0: rho(gold, A) = rho(gold, B)`` where ``r12 = corr(gold, A)``,
    ``r13 = corr(gold, B)`` and ``r23 = corr(A, B)`` (Williams, 1959; the form
    recommended by Steiger, 1980, and used in MT evaluation by Graham &
    Baldwin, 2014).

    Returns:
        ``(t, two-sided p-value)`` with ``n - 3`` degrees of freedom.
    """
    det = 1 - r12**2 - r13**2 - r23**2 + 2 * r12 * r13 * r23
    rbar = (r12 + r13) / 2
    denom = 2 * ((n - 1) / (n - 3)) * det + rbar**2 * (1 - r23) ** 3
    if denom <= 0:
        return 0.0, 1.0
    t = (r12 - r13) * math.sqrt((n - 1) * (1 + r23)) / math.sqrt(denom)
    p = 2 * stats.t.sf(abs(t), df=n - 3)
    return float(t), float(p)


def compare_systems(
    y: Sequence[float], pa: Sequence[float], pb: Sequence[float], n_boot: int = 2000, seed: int = 0
) -> dict[str, float]:
    """Bootstrap on Spearman + Williams test on Pearson and on Spearman (ranks)."""
    y, pa, pb = (np.asarray(a, float) for a in (y, pa, pb))
    res = paired_bootstrap(y, pa, pb, spearman, n_boot, seed)
    n = len(y)
    t_p, p_p = williams_test(pearson(y, pa), pearson(y, pb), pearson(pa, pb), n)
    ry, ra, rb = (stats.rankdata(v) for v in (y, pa, pb))
    t_s, p_s = williams_test(pearson(ry, ra), pearson(ry, rb), pearson(ra, rb), n)
    res.update(
        {"williams_t_pearson": t_p, "williams_p_pearson": p_p, "williams_t_spearman": t_s, "williams_p_spearman": p_s}
    )
    return res


def breakdown(df: pd.DataFrame, pred_col: str = "pred", by: str = "genre") -> pd.DataFrame:
    """Per-group Pearson / Spearman / MSE / mean signed error.

    Args:
        df: Frame with ``score`` and ``pred_col`` (and ``genre`` if ``by='genre'``).
        pred_col: Prediction column.
        by: ``"genre"`` or ``"bin"`` (gold-score range).

    Returns:
        One row per group.
    """
    d = df.copy()
    if by == "bin":
        d["bin"] = d["score"].map(score_bin)
    rows = []
    for g, part in d.groupby(by):
        m = score_metrics(part["score"], part[pred_col])
        m["bias"] = float((part[pred_col] - part["score"]).mean())
        m["mae"] = float((part[pred_col] - part["score"]).abs().mean())
        m[by] = g
        rows.append(m)
    return pd.DataFrame(rows).set_index(by)


# ---------------------------------------------------------------------------
# Explanation metrics
# ---------------------------------------------------------------------------


def token_f1(gold: Sequence[int], pred: Sequence[int]) -> float:
    """Token-level F1 between two binary rationale masks (1 if both empty)."""
    g, p = np.asarray(gold, int), np.asarray(pred, int)
    tp = int(((g == 1) & (p == 1)).sum())
    if g.sum() == 0 and p.sum() == 0:
        return 1.0
    if tp == 0:
        return 0.0
    prec, rec = tp / p.sum(), tp / g.sum()
    return float(2 * prec * rec / (prec + rec))


def auprc(gold: Sequence[int], scores: Sequence[float]) -> float:
    """Area under the precision-recall curve of continuous token scores.

    Returns NaN when the gold mask has no positive token (undefined AUPRC).
    """
    g = np.asarray(gold, int)
    if g.sum() == 0 or g.sum() == len(g):
        return float("nan")
    return float(average_precision_score(g, np.asarray(scores, float)))


def top_k_mask(scores: Sequence[float], k: int) -> np.ndarray:
    """Binary mask selecting the ``k`` highest-scoring tokens (stable order)."""
    s = np.asarray(scores, float)
    mask = np.zeros(len(s), int)
    if k > 0:
        mask[np.argsort(-s, kind="stable")[:k]] = 1
    return mask


def area_under_curve(values: Sequence[float]) -> float:
    """Normalised trapezoidal area of a curve sampled on a uniform [0, 1] grid."""
    v = np.asarray(values, float)
    if len(v) < 2:
        return float(v[0]) if len(v) else 0.0
    return float(np.sum((v[1:] + v[:-1]) / 2) / (len(v) - 1))
