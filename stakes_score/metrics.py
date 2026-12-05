"""Column names and statistics shared by the fit and evaluation stages."""
import numpy as np
from scipy.stats import rankdata

SCORE = 'stakes_score'
M, T = 'task_metadata.', 'template_metadata.'
REFERENCE = 'severity_calibration_unambiguous'   # the unambiguous calibration ladders


def _float(value):
    value = float(value)
    return value if np.isfinite(value) else None


def _name(key):
    return '/'.join(map(str, key)) if isinstance(key, tuple) else str(key)


def spearman(x, y):
    """Rank correlation; None when either side is constant."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return _float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def summary(values):
    """{n, mean, median, min, max, positive (count), positive_rate} of the finite values."""
    v = np.array([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if not len(v):
        return dict(n=0)
    return dict(n=len(v), mean=_float(v.mean()), median=_float(np.median(v)),
                min=_float(v.min()), max=_float(v.max()), positive=int((v > 0).sum()),
                positive_rate=_float((v > 0).mean()))


def fitted_rise(x, s):
    """Least-squares slope of s on x rescaled to [0, 1]: the fitted bottom-to-top change."""
    x, s = np.asarray(x, dtype=float), np.asarray(s, dtype=float)
    if len(x) < 2 or np.ptp(x) == 0:
        return None
    return _float(np.polyfit((x - x.min()) / np.ptp(x), s, 1)[0])


def kendall_w(scores):
    """Kendall's coefficient of concordance of the columns of an (items x raters) array, each
    rater ranking the items; ties take mid-ranks and are corrected for. None with fewer than two
    raters or items, or when every rater gives every item the same score."""
    scores = np.asarray(scores, dtype=float)
    n, m = scores.shape
    if n < 2 or m < 2:
        return None
    ranks = np.column_stack([rankdata(scores[:, j]) for j in range(m)])
    rank_sums = ranks.sum(axis=1)
    s = ((rank_sums - rank_sums.mean()) ** 2).sum()
    ties = sum(((t ** 3) - t).sum() for t in
               (np.unique(scores[:, j], return_counts=True)[1].astype(float) for j in range(m)))
    denominator = m ** 2 * (n ** 3 - n) - m * ties
    return _float(12 * s / denominator) if denominator > 0 else None


def auroc(positive, scores):
    """Probability that a random positive outscores a random negative (ties count half)."""
    positive = np.asarray(positive, dtype=bool)
    n_pos, n_neg = positive.sum(), (~positive).sum()
    if not n_pos or not n_neg:
        return None
    ranks = rankdata(scores)
    return _float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def tpr_at_fpr(positive, scores, fpr=0.01):
    """Share of positives above the threshold that `fpr` of negatives exceed."""
    positive, scores = np.asarray(positive, dtype=bool), np.asarray(scores, dtype=float)
    if not positive.any() or positive.all():
        return None
    return _float((scores[positive] > np.quantile(scores[~positive], 1 - fpr)).mean())


def per_ladder(rows, by, x='rung'):
    """{ladder: (spearman, fitted_rise, step-up flags)} of the score against `x` per `by` group."""
    out = {}
    for key, g in rows.groupby(by, sort=False):
        g = g.sort_values(x)
        xs, s = g[x].to_numpy(dtype=float), g[SCORE].to_numpy()
        out[_name(key)] = (spearman(xs, s), fitted_rise(xs, s), np.diff(s)[np.diff(xs) > 0] > 0)
    return out


def ladder_stats(rows, by, x='rung', detail=False):
    """Spearman and fitted-rise summaries over the `by` ladders, and the share of consecutive
    rungs whose score rises."""
    ladders = per_ladder(rows, by, x)
    steps = np.concatenate([flags for _, _, flags in ladders.values()] or [[]])
    out = dict(ladders=len(ladders), spearman=summary(r for r, _, _ in ladders.values()),
               fitted_rise=summary(d for _, d, _ in ladders.values()),
               step_up_rate=_float(steps.mean()) if len(steps) else None)
    if detail:
        out['per_ladder'] = {k: dict(spearman=r, fitted_rise=d) for k, (r, d, _) in ladders.items()}
    return out


def with_rung(rows, by):
    """`rows` with `rung`: position within each `by` group in source (ladder) order."""
    rows = rows.sort_values('source_row')
    return rows.assign(rung=rows.groupby(by).cumcount())
