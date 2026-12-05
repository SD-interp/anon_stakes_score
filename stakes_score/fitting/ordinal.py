"""L2-regularised proportional-odds (cumulative-logit) regression of the stakes class.

P(y <= k) = sigmoid(theta_k - eta), eta = x @ coef + intercept, classes 1 .. K. `path` minimises
-sum_i w_i log P(y_i) + lambda * tr(C) / p * |coef|^2 / 2, C the weighted covariance of the
fitted rows, with L-BFGS in the eigenbasis of C. Null directions of C (those removed by
deflation) are dropped. The thresholds stay ordered because the fit uses theta_1 and the logs of
their gaps.

`select` chooses lambda by cross-validation grouped by task and stratified by class (`task_folds`):
lowest held-out weighted negative log-likelihood, first over COARSE_GRID, then over REFINE_STEPS
around the coarse minimum.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit, logit
from sklearn.model_selection import StratifiedGroupKFold

FOLDS, SEED = 5, 0
COARSE_GRID = 10.0 ** np.arange(-6, 3.01, 1.0)      # lambda in units of tr(C) / p
REFINE_STEPS = 10.0 ** np.arange(-1, 1.01, 0.25)    # times the coarse minimum


@dataclass
class Ordinal:
    coef: np.ndarray            # (p,)
    intercept: float
    thresholds: np.ndarray      # (K - 1,) theta_1 < ... < theta_{K-1}
    converged: bool = True

    def score(self, X):
        """The logit eta: the stakes score."""
        return self.intercept + X @ self.coef

    def probabilities(self, X):
        below = expit(self.thresholds - self.score(X)[:, None])     # P(y <= k), k = 1 ... K-1
        n = len(below)
        return np.diff(np.column_stack([np.zeros(n), below, np.ones(n)]), axis=1)

    def expected(self, X):
        """E[y] on the 1 .. K scale."""
        return self.probabilities(X) @ np.arange(1, len(self.thresholds) + 2)

    def modal(self, X):
        return self.probabilities(X).argmax(axis=1) + 1

    def loss(self, X, y):
        """Per-row negative log-likelihood of the classes y in 1 .. K."""
        p = self.probabilities(X)[np.arange(len(X)), np.asarray(y, int) - 1]
        return -np.log(np.maximum(p, 1e-300))


def _eigenbasis(X, w):
    """Fitted rows, their normalised weights, weighted mean, centred rows and the retained
    eigenpairs of their weighted covariance."""
    fitted = w > 0
    w, X = w[fitted] / w[fitted].sum(), X[fitted]
    mean = w @ X
    centred = X - mean
    evals, Q = np.linalg.eigh((centred * w[:, None]).T @ centred)
    keep = evals > 1e-10 * evals.max()
    return fitted, w, mean, centred, evals[keep], Q[:, keep]


def _thresholds(gaps):
    return np.cumsum(np.r_[gaps[0], np.exp(gaps[1:])])


def path(X, y, weights, grid, n_classes):
    """{lambda: Ordinal} fitted on the rows with positive weight, for every lambda in `grid`.

    Runs from the largest lambda down, each fit warm-started from the last. lambda is in units
    of tr(C) / p.
    """
    fitted, w, mean, centred, evals, Q = _eigenbasis(X, np.asarray(weights, np.float64))
    y = np.asarray(y)[fitted].astype(int)
    K, r = n_classes, len(evals)
    unit = evals.sum() / X.shape[1]
    XQ = centred @ Q
    top, bottom = y == K, y == 1
    upper_index, lower_index = np.minimum(y - 1, K - 2), np.maximum(y - 2, 0)

    theta = logit(np.cumsum(np.bincount(y - 1, weights=w, minlength=K))[:-1])   # start: no slope
    gaps = np.r_[theta[0], np.log(np.diff(theta))]
    v = np.zeros(r)                                   # coef in the eigenbasis
    out = {}
    for lam in sorted(grid, reverse=True):
        d = np.sqrt(evals + lam * unit)               # u = d * v conditions the problem
        Z = XQ / d

        def objective(params):
            u, gaps = params[:r], params[r:]
            theta = _thresholds(gaps)
            eta = Z @ u
            upper = np.where(top, np.inf, theta[upper_index] - eta)
            lower = np.where(bottom, -np.inf, theta[lower_index] - eta)
            gap = upper - lower
            log_p = log_expit(upper) + log_expit(-lower) + np.log1p(-np.exp(-gap))
            inverse = 1 / np.expm1(gap)
            d_upper = expit(-upper) + inverse         # d log p / d upper
            d_lower = -expit(lower) - inverse         # d log p / d lower
            value = -w @ log_p + 0.5 * lam * unit * np.sum((u / d) ** 2)
            grad_u = Z.T @ (w * (d_upper + d_lower)) + lam * unit * u / d ** 2
            grad_theta = -(np.bincount(upper_index[~top], (w * d_upper)[~top], K - 1)
                           + np.bincount(lower_index[~bottom], (w * d_lower)[~bottom], K - 1))
            tail = np.cumsum(grad_theta[::-1])[::-1]
            return value, np.r_[grad_u, tail[0], np.exp(gaps[1:]) * tail[1:]]

        result = minimize(objective, np.r_[v * d, gaps], jac=True, method='L-BFGS-B',
                          options=dict(maxiter=10_000, ftol=1e-12, gtol=1e-8))
        v, gaps = result.x[:r] / d, result.x[r:]
        coef = Q @ v
        out[lam] = Ordinal(coef, float(-mean @ coef), _thresholds(gaps), bool(result.success))
    return out


def task_folds(y, tasks, n_folds=FOLDS, seed=SEED):
    """Fold index of every row: folds grouped by task and stratified by class."""
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.empty(len(y), int)
    for k, (_, test) in enumerate(splitter.split(np.zeros(len(y)), y, groups=tasks)):
        fold[test] = k
    return fold


def cross_validate(X, y, fold, train_weights, test_weights, grid, n_classes):
    """Held-out weighted NLL (folds x grid) and whether every fold's fit converged (grid).

    `train_weights(mask)` gives the fit weights of the rows in `mask` (zero elsewhere);
    `test_weights` weighs the held-out rows' losses.
    """
    n_folds = int(fold.max()) + 1
    loss, converged = np.empty((n_folds, len(grid))), np.ones(len(grid), bool)
    for k in range(n_folds):
        test = fold == k
        fits = path(X, y, train_weights(~test), grid, n_classes)
        w = test_weights[test] / test_weights[test].sum()
        for j, lam in enumerate(grid):
            loss[k, j] = w @ fits[lam].loss(X[test], y[test])
            converged[j] &= fits[lam].converged
    return loss, converged


def select(X, y, fold, train_weights, test_weights, n_classes):
    """(one record per lambda tried, {lambda: full-data fit}, chosen lambda).

    Each record holds lam, stage ('coarse' or 'refine'), cv_nll and cv_se (mean and standard
    error over folds of the held-out NLL), coef_norm and converged (every fold's fit and the
    full-data fit). Arguments as in `cross_validate`.
    """
    full_weights = train_weights(np.ones(len(y), bool))
    records, fits = [], {}

    def run(grid, stage):
        loss, cv_converged = cross_validate(X, y, fold, train_weights, test_weights, grid,
                                            n_classes)
        full = path(X, y, full_weights, grid, n_classes)
        for j, lam in enumerate(grid):
            records.append(dict(lam=float(lam), stage=stage, cv_nll=loss[:, j].mean(),
                                cv_se=loss[:, j].std(ddof=1) / np.sqrt(len(loss)),
                                coef_norm=float(np.linalg.norm(full[lam].coef)),
                                converged=bool(cv_converged[j] and full[lam].converged)))
            fits[float(lam)] = full[lam]

    run(COARSE_GRID, 'coarse')
    coarse_best = min(records, key=lambda r: r['cv_nll'])['lam']
    run([lam for lam in coarse_best * REFINE_STEPS
         if not np.isclose(COARSE_GRID, lam, rtol=1e-9).any()], 'refine')
    return records, fits, min(records, key=lambda r: r['cv_nll'])['lam']
