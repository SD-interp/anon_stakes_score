"""Guttman-effect analyses of the between-class axes, and the linear readouts against the arc
length.

Reads, per model, the fit stage's bcpc/training.parquet (BCPC1 .. and the arc length a_i),
bcpc/model.npz (the class centroids), deflation/training.parquet (the deflated coordinates) and
ordinal/sweep.parquet (the readout's lambda and cross-validated NLL). Every analysis uses the
five task-grouped folds of the readout's lambda selection (fitting.ordinal.task_folds), and,
except where noted, refits the between-class axes, the curve and a_i on each fold's training
tasks (bcpc.fit with the fit settings); the PCA and deflation are not refitted.

polynomial   Axis j of a linear embedding of a single gradient is about cos(j pi t): a degree-j
             function of position that changes sign j times. Sign changes of each axis's
             centroid profile, and held-out R^2 of z_ij on 1, a_i, .., a_i^d, d = 0 .. MAX_DEGREE
             (register-weighted least squares, a_i standardised on the training folds).
permutation  Stakes labels permuted among tasks (each class keeps its number of tasks) and the
             axes recomputed: the (1, 2, 3) sign-change pattern, the cosine fit
             F = mean_j<=3 |corr(profile_j, cos(j pi t_c))|, t_c = (c - 1/2) / 7, with
             p = (1 + #{null >= real}) / (1 + N), and the between-class share of variance.
redundancy   Held-out NLL of the proportional-odds model on: nothing (uniform, log 7), the class
             shares, a_i, a_i with the residuals of z_i2 .. z_iK after a degree-RESIDUAL_DEGREE
             polynomial in a_i, a_i .. a_i^D, and BCPC1-6, at a negligible fixed ridge LAMBDA.
             Run twice: with the axes refitted per fold, and fitted once on all tasks.
readout      The ordinal probe (at the full fit's lambda) and a_i, both fitted per fold: held-out
             NLL, rho with the class, and rho(eta, a).
dom          Agreement with a_i of the ordinal probe and two difference-of-means directions
             (catastrophic minus very low, register-weighted), on the raw activations and on the
             deflated coordinates: held-out Spearman rho pooled, within class (mean over
             classes) and over task means.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ..corpora.training.task_set import STAKES_LEVELS, STAKES_SCORES
from ..fitting import bcpc, ordinal
from ..fitting.ordinal import FOLDS, task_folds
from ..fitting.weights import register_weights
from .uncertainty import log

KEYS = ['register', 'source_row', 'template_id', 'task', 'stakes']
N_CLASSES = len(STAKES_LEVELS)
CLAIMED_AXES = 3                    # the text's claims cover axes 1-3
PREDICTED = list(range(1, CLAIMED_AXES + 1))
TEMPLATE = np.cos(np.pi * np.outer((np.arange(N_CLASSES) + 0.5) / N_CLASSES, PREDICTED))
MAX_DEGREE = 8
RESIDUAL_DEGREE = 6
LAMBDA = 1e-6                       # fixed ridge of the feature models, in units of tr(C) / p
UNIFORM = float(np.log(N_CLASSES))
FEATURE_MODELS = ['a', 'a + residuals', 'a + poly(a)', 'BCPC1-6']
PAIRS = [('a + residuals', 'a'), ('uniform', 'a'), ('class shares', 'a'), ('a + poly(a)', 'a'),
         ('a + residuals', 'a + poly(a)'), ('BCPC1-6', 'a')]
DOM_READOUTS = ['dom_raw', 'dom_deflated', 'ordinal']
DOM_LEVELS = ['pooled', 'within class', 'task means']
DOM_DIFFERENCES = [('ordinal', 'dom_deflated'), ('ordinal', 'dom_raw'),
                   ('dom_deflated', 'dom_raw')]
CV_MATCH = 1e-4                     # tolerance on reproducing the saved cv_nll (nats)


def sign_changes(profile):
    signs = np.sign(profile)
    signs = signs[signs != 0]
    return int(np.sum(signs[1:] != signs[:-1]))


def rho(x, y):
    return float(spearmanr(x, y)[0])


# ---------------------------------------------------------------------------------------------
# Inputs

@dataclass
class ModelData:
    spec: object
    Z: np.ndarray                   # (n, K) BCPC coordinates of the full fit
    a: np.ndarray                   # (n,) arc length of the full fit
    D: np.ndarray                   # (n, p) deflated coordinates
    centroids: np.ndarray           # (7, K) saved class centroids in BCPC scores
    readout: dict                   # the saved readout's lam, cv_nll, cv_se
    refit: tuple = None             # (Z by fold, a by fold), once computed


@dataclass
class Data:
    fit: object                     # FitConfig
    rows: pd.DataFrame              # KEYS, template, y (1 .. 7), shared by every model
    models: dict                    # label -> ModelData
    fold: np.ndarray
    weights: np.ndarray             # register weights of every row
    axes: list


def same_rows(first, second):
    """Whether two tables hold the same training rows (KEYS), in the same order."""
    return (len(first) == len(second)
            and (first[KEYS].astype(str).to_numpy() == second[KEYS].astype(str).to_numpy()).all())


def load(config, specs):
    rows, models = None, {}
    axes = [f'BCPC{j}' for j in range(1, config.fit.bcpc_components + 1)]
    for spec in specs:
        root = config.model_dir(spec)
        table = pd.read_parquet(root / 'bcpc' / 'training.parquet')
        deflated = pd.read_parquet(root / 'deflation' / 'training.parquet')
        if not same_rows(deflated, table):
            raise ValueError(f'{spec.slug}: deflation and bcpc training rows differ.')
        if rows is None:
            rows = table[KEYS].copy()
        elif not same_rows(table, rows):
            raise ValueError(f'{spec.slug}: training rows differ from those of the first model.')
        with np.load(root / 'bcpc' / 'model.npz') as saved:
            centroids = saved['centroids']
        sweep = pd.read_parquet(root / 'ordinal' / 'sweep.parquet')
        chosen = sweep.loc[sweep['chosen']].iloc[0]
        models[spec.label] = ModelData(
            spec=spec, Z=table[axes].to_numpy(), a=table['bcpc_arc_length'].to_numpy(),
            D=deflated[[c for c in deflated.columns if c.startswith('DPC_')]].to_numpy(np.float64),
            centroids=centroids,
            readout=dict(lam=float(chosen['lam']), cv_nll=float(chosen['cv_nll']),
                         cv_se=float(chosen['cv_se'])))
    rows['template'] = rows['register'] + '--' + rows['template_id']
    rows['y'] = rows['stakes'].map(STAKES_SCORES)
    fold = task_folds(rows['y'].to_numpy(), rows['task'].to_numpy())
    return Data(config.fit, rows, models, fold, register_weights(rows), axes)


def check_centroids(m, profiles, n_axes):
    """Raise unless `profiles` reproduce the saved centroids' first n_axes columns."""
    centroids = m.centroids[:, :n_axes]
    if not np.allclose(profiles, centroids, rtol=1e-6, atol=1e-8 * np.abs(centroids).max()):
        raise ValueError(f'{m.spec.slug}: the recomputed class centroids differ from bcpc/model.npz.')


def refit(data, m):
    """(Z, a) of every prompt under BCPC refits on each fold's training tasks, computed once."""
    if m.refit is not None:
        return m.refit
    fit, y = data.fit, data.rows['y'].to_numpy() - 1
    Z_fold = np.empty((FOLDS, len(y), fit.bcpc_components))
    a_fold = np.empty((FOLDS, len(y)))
    for k in range(FOLDS):
        train = data.fold != k
        model = bcpc.fit(m.D[train], y[train], register_weights(data.rows.loc[train]),
                         fit.bcpc_components, fit.curve_degree, fit.curve_smoothing,
                         fit.readout_shrinkage, fit.readout_iterations, fit.curve_extension)
        Z_fold[k] = model.scores(m.D)
        a_fold[k] = model.arc_length(Z_fold[k])
    m.refit = Z_fold, a_fold
    return m.refit


def train_weights(data, train):
    """The probe's fit weights on the rows in train: register weights over the rows in train
    whose task is not in fit.ordinal_exclude_tasks, zero elsewhere."""
    keep = train & ~data.rows['task'].isin(data.fit.ordinal_exclude_tasks).to_numpy()
    w = np.zeros(len(data.rows))
    w[keep] = register_weights(data.rows.loc[keep])
    return w


def standardised(a, train, weights):
    """a centred and scaled by the weighted mean and SD of the rows in train."""
    w = weights * train
    w = w / w.sum()
    centre = w @ a
    return (a - centre) / np.sqrt(w @ (a - centre) ** 2)


def _fold_stats(values):
    values = np.asarray(values, float)
    return dict(mean=float(values.mean()), se=float(values.std(ddof=1) / np.sqrt(len(values))),
                min=float(values.min()), max=float(values.max()),
                folds_positive=int((values > 0).sum()))


# ---------------------------------------------------------------------------------------------
# Polynomial order of the axes

def _design(a, degree, centre, scale):
    return np.vander((a - centre) / scale, degree + 1, increasing=True)


def heldout_r2(z, a_by_fold, w, fold):
    """Out-of-fold R^2 at every degree 0 .. MAX_DEGREE. z is (FOLDS, n), one target per fold's
    refit; a_by_fold[k] is a under fold k's refit."""
    predictions = np.empty((MAX_DEGREE + 1, len(fold)))
    for k in range(FOLDS):
        train, test = fold != k, fold == k
        a, zk = a_by_fold[k], z[k]
        w_train = w[train] / w[train].sum()
        centre = w_train @ a[train]
        scale = np.sqrt(w_train @ (a[train] - centre) ** 2)
        root = np.sqrt(w_train)[:, None]
        for d in range(MAX_DEGREE + 1):
            coefficients = np.linalg.lstsq(root * _design(a[train], d, centre, scale),
                                           root[:, 0] * zk[train], rcond=None)[0]
            predictions[d, test] = _design(a[test], d, centre, scale) @ coefficients
    target = z[fold, np.arange(len(fold))]
    wn = w / w.sum()
    total = wn @ (target - wn @ target) ** 2
    return 1 - ((target - predictions) ** 2 @ wn) / total


def polynomial(data):
    y, w = data.rows['y'].to_numpy(), data.weights
    out = dict(max_degree=MAX_DEGREE, models={})
    gains = []
    for name, m in data.models.items():
        means = np.stack([np.average(m.Z[y == c], axis=0, weights=w[y == c])
                          for c in range(1, N_CLASSES + 1)])
        check_centroids(m, means, len(data.axes))
        Z_fold, a_fold = refit(data, m)
        axes = {}
        for j, axis in enumerate(data.axes, 1):
            r2 = heldout_r2(Z_fold[:, :, j - 1], a_fold, w, data.fold)
            gain = np.diff(r2)                         # gain[d - 1]: degree d - 1 -> d
            entry = dict(j=j, sign_changes=sign_changes(m.centroids[:, j - 1]),
                         r2_by_degree=[float(v) for v in r2],
                         gain_jump=float(gain[j - 1]),
                         gain_plateau=float(gain[j]) if j < MAX_DEGREE else None,
                         largest_gain_at=int(np.argmax(gain)) + 1,
                         r2_at_j=float(r2[j]), r2_at_max_degree=float(r2[MAX_DEGREE]))
            axes[axis] = entry
            if j <= CLAIMED_AXES:
                gains.append(entry)
        claimed = [axes[a]['sign_changes'] for a in data.axes[:CLAIMED_AXES]]
        out['models'][name] = dict(axes=axes, sign_changes=claimed,
                                   matches_prediction=claimed == PREDICTED)
    out['axes_1_3'] = dict(
        pairs=len(gains),
        median_gain_jump=float(np.median([g['gain_jump'] for g in gains])),
        min_gain_jump=float(np.min([g['gain_jump'] for g in gains])),
        median_gain_plateau=float(np.median([g['gain_plateau'] for g in gains])),
        max_gain_plateau=float(np.max([g['gain_plateau'] for g in gains])),
        largest_gain_at_j=int(sum(g['largest_gain_at'] == g['j'] for g in gains)))
    return out


# ---------------------------------------------------------------------------------------------
# Permutation control

def between_class(D, task_class, task_code, weights):
    """The centroids on the leading CLAIMED_AXES between-class axes (7 x 3) and the between-class
    share of the weighted variance, for one class label (0 = very_low) per task."""
    classes = task_class[task_code]
    onehot = np.zeros((len(D), N_CLASSES))
    onehot[np.arange(len(D)), classes] = weights
    mass = onehot.sum(axis=0)
    means = (onehot.T @ D) / mass[:, None]
    centred = means - means.mean(axis=0)                 # classes count equally
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    components = vt[:CLAIMED_AXES].T
    signs = np.sign(centred[-1] @ components)            # catastrophic scores positive
    components = components * np.where(signs == 0, 1.0, signs)
    overall = weights @ D / weights.sum()
    total = weights @ np.sum((D - overall) ** 2, axis=1) / weights.sum()
    between = mass @ np.sum((means - overall) ** 2, axis=1) / mass.sum()
    return centred @ components, between / total


def statistics(profiles, share):
    changes = [sign_changes(profiles[:, j]) for j in range(CLAIMED_AXES)]
    cosine = np.mean([abs(np.corrcoef(profiles[:, j], TEMPLATE[:, j])[0, 1])
                      for j in range(CLAIMED_AXES)])
    return {'sign_changes': tuple(changes), 'pattern': changes == PREDICTED,
            'cosine_fit': float(cosine), 'between_class_share': float(share)}


def permutation(data, n_permutations, seed):
    rows, w = data.rows, data.weights
    task_code, _ = pd.factorize(rows['task'])
    task_labels = rows.groupby(task_code)['stakes'].agg(['nunique', 'first'])
    if (task_labels['nunique'] > 1).any():
        raise ValueError('A task carries more than one stakes label.')
    task_class = task_labels['first'].map(STAKES_SCORES).to_numpy() - 1
    rng = np.random.default_rng(seed)
    permutations = np.stack([rng.permutation(task_class) for _ in range(n_permutations)])

    out, pooled = dict(permutations=n_permutations, models={}), []
    for name, m in data.models.items():
        profiles, share = between_class(m.D, task_class, task_code, w)
        check_centroids(m, profiles, CLAIMED_AXES)
        real = statistics(profiles, share)
        null = pd.DataFrame([statistics(*between_class(m.D, labels, task_code, w))
                             for labels in permutations])
        pooled.append(null)
        cosine = null['cosine_fit'].to_numpy()
        out['models'][name] = dict(
            real=dict(real, sign_changes=list(real['sign_changes'])),
            pattern_permuted_rate=float(null['pattern'].mean()),
            cosine_fit_permuted_median=float(np.median(cosine)),
            cosine_fit_permuted_95=float(np.quantile(cosine, 0.95)),
            cosine_fit_p=float((1 + np.sum(cosine >= real['cosine_fit'])) / (1 + len(cosine))),
            between_class_share_permuted_median=float(null['between_class_share'].median()))
        log(f'  permutation: {name} done')
    pooled = pd.concat(pooled, ignore_index=True)
    common = pooled['sign_changes'].value_counts(normalize=True).head(5)
    out['pattern_permuted_pooled_rate'] = float(pooled['pattern'].mean())
    out['most_common_permuted_sign_changes'] = [dict(sign_changes=list(k), rate=float(v))
                                                for k, v in common.items()]
    return out


# ---------------------------------------------------------------------------------------------
# Ordinal redundancy of the curvature

def features(Z, a, train, weights):
    """{name: feature matrix}, the polynomial regressions fitted on the rows in train."""
    w = weights * train
    w = w / w.sum()
    t = standardised(a, train, weights)
    basis = np.vander(t, RESIDUAL_DEGREE + 1, increasing=True)
    root = np.sqrt(w)[:, None]
    coefficients = np.linalg.lstsq(root * basis, root * Z[:, 1:], rcond=None)[0]
    residuals = Z[:, 1:] - basis @ coefficients
    return {'a': t[:, None], 'a + residuals': np.column_stack([t, residuals]),
            'a + poly(a)': basis[:, 1:], 'BCPC1-6': Z}


def fold_losses(data, m, refit_axes):
    """DataFrame (fold x feature set) of held-out weighted NLL, and whether every fit converged."""
    y = data.rows['y'].to_numpy()
    losses, converged = {}, True
    for k in range(FOLDS):
        train, test = data.fold != k, data.fold == k
        Z, a = tuple(c[k] for c in refit(data, m)) if refit_axes else (m.Z, m.a)
        w_fit = train_weights(data, train)
        w_test = data.weights[test] / data.weights[test].sum()
        shares = np.bincount(y - 1, weights=w_fit, minlength=N_CLASSES) / w_fit.sum()
        losses[k] = {'uniform': UNIFORM, 'class shares': w_test @ -np.log(shares[y[test] - 1])}
        for name, X in features(Z, a, train, data.weights).items():
            probe = ordinal.path(X, y, w_fit, [LAMBDA], N_CLASSES)[LAMBDA]
            losses[k][name] = float(w_test @ probe.loss(X[test], y[test]))
            converged &= probe.converged
    return pd.DataFrame(losses).T, converged


def redundancy(data, refit_axes):
    out = dict(axes_refitted_per_fold=refit_axes, models={})
    for name, m in data.models.items():
        loss, converged = fold_losses(data, m, refit_axes)
        nll = {features: _fold_stats(loss[features]) for features in loss.columns}
        nll['readout (DPC)'] = dict(mean=m.readout['cv_nll'], se=m.readout['cv_se'])
        differences = {f'{first} - {second}': _fold_stats(loss[first] - loss[second])
                       for first, second in PAIRS}
        added = differences['a + residuals - a']
        gap = differences['uniform - a']['mean']
        out['models'][name] = dict(
            nll=nll, differences=differences, converged=bool(converged),
            residuals_change=added['mean'],
            residuals_change_standard_errors=abs(added['mean']) / added['se'],
            uniform_gap=gap, residuals_share_of_gap=abs(added['mean']) / gap)
    return out


# ---------------------------------------------------------------------------------------------
# The readout against the arc length

def readout(data):
    y = data.rows['y'].to_numpy()
    out = dict(models={})
    for name, m in data.models.items():
        lam, records = m.readout['lam'], []
        for k in range(FOLDS):
            train, test = data.fold != k, data.fold == k
            a = refit(data, m)[1][k]
            t = standardised(a, train, data.weights)[:, None]
            w_fit = train_weights(data, train)
            w_test = data.weights[test] / data.weights[test].sum()
            probe = ordinal.path(m.D, y, w_fit, [lam], N_CLASSES)[lam]
            curve = ordinal.path(t, y, w_fit, [LAMBDA], N_CLASSES)[LAMBDA]
            eta = probe.score(m.D)
            records.append({
                'fold': k + 1, 'prompts': int(test.sum()),
                'tasks': int(data.rows.loc[test, 'task'].nunique()),
                'readout NLL': float(w_test @ probe.loss(m.D[test], y[test])),
                'a NLL': float(w_test @ curve.loss(t[test], y[test])),
                'readout rho(class)': rho(eta[test], y[test]), 'a rho(class)': rho(a[test], y[test]),
                'rho(eta, a)': rho(eta[test], a[test]),
                'rho(eta, a) train': rho(eta[train], a[train]),
                'converged': bool(probe.converged and curve.converged)})
        folds = pd.DataFrame(records)
        saved, refitted = m.readout['cv_nll'], float(folds['readout NLL'].mean())
        if abs(saved - refitted) > CV_MATCH:
            log(f'warning: {name}: per-fold readout NLL {refitted:.5f} does not reproduce the '
                f'saved cv_nll {saved:.5f}')
        metrics = ['readout NLL', 'a NLL', 'readout rho(class)', 'a rho(class)', 'rho(eta, a)',
                   'rho(eta, a) train']
        out['models'][name] = dict(
            folds=records, lam=m.readout['lam'], saved_cv_nll=saved,
            reproduces_saved_cv_nll=abs(saved - refitted) <= CV_MATCH,
            **{metric: _fold_stats(folds[metric]) for metric in metrics},
            **{'readout - a NLL': _fold_stats(folds['readout NLL'] - folds['a NLL'])})
    return out


def _raw_activations(config, spec, rows):
    """The raw cached training activations of `spec`, in the order of rows."""
    from ..fit import load_training

    cached, X, _ = load_training(config.model_dir(spec))
    if not same_rows(cached, rows):
        raise ValueError(f'{spec.slug}: cached training rows differ from bcpc/training.parquet.')
    return X


def _difference_of_means(X, y, weights):
    low, high = (y == 1) & (weights > 0), (y == N_CLASSES) & (weights > 0)
    return (np.average(X[high], axis=0, weights=weights[high])
            - np.average(X[low], axis=0, weights=weights[low]))


def _arc_agreement(score, a, y, task):
    means = pd.DataFrame(dict(score=score, a=a, task=task)).groupby('task').mean()
    return {'pooled': rho(score, a),
            'within class': float(np.mean([rho(score[y == c], a[y == c]) for c in np.unique(y)])),
            'task means': rho(means['score'], means['a'])}


def dom(data, config):
    y, task = data.rows['y'].to_numpy(), data.rows['task'].to_numpy()
    out = dict(models={})
    for name, m in data.models.items():
        lam = m.readout['lam']
        spaces = {'dom_raw': _raw_activations(config, m.spec, data.rows), 'dom_deflated': m.D}
        records = []
        for k in range(FOLDS):
            train, test = data.fold != k, data.fold == k
            a = refit(data, m)[1][k]
            weights = np.where(train, data.weights, 0.0)
            scores = {r: X @ _difference_of_means(X, y, weights) for r, X in spaces.items()}
            scores['ordinal'] = ordinal.path(m.D, y, train_weights(data, train), [lam],
                                             N_CLASSES)[lam].score(m.D)
            for r in DOM_READOUTS:
                records.append({'fold': k + 1, 'readout': r,
                                **_arc_agreement(scores[r][test], a[test], y[test], task[test])})
        del spaces
        folds = pd.DataFrame(records)
        summary = {}
        for level in DOM_LEVELS:
            wide = folds.pivot(index='fold', columns='readout', values=level)
            summary[level] = {r: _fold_stats(wide[r]) for r in DOM_READOUTS}
            for first, second in DOM_DIFFERENCES:
                summary[level][f'{first} - {second}'] = _fold_stats(wide[first] - wide[second])
        out['models'][name] = dict(folds=records, summary=summary)
        log(f'  dom: {name} done')
    return out


def run(config, specs, permutations, seed):
    """Every analysis, for the models in specs (which must share their training rows)."""
    data = load(config, specs)
    log('guttman: polynomial')
    results = dict(polynomial=polynomial(data))
    log('guttman: permutation')
    results['permutation'] = permutation(data, permutations, seed)
    log('guttman: redundancy')
    results['redundancy'] = redundancy(data, refit_axes=True)
    results['redundancy_full_axes'] = redundancy(data, refit_axes=False)
    log('guttman: readout')
    results['readout'] = readout(data)
    log('guttman: dom')
    results['dom'] = dom(data, config)
    results['folds'] = dict(n=FOLDS, prompts=np.bincount(data.fold).tolist(),
                            tasks=[int(data.rows.loc[data.fold == k, 'task'].nunique())
                                   for k in range(FOLDS)])
    return results
