"""Stage 2: fit the ordinal stakes readout from each model's cached activations.

Reads `<output_dir>/<model>/activations/{training,inference}/*.pt` and writes, per model:
    pca/        model.npz (mean, components; total_variance and component_variance, the weighted
                variance of the training activations and of each component's scores);
                training.parquet, inference/<corpus>.parquet (PC_*)
    deflation/  model.npz (filters, patterns, ratios); training.parquet,
                inference/<corpus>.parquet (DPC_*)
    bcpc/       model.npz (BCPC, curve, readout); training.parquet (BCPC*, bcpc_arc_length):
                a diagnostic of the class geometry, not part of the readout
    ordinal/    the readout: the L2-regularised proportional-odds probe of the stakes class on
                the deflated coordinates (fitting.ordinal), whose logit eta is the score
        model.npz       coef, intercept, thresholds (DPC space); weight, bias (eta = x @ weight +
                        bias on raw activations x); stakes_weight, stakes_bias (stakes_score =
                        x @ stakes_weight + stakes_bias); scale_low, scale_high (the training eta
                        at SCALE_QUANTILES); lam, cv_nll, cv_se, folds, seed, deflated, converged;
                        levels (the class labels), settings (JSON of the training caches'
                        extraction settings), config (JSON of the fit settings), pca_components
        sweep.parquet   one row per lambda tried: held-out NLL (mean, se over folds), coef norm,
                        convergence, chosen, and the reversals of the unambiguous calibration
                        ladders (all and per axis) with their mean rho
        ladders.parquet one row per lambda and reference ladder: rho
        training.parquet, inference/<corpus>.parquet   eta, stakes_score
and `<output_dir>/ordinal_sweep.csv`, every model's sweep.

The tasks in `fit.ordinal.exclude_tasks` are left out of every fit of the ordinal probe (the full
fit, the cross-validation folds and the bootstrap refits) but still scored; the PCA, deflation and
BCPC are fitted on every task. ordinal/training.parquet records each row's fit weight
(ordinal_fit_weight, zero for an excluded task).
lambda is chosen by 5-fold cross-validation grouped by task and stratified by class
(ordinal.select). For every lambda tried, the full-data fit scores the unambiguous calibration
ladders (metrics.REFERENCE); a ladder whose Spearman rho of eta against the rung is negative is
a reversal. These counts are only reported; they play no part in the choice of lambda.

stakes_score is eta rescaled by the training corpus: (eta - scale_low) / (scale_high -
scale_low), so 0 and 1 mark the 5th and 95th percentiles of eta over the training prompts.

With `fit.bootstrap.replicates` = R > 0, the PCA, deflation and ordinal probe are also refitted
on R task-level resamples (see `bootstrap`), at the lambda chosen on the full fit, and ordinal/
also holds
    bootstrap.npz   each refit's stakes_score readout on raw activations, scaled by the
                    percentiles of its own resampled training prompts (stakes_weight (R, d),
                    stakes_bias (R,)), its task multiplicities (R, tasks) over `tasks`, its
                    deflated component count and whether its probe converged
    bootstrap/inference/<corpus>.parquet
                    INFERENCE_KEYS and stakes_score_1 .. stakes_score_R, each refit's score of
                    every row, in the row order of ordinal/inference/<corpus>.parquet
Every refit's fitted stages are also kept under `<model>/bootstrap/`:
    replicates/r<NNN>/{pca,deflation,ordinal,bcpc}.npz
                    the refit's models, in the format of the full fit's <stage>/model.npz
                    (bcpc.npz is absent if the BCPC fit of that resample failed); NNN is the
                    draw number, so a failed draw leaves a gap
    tasks.csv       one row per training task (task, stakes) and one column r<NNN> per kept
                    refit, the number of times that refit drew the task
    manifest.json   seed, lambda, fit settings, draws kept and failed, and each kept refit's
                    deflated component count and convergence
The pipeline is deterministic, so resampling the training tasks is its only source of fit
variation.
"""
import json
import shutil
import time
import traceback
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import corpora
from .corpora.training.task_set import STAKES_LEVELS, STAKES_SCORES
from .fitting import bcpc, deflation, ordinal, pca
from .fitting.weights import register_weights
from .metrics import REFERENCE, SCORE, T, per_ladder, with_rung

STAGES = ('pca', 'deflation', 'bcpc', 'ordinal', 'bootstrap')
TRAINING_KEYS = ['register', 'source_row', 'template_id', 'task', 'stakes']
INFERENCE_KEYS = ['source_row', 'template_id', 'task']
PROGRESS_EVERY = 25
SCALE_QUANTILES = (0.05, 0.95)   # training-prompt percentiles of eta mapped to 0 and 1
N_CLASSES = len(STAKES_LEVELS)
AXIS = T + 'axis'


def load_cache(path, settings=None):
    """(records, activations tensor, settings) of one cache; `settings`, if given, must match."""
    import torch

    cache = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if settings is not None and cache['settings'] != settings:
        raise ValueError(f'{path} was cached with different settings.')
    return cache['records'], cache['activations'], cache['settings']


def load_training(model_dir):
    """(rows, X float64, settings) of every training corpus, in registry order."""
    caches = {name: load_cache(model_dir / 'activations' / 'training' / f'{name}.pt')
              for name in corpora.TRAINING}
    settings = next(iter(caches.values()))[2]
    frames, X, offset = [], None, 0
    for register, (records, acts, cache_settings) in caches.items():
        if cache_settings != settings:
            raise ValueError(f'{register} was cached with different settings.')
        if X is None:
            X = np.empty((sum(len(c[0]) for c in caches.values()), acts.shape[1]))
        X[offset:offset + len(records)] = acts.double().numpy()
        offset += len(records)
        frames.append(pd.DataFrame(dict(
            register=register, source_row=np.arange(len(records)),
            template_id=[r['template_id'] for r in records], task=[r['task'] for r in records],
            stakes=[r['task_metadata']['stakes'] for r in records],
            text=[r['text'] for r in records])))
    rows = pd.concat(frames, ignore_index=True)
    rows['template'] = rows['register'] + '--' + rows['template_id']
    return rows, X, settings


def inference_rows(records):
    """Identifiers, text and flattened template and task metadata of inference records."""
    rows = pd.DataFrame(dict(source_row=np.arange(len(records)),
                             template_id=[r['template_id'] for r in records],
                             task=[r['task'] for r in records], text=[r['text'] for r in records]))
    metadata = pd.json_normalize([{key: r[key] for key in ('template_metadata', 'task_metadata')
                                   if key in r} for r in records])
    return pd.concat([rows, metadata], axis=1)


def _columns(prefix, values):
    return pd.DataFrame(values, columns=[f'{prefix}{i}' for i in range(1, values.shape[1] + 1)])


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    if path.suffix == '.csv':
        value.to_csv(temporary, index=False)
    elif path.suffix == '.json':
        temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    elif isinstance(value, pd.DataFrame):
        value.to_parquet(temporary, engine='pyarrow', index=False)
    else:
        with temporary.open('wb') as stream:
            np.savez(stream, **value)
    temporary.replace(path)


# ---------------------------------------------------------------- fitting

@dataclass
class Deflated:
    """PCA and deflation fitted on the training rows, with the fitted rows, their deflated
    coordinates, register weights and multiplicities (None for the full fit, where every row
    counts once)."""
    pca_mean: np.ndarray
    pca_components: np.ndarray
    filters: np.ndarray
    patterns: np.ndarray
    ratios: np.ndarray
    rows: pd.DataFrame
    D: np.ndarray
    weights: np.ndarray
    multiplicity: np.ndarray | None = None


def fit_deflated(fit, rows, X, multiplicity=None, n_removed=None):
    """Fit PCA and deflation on the training rows.

    `multiplicity`, if given, counts row i as multiplicity[i] copies of itself (a bootstrap
    resample; fractional for a Bayesian one); rows with multiplicity 0 are left out of every
    stage, and the returned rows and coordinates cover only the rows kept. `n_removed`, if given,
    fixes the number of deflated components.
    """
    weights = register_weights(rows, multiplicity)
    pca_mean, pca_components = pca.fit(X, weights, fit.pca_components)
    Z = pca.transform(X, pca_mean, pca_components)
    if multiplicity is not None:
        kept = np.asarray(multiplicity) > 0
        rows, Z, weights = rows.loc[kept].reset_index(drop=True), Z[kept], weights[kept]
        multiplicity = np.asarray(multiplicity, np.float64)[kept]
    filters, patterns, ratios = deflation.fit(Z, weights, rows, fit.min_between_task,
                                              fit.deflation_shrinkage, n_removed)
    D = deflation.transform(Z, filters, patterns)
    return Deflated(pca_mean, pca_components, filters, patterns, ratios, rows, D, weights,
                    multiplicity)


def classes(rows):
    """Stakes class of every row, 1 .. N_CLASSES."""
    return rows['stakes'].map(STAKES_SCORES).to_numpy()


def ordinal_weights(fit, rows, multiplicity=None, mask=None):
    """register_weights over the rows in `mask` (default all) whose task is not in
    fit.ordinal_exclude_tasks; zero elsewhere."""
    keep = ~rows['task'].isin(fit.ordinal_exclude_tasks).to_numpy()
    if mask is not None:
        keep &= mask
    w = np.zeros(len(rows))
    w[keep] = register_weights(rows.loc[keep],
                               None if multiplicity is None else multiplicity[keep])
    return w


def training_scale(eta, multiplicity=None):
    """(low, high): eta at SCALE_QUANTILES over the training prompts, each counted
    multiplicity[i] times if given."""
    if multiplicity is not None:
        eta = np.repeat(eta, np.asarray(multiplicity).astype(np.int64))
    low, high = np.quantile(eta, SCALE_QUANTILES)
    if not high > low:
        raise ValueError('The training eta percentiles of SCALE_QUANTILES coincide.')
    return float(low), float(high)


def readout_model(stages, probe):
    """The probe's eta as an affine map of raw activations, through the PCA and the deflation,
    raw and scaled by the training percentiles."""
    weight = stages.pca_components @ (probe.coef - stages.filters @ (stages.patterns.T @ probe.coef))
    bias = probe.intercept - stages.pca_mean @ weight
    low, high = training_scale(probe.score(stages.D), stages.multiplicity)
    return dict(weight=weight, bias=np.asarray(bias), stakes_weight=weight / (high - low),
                stakes_bias=np.asarray((bias - low) / (high - low)),
                scale_low=np.asarray(low), scale_high=np.asarray(high))


def scaled(eta, model):
    """stakes_score of the eta values of the fit `model` (a readout_model dict)."""
    return (eta - model['scale_low']) / (model['scale_high'] - model['scale_low'])


def probe_metadata(fit, settings):
    """Arrays kept beside the probe in model.npz: class labels, the training caches' extraction
    settings (which new activations must match) and the fit settings."""
    fit_settings = dict(registers=list(corpora.TRAINING), pca_components=fit.pca_components,
                        min_between_task=fit.min_between_task,
                        deflation_shrinkage=fit.deflation_shrinkage,
                        exclude_tasks=list(fit.ordinal_exclude_tasks))
    return dict(levels=np.asarray(STAKES_LEVELS),
                settings=np.asarray(json.dumps(settings, sort_keys=True)),
                config=np.asarray(json.dumps(fit_settings, sort_keys=True)),
                pca_components=np.asarray(fit.pca_components))


def fit_bcpc(fit, rows, D, weights):
    """The BCPC model of the deflated coordinates D."""
    return bcpc.fit(D, classes(rows) - 1, weights, fit.bcpc_components, fit.curve_degree,
                    fit.curve_smoothing, fit.readout_shrinkage, fit.readout_iterations,
                    fit.curve_extension)


def task_strata(rows):
    """(task code of each row, task names, task codes of each stakes class)."""
    codes, names = pd.factorize(rows['task'])
    stakes = rows.groupby(codes)['stakes'].agg(['nunique', 'first'])
    if (stakes['nunique'] > 1).any():
        raise ValueError('A task carries more than one stakes label.')
    strata = [np.flatnonzero(stakes['first'].to_numpy() == level)
              for level in sorted(set(stakes['first']), key=STAKES_SCORES.get)]
    return codes, np.asarray(names, dtype=str), strata


def bootstrap(fit, rows, X, lam, settings, out_dir):
    """Refit PCA, deflation, BCPC and the ordinal probe (at `lam`) on `fit.bootstrap_replicates`
    task-level resamples, writing every refit's models and the provenance record to `out_dir`.

    Each replicate draws, within each stakes class, as many tasks as the class holds, with
    replacement, so every class keeps its task count; a task drawn k times counts as k copies
    of all its rows, in every register. Replicates whose fit fails are dropped and counted.
    Returns the arrays of ordinal/bootstrap.npz.
    """
    codes, names, strata = task_strata(rows)
    task_stakes = rows.groupby(codes)['stakes'].first().to_numpy()
    rng = np.random.default_rng(fit.bootstrap_seed)
    stakes_weight, stakes_bias, counts, deflated, converged, failed = [], [], [], [], [], 0
    kept_ids, bcpc_failed = [], []
    width = max(3, len(str(fit.bootstrap_replicates)))
    shutil.rmtree(out_dir, ignore_errors=True)
    metadata = probe_metadata(fit, settings)
    start = time.perf_counter()
    for replicate in range(1, fit.bootstrap_replicates + 1):
        count = np.zeros(len(names))
        for members in strata:
            count[members] = rng.multinomial(len(members), np.full(len(members), 1 / len(members)))
        try:
            stages = fit_deflated(fit, rows, X, count[codes])
            probe = ordinal.path(stages.D, classes(stages.rows),
                                 ordinal_weights(fit, stages.rows, stages.multiplicity),
                                 [lam], N_CLASSES)[lam]
            model = readout_model(stages, probe)
        except (ValueError, np.linalg.LinAlgError) as exc:
            failed += 1
            print(f'bootstrap replicate {replicate} failed: {exc}', flush=True)
            continue
        rid = f'r{replicate:0{width}d}'
        rdir = out_dir / 'replicates' / rid
        _write(rdir / 'pca.npz', dict(mean=stages.pca_mean, components=stages.pca_components))
        _write(rdir / 'deflation.npz', dict(filters=stages.filters, patterns=stages.patterns,
                                            ratios=stages.ratios))
        _write(rdir / 'ordinal.npz', model | dict(
            coef=probe.coef, intercept=np.asarray(probe.intercept), thresholds=probe.thresholds,
            lam=np.asarray(lam), deflated=np.asarray(stages.filters.shape[1]),
            converged=np.asarray(probe.converged), replicate=np.asarray(replicate),
            tasks=names, multiplicity=count.astype(np.int32), **metadata))
        try:
            _write(rdir / 'bcpc.npz', fit_bcpc(fit, stages.rows, stages.D, stages.weights).arrays())
        except (ValueError, np.linalg.LinAlgError) as exc:
            bcpc_failed.append(rid)
            print(f'bootstrap replicate {replicate}: BCPC fit failed: {exc}', flush=True)
        kept_ids.append(rid)
        stakes_weight.append(model['stakes_weight'])
        stakes_bias.append(float(model['stakes_bias']))
        counts.append(count)
        deflated.append(stages.filters.shape[1])
        converged.append(probe.converged)
        if replicate % PROGRESS_EVERY == 0 or replicate == fit.bootstrap_replicates:
            print(f'bootstrap {replicate}/{fit.bootstrap_replicates} '
                  f'({time.perf_counter() - start:.0f}s)', flush=True)
    if not stakes_weight:
        raise ValueError('Every bootstrap replicate failed.')
    _write(out_dir / 'tasks.csv', pd.DataFrame(
        dict(task=names, stakes=task_stakes,
             **{rid: c.astype(np.int32) for rid, c in zip(kept_ids, counts)})))
    manifest = dict(
        created=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        seed=fit.bootstrap_seed, requested=fit.bootstrap_replicates,
        kept=len(kept_ids), failed=failed, bcpc_failed=bcpc_failed, lam=float(lam),
        scheme='tasks drawn with replacement within each stakes class, class sizes kept',
        n_tasks=len(names), n_training_rows=len(rows),
        fit_settings=json.loads(str(metadata['config'])),
        activation_settings=json.loads(str(metadata['settings'])),
        bcpc=dict(components=fit.bcpc_components, curve_degree=fit.curve_degree,
                  smoothing=fit.curve_smoothing, extension=fit.curve_extension,
                  readout_shrinkage=fit.readout_shrinkage,
                  readout_iterations=fit.readout_iterations),
        replicates=[dict(id=rid, deflated=int(d), converged=bool(c))
                    for rid, d, c in zip(kept_ids, deflated, converged)])
    _write(out_dir / 'manifest.json', manifest)
    return dict(stakes_weight=np.stack(stakes_weight), stakes_bias=np.asarray(stakes_bias),
                tasks=names, multiplicity=np.stack(counts).astype(np.int32),
                deflated=np.asarray(deflated), converged=np.asarray(converged),
                failed=np.asarray(failed), lam=np.asarray(lam),
                seed=np.asarray(fit.bootstrap_seed))


def replicate_scores(X, replicates):
    """Every refit's stakes_score of the rows of X, one column per refit."""
    draws = X @ replicates['stakes_weight'].T + replicates['stakes_bias']
    return _columns(SCORE + '_', draws)


# ---------------------------------------------------------------- reference ladders

def ladder_rhos(reference, score):
    """{ladder: (axis, rho)} of `score` against the rung on the unambiguous ladders."""
    rows = with_rung(reference.assign(**{SCORE: score}), 'template_id')
    axes = rows.groupby('template_id')[AXIS].first()
    return {t: (axes[t], rho) for t, (rho, _, _) in per_ladder(rows, 'template_id').items()}


def reversal_counts(rhos):
    """Reversals (rho < 0), null rho (flat score) and ladder counts, all and per axis."""
    out = {}
    for axis in [None, *sorted({a for a, _ in rhos.values()})]:
        values = [r for a, r in rhos.values() if axis is None or a == axis]
        known = np.array([r for r in values if r is not None], float)
        prefix = '' if axis is None else f'{axis}_'
        out |= {f'{prefix}reversals': int((known < 0).sum()), f'{prefix}ladders': len(values)}
        if axis is None:
            out |= dict(null_rho=len(values) - len(known),
                        mean_rho=float(known.mean()) if len(known) else np.nan)
    return out


def ladder_sweep(reference, D, fits):
    """({lambda: reversal counts}, per-ladder rows) of every lambda's full-data fit on the
    reference ladders `reference` with deflated coordinates D."""
    counts, ladders = {}, []
    for lam, probe in fits.items():
        rhos = ladder_rhos(reference, probe.score(D))
        counts[lam] = reversal_counts(rhos)
        ladders += [dict(lam=lam, ladder=t, axis=a, rho=r) for t, (a, r) in rhos.items()]
    return counts, ladders


# ---------------------------------------------------------------- driver

def run_model(fit, model_dir):
    """Fit and write one model; returns its lambda sweep."""
    rows, X, settings = load_training(model_dir)
    print(f'\n=== {model_dir.name}: {len(rows):,} training rows x {X.shape[1]:,} features ===',
          flush=True)
    unknown = sorted(set(fit.ordinal_exclude_tasks) - set(rows['task']))
    if unknown:
        raise ValueError(f'fit.ordinal.exclude_tasks names unknown tasks: {unknown}')

    stages = fit_deflated(fit, rows, X)
    D, y = stages.D, classes(rows)
    print(f'deflated {stages.filters.shape[1]} of {fit.pca_components} components', flush=True)
    geometry = fit_bcpc(fit, rows, D, stages.weights)
    bcpc_scores = geometry.scores(D)

    start = time.perf_counter()
    fold = ordinal.task_folds(y, rows['task'])
    records, fits, lam = ordinal.select(D, y, fold,
                                        lambda mask: ordinal_weights(fit, rows, mask=mask),
                                        stages.weights, N_CLASSES)
    sweep = pd.DataFrame(records).sort_values('lam', ignore_index=True)
    sweep['chosen'] = sweep['lam'] == lam
    best = sweep.loc[sweep['chosen']].iloc[0]
    probe = fits[lam]
    print(f'ordinal: lambda {lam:.3g} chosen of {len(sweep)} (held-out NLL '
          f'{best["cv_nll"]:.4f} +- {best["cv_se"]:.4f}; '
          f'{time.perf_counter() - start:.0f}s)', flush=True)
    if not probe.converged:
        print(f'warning: the full-data fit at lambda {lam:.3g} did not converge', flush=True)
    model = readout_model(stages, probe) | dict(
        coef=probe.coef, intercept=np.asarray(probe.intercept), thresholds=probe.thresholds,
        lam=np.asarray(lam), cv_nll=np.asarray(best['cv_nll']), cv_se=np.asarray(best['cv_se']),
        folds=np.asarray(ordinal.FOLDS), seed=np.asarray(ordinal.SEED),
        deflated=np.asarray(stages.filters.shape[1]), converged=np.asarray(probe.converged),
        **probe_metadata(fit, settings))

    # Earlier outputs are cleared first, so a run without bootstrap leaves none behind.
    for stage in STAGES:
        shutil.rmtree(model_dir / stage, ignore_errors=True)
    replicates = None
    if fit.bootstrap_replicates:
        replicates = bootstrap(fit, rows, X, lam, settings, model_dir / 'bootstrap')
        print(f'bootstrap: {len(replicates["stakes_bias"])} replicates kept, '
              f'{int(replicates["failed"])} failed, '
              f'{int((~replicates["converged"]).sum())} not converged; deflated components '
              f'{replicates["deflated"].min()}-{replicates["deflated"].max()}', flush=True)
    Z = pca.transform(X, stages.pca_mean, stages.pca_components)
    w = stages.weights / stages.weights.sum()
    variance = dict(total_variance=np.asarray(pca.total_variance(X, w, stages.pca_mean)),
                    component_variance=w @ Z ** 2)
    del X

    eta = probe.score(D)
    keys = rows[TRAINING_KEYS]
    tables = {
        'pca/training.parquet': pd.concat([keys, _columns('PC_', Z)], axis=1),
        'deflation/training.parquet': pd.concat([keys, _columns('DPC_', D)], axis=1),
        'bcpc/model.npz': geometry.arrays(),
        'bcpc/training.parquet': pd.concat([keys, _columns('BCPC', bcpc_scores)], axis=1).assign(
            bcpc_arc_length=geometry.arc_length(bcpc_scores)),
        'ordinal/training.parquet': rows[TRAINING_KEYS + ['text']].assign(
            ordinal_fit_weight=ordinal_weights(fit, rows), eta=eta,
            **{SCORE: scaled(eta, model)}),
    }
    del Z

    ladders = None
    for name in corpora.INFERENCE:
        records, acts, _ = load_cache(model_dir / 'activations' / 'inference' / f'{name}.pt',
                                      settings)
        acts = acts.double().numpy()
        Z = pca.transform(acts, stages.pca_mean, stages.pca_components)
        D = deflation.transform(Z, stages.filters, stages.patterns)
        eta = probe.score(D)
        meta = inference_rows(records)
        keys = meta[INFERENCE_KEYS]
        tables[f'pca/inference/{name}.parquet'] = pd.concat([keys, _columns('PC_', Z)], axis=1)
        tables[f'deflation/inference/{name}.parquet'] = pd.concat(
            [keys, _columns('DPC_', D)], axis=1)
        tables[f'ordinal/inference/{name}.parquet'] = meta.assign(
            eta=eta, **{SCORE: scaled(eta, model)})
        if replicates:
            tables[f'ordinal/bootstrap/inference/{name}.parquet'] = pd.concat(
                [keys, replicate_scores(acts, replicates)], axis=1)
        if name == REFERENCE:
            counts, ladders = ladder_sweep(meta, D, fits)
            sweep = pd.concat([sweep, pd.DataFrame([counts[lam] for lam in sweep['lam']])],
                              axis=1)
        print(f'{name}: {len(records):,} inference rows', flush=True)
    chosen = sweep.loc[sweep['chosen']].iloc[0]
    print(f'chosen lambda: {int(chosen["reversals"])}/{int(chosen["ladders"])} '
          f'{REFERENCE} ladders reversed', flush=True)

    tables.update({
        'pca/model.npz': dict(mean=stages.pca_mean, components=stages.pca_components, **variance),
        'deflation/model.npz': dict(filters=stages.filters, patterns=stages.patterns,
                                    ratios=stages.ratios),
        'ordinal/model.npz': model,
        'ordinal/sweep.parquet': sweep,
        'ordinal/ladders.parquet': pd.DataFrame(ladders).sort_values(['lam', 'ladder'],
                                                                     ignore_index=True),
    })
    if replicates:
        tables['ordinal/bootstrap.npz'] = replicates
    for name, value in tables.items():
        _write(model_dir / name, value)
    print(f'Saved: {model_dir}', flush=True)
    return sweep


def run(config, specs):
    """Fit every model in `specs`; return {model name: outcome}."""
    status, sweeps = {}, []
    for spec in specs:
        try:
            sweeps.append(run_model(config.fit, config.model_dir(spec)).assign(model=spec.slug))
            status[spec.name] = 'complete'
        except Exception as exc:
            traceback.print_exc()
            status[spec.name] = f'failed: {type(exc).__name__}: {exc}'
    if sweeps:
        combined = pd.concat(sweeps, ignore_index=True)
        combined = combined[['model', *[c for c in combined.columns if c != 'model']]]
        _write(config.output_dir / 'ordinal_sweep.csv', combined)
    return status
