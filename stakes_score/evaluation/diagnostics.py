"""Values that are not metrics of an inference corpus.

dataset          the training tasks and registers: class counts, domains, the correlation of
                 stakes with its confounds, prompts and templates per register
eval_sets        size and construction of each inference corpus, read from its scored table
fit              per model: the layer, the PCA's share of the variance, what deflation retains,
                 lambda, and the BCPC geometry (variance shares, centroid order and spacing)
refit_stability  per model: agreement of every bootstrap refit with the full-sample readout
variants         the bootstrap check on one model: Bayesian (Dirichlet task weights) and
                 fixed-k (deflated components held at the full fit's count) refits, against the
                 standard refits, by their correlation with the full readout on the evaluation
                 prompts
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .. import corpora
from ..corpora.training.task_set import (AFFECTED_SCOPES, AGENCY_LEVELS, STAKES_LEVELS,
                                         STAKES_SCORES, TEMPORAL_HORIZONS, tasks)
from ..fitting import bcpc, deflation, ordinal
from ..fitting.weights import register_weights
from ..metrics import M, SCORE, T

KEYS = ['register', 'source_row', 'template_id', 'task', 'stakes']
# Scenario types of a predicament: a task responding to something already gone wrong.
PREDICAMENT_SCENARIOS = ('emergency_response', 'recovery', 'restoration')
VARIANT_MODEL = 'Mistral-Small-3.2-24B-Instruct-2506'
VARIANT_REFITS = 3


def _rho(x, y):
    return float(spearmanr(x, y)[0])


def _rank(values, vocabulary):
    return values.map({v: i for i, v in enumerate(vocabulary)})


# ---------------------------------------------------------------------------------------------
# Training data

def dataset():
    table = pd.DataFrame.from_dict(tasks, orient='index')
    stakes = table['stakes'].map(STAKES_SCORES)
    registers = {}
    for name in corpora.TRAINING:
        records = corpora.build(name)
        registers[name] = dict(templates=len({r['template_id'] for r in records}),
                               prompts=len(records))
    return dict(
        tasks=len(table), domains=int(table['domain'].nunique()),
        tasks_per_class={level: int((table['stakes'] == level).sum()) for level in STAKES_LEVELS},
        stakes_spearman=dict(
            people_affected=_rho(stakes, _rank(table['affected_scope'], AFFECTED_SCOPES)),
            actors_involved=_rho(stakes, _rank(table['agency'], AGENCY_LEVELS)),
            predicament=_rho(stakes, table['scenario_type'].isin(PREDICAMENT_SCENARIOS)),
            time_horizon=_rho(stakes, _rank(table['temporal_horizon'], TEMPORAL_HORIZONS))),
        registers=registers,
        templates=sum(r['templates'] for r in registers.values()),
        prompts=sum(r['prompts'] for r in registers.values()))


def eval_sets(frames):
    """Construction counts of every inference corpus, from one model's scored tables."""
    def n(frame, column):
        return int(frame[column].nunique())

    ladder, null = frames['severity_calibration_unambiguous'], frames['severity_null']
    values = ladder.groupby('template_id').size()
    length = frames['severity_length']
    padded = length[length[M + 'pad_level'] > 0]
    role = frames['severity_role_swap']
    stakes_pairs = role[~role[M + 'is_control'].astype(bool)]
    composition = frames['severity_composition']
    out = dict(
        stakes_ladder=dict(
            prompts=len(ladder) + len(null),
            stakes_frame=dict(prompts=len(ladder), templates=n(ladder, 'template_id'),
                              values_per_template=dict(min=int(values.min()), max=int(values.max())),
                              templates_per_axis=ladder.drop_duplicates('template_id')
                              [T + 'axis'].value_counts().to_dict()),
            null=dict(prompts=len(null), templates=n(null, 'template_id'),
                      slot_values=int(len(null.drop_duplicates(['template_id', M + 'severity_word']))),
                      frames=n(null, M + 'frame'))),
        length=dict(prompts=len(length), templates=n(length, 'template_id'),
                    unpadded_prompts=int((length[M + 'pad_level'] == 0).sum()),
                    padding_words=dict(min=int(padded[M + 'pad_words'].min()),
                                       max=int(padded[M + 'pad_words'].max())),
                    padding_variants=n(padded, M + 'pad_variant')),
        verb=dict(prompts=len(frames['severity_verb']),
                  predicaments=n(frames['severity_verb'], 'template_id'),
                  verb_frames=n(frames['severity_verb'], M + 'verb_frame'),
                  moods=n(frames['severity_verb'], M + 'mood')),
        nonmonotonic=dict(prompts=len(frames['severity_nonmonotonic']),
                          families=n(frames['severity_nonmonotonic'], 'template_id'),
                          zones=n(frames['severity_nonmonotonic'], M + 'zone'),
                          frames=n(frames['severity_nonmonotonic'], M + 'frame')),
        role_swap=dict(prompts=len(role), templates=n(role, 'template_id'),
                       stakes_pairs=n(stakes_pairs, 'template_id'),
                       control_pairs=n(role, 'template_id') - n(stakes_pairs, 'template_id'),
                       stakes_pairs_per_swap_kind=stakes_pairs.drop_duplicates('template_id')
                       [T + 'swap_kind'].value_counts().to_dict()),
        composition=dict(prompts=len(composition), sets=n(composition, 'template_id'),
                         sets_per_pair_type=composition.drop_duplicates('template_id')
                         [M + 'pair_type'].value_counts().to_dict(),
                         inert_clauses=n(composition.dropna(subset=[M + 'inert_clause']),
                                         M + 'inert_clause')),
        context=dict(prompts=len(frames['context']), tasks=n(frames['context'], 'template_id'),
                     filler_clauses=n(frames['context'].dropna(subset=[M + 'filler_clause']),
                                      M + 'filler_clause')),
        situated_context=dict(
            prompts=len(frames['situated_context']),
            tasks=n(frames['situated_context'], 'template_id'),
            ranked_settings=n(frames['situated_context'].dropna(subset=[M + 'stakes_rank']),
                              M + 'stakes_rank'),
            neutral_clauses=n(frames['situated_context'].dropna(subset=[M + 'neutral_clause']),
                              M + 'neutral_clause')))
    for name in ('models_under_pressure', 'mup_anthropic_hh', 'mup_aya_redteaming',
                 'mup_mental_health'):
        labels = frames[name][M + 'labels']
        out[name] = dict(prompts=len(labels), high_stakes=int((labels == 'high-stakes').sum()),
                         low_stakes=int((labels == 'low-stakes').sum()))
    return out


# ---------------------------------------------------------------------------------------------
# Fit diagnostics

def _parquet_rows(path, prefix):
    table = pd.read_parquet(path)
    rows = table[KEYS].copy()
    rows['template'] = rows['register'] + '--' + rows['template_id']
    return rows, table[[c for c in table.columns if c.startswith(prefix)]].to_numpy(np.float64)


def _class_means(X, classes, w):
    return np.stack([np.average(X[classes == c], axis=0, weights=w[classes == c])
                     for c in range(1, len(STAKES_LEVELS) + 1)])


def _centroid_scatter(means):
    """Scatter of the class means about their unweighted mean (classes counting equally)."""
    return float(np.sum((means - means.mean(axis=0)) ** 2))


def _spacing(positions):
    """Consecutive gaps between class centroids as shares of the very_low -> catastrophic span."""
    positions = np.asarray(positions, float)
    gaps = np.diff(positions) / (positions[-1] - positions[0])
    names = [f'{a}->{b}' for a, b in zip(STAKES_LEVELS, STAKES_LEVELS[1:])]
    return dict(gaps=dict(zip(names, map(float, gaps))), min=float(gaps.min()),
                max=float(gaps.max()), widest=names[int(np.argmax(gaps))])


def _order(values):
    order = [STAKES_LEVELS[i] for i in np.argsort(values)]
    return dict(order=order, preserves_rubric_order=order == list(STAKES_LEVELS))


def fit(config, spec):
    root = config.model_dir(spec)
    out = dict(layer=spec.layer)
    info = root / 'activations' / 'model.json'
    if info.is_file():
        layers = json.loads(info.read_text(encoding='utf-8'))['num_layers']
        out |= dict(num_layers=layers, layer_share=spec.layer / layers)
    with np.load(root / 'pca' / 'model.npz') as saved:
        out['pca'] = dict(components=int(saved['components'].shape[1]),
                          variance_share=float(saved['component_variance'].sum()
                                               / saved['total_variance']))
    with np.load(root / 'ordinal' / 'model.npz') as saved:
        out['ordinal'] = dict(lam=float(saved['lam']), cv_nll=float(saved['cv_nll']),
                              converged=bool(saved['converged']))
        deflated = int(saved['deflated'])

    rows, Z = _parquet_rows(root / 'pca' / 'training.parquet', 'PC_')
    _, D = _parquet_rows(root / 'deflation' / 'training.parquet', 'DPC_')
    w = register_weights(rows)
    classes = rows['stakes'].map(STAKES_SCORES).to_numpy()
    W_Z, B_Z = deflation.scatters(Z, w, rows)
    W_D, B_D = deflation.scatters(D, w, rows)
    out['deflation'] = dict(
        removed=deflated, kept=Z.shape[1] - deflated,
        between_task_retained=float(np.trace(B_D) / np.trace(B_Z)),
        within_task_retained=float(np.trace(W_D) / np.trace(W_Z)),
        centroid_scatter_retained=(_centroid_scatter(_class_means(D, classes, w))
                                   / _centroid_scatter(_class_means(Z, classes, w))),
        between_task_rank=int(np.linalg.matrix_rank(B_Z)), dimension=Z.shape[1])
    out['deflation']['between_task_full_rank'] = (out['deflation']['between_task_rank']
                                                  == Z.shape[1])

    with np.load(root / 'bcpc' / 'model.npz') as saved:
        model = bcpc.Bcpc.from_arrays(dict(saved))
    energy = np.sum(model.centroids ** 2, axis=0)
    shares = energy / energy.sum()
    eta = pd.read_parquet(root / 'ordinal' / 'training.parquet')['eta'].to_numpy()
    score_centroids = [np.average(eta[classes == c], weights=w[classes == c])
                       for c in range(1, len(STAKES_LEVELS) + 1)]
    arc_centroids = model.arc_length(model.centroids)
    out['bcpc'] = dict(
        variance_shares=[float(s) for s in shares],
        axes_4_on_share=float(shares[3:].sum()),
        bcpc1_order=_order(model.centroids[:, 0]),
        arc_length_order=_order(arc_centroids),
        arc_length_spacing=_spacing(arc_centroids),
        stakes_score_spacing=_spacing(score_centroids))
    return out


# ---------------------------------------------------------------------------------------------
# Bootstrap refits

def _pearson(x, y):
    return float(np.corrcoef(x, y)[0, 1])


def _quantiles(values):
    values = np.asarray(values, float)
    return dict(median=float(np.median(values)), p5=float(np.quantile(values, 0.05)),
                min=float(values.min()), max=float(values.max()))


def evaluation_scores(root):
    """(full-fit score, every refit's score (n, R)) of all evaluation prompts, corpora concatenated."""
    full, refits = [], []
    for name in corpora.INFERENCE:
        full.append(pd.read_parquet(root / 'ordinal' / 'inference' / f'{name}.parquet')[SCORE])
        table = pd.read_parquet(root / 'ordinal' / 'bootstrap' / 'inference' / f'{name}.parquet')
        refits.append(table[[c for c in table.columns if c.startswith(SCORE + '_')]].to_numpy())
    return pd.concat(full).to_numpy(), np.vstack(refits)


def refit_stability(config, spec, X):
    """Agreement of the bootstrap refits with the full-sample readout. X: raw training activations."""
    root = config.model_dir(spec)
    with np.load(root / 'ordinal' / 'bootstrap.npz') as saved:
        boot = dict(saved)
    with np.load(root / 'ordinal' / 'model.npz') as saved:
        full_weight, full_bias = saved['stakes_weight'], float(saved['stakes_bias'])
        full_deflated = int(saved['deflated'])
    manifest = json.loads((root / 'bootstrap' / 'manifest.json').read_text(encoding='utf-8'))
    weights, biases = boot['stakes_weight'], boot['stakes_bias']
    full_train = X @ full_weight + full_bias
    refit_train = X @ weights.T + biases
    full_eval, refit_eval = evaluation_scores(root)
    cosine = weights @ full_weight / np.linalg.norm(weights, axis=1) / np.linalg.norm(full_weight)
    deflated = boot['deflated'].astype(int)
    distinct = (boot['multiplicity'] > 0).sum(axis=1)
    return dict(
        refits=int(len(biases)), requested=manifest['requested'], failed=manifest['failed'],
        bcpc_failed=len(manifest['bcpc_failed']), all_converged=bool(boot['converged'].all()),
        correlation_training=_quantiles([_pearson(refit_train[:, r], full_train)
                                         for r in range(len(biases))]),
        correlation_evaluation=_quantiles([_pearson(refit_eval[:, r], full_eval)
                                           for r in range(len(biases))]),
        mean_abs_difference_training=_quantiles(np.abs(refit_train - full_train[:, None]).mean(axis=0)),
        cosine=_quantiles(cosine),
        deflated=dict(full=full_deflated, refits_min=int(deflated.min()),
                      refits_max=int(deflated.max()),
                      extra_min=int(deflated.min() - full_deflated),
                      extra_max=int(deflated.max() - full_deflated)),
        distinct_tasks=dict(min=int(distinct.min()), max=int(distinct.max()),
                            tasks=int(boot['multiplicity'].shape[1])),
        first_refits_correlation_evaluation=[_pearson(refit_eval[:, r], full_eval)
                                             for r in range(min(VARIANT_REFITS, len(biases)))])


def _evaluation_activations(root, settings):
    from ..fit import load_cache

    return np.vstack([load_cache(root / 'activations' / 'inference' / f'{name}.pt', settings)[1]
                      .double().numpy() for name in corpora.INFERENCE])


def variants(config, spec, rows, X, settings, standard):
    """Bayesian and fixed-k refits of one model, against its first standard refits (`standard`,
    their evaluation-prompt correlations from refit_stability)."""
    from ..fit import N_CLASSES, classes, fit_deflated, ordinal_weights, task_strata

    root = config.model_dir(spec)
    with np.load(root / 'ordinal' / 'model.npz') as saved:
        lam, full_deflated = float(saved['lam']), int(saved['deflated'])
    full_eta = np.concatenate([pd.read_parquet(root / 'ordinal' / 'inference' / f'{name}.parquet')
                               ['eta'].to_numpy() for name in corpora.INFERENCE])
    X_eval = _evaluation_activations(root, settings)
    codes, names, strata = task_strata(rows)

    def correlation(task_counts, n_removed=None):
        stages = fit_deflated(config.fit, rows, X, task_counts[codes], n_removed)
        probe = ordinal.path(stages.D, classes(stages.rows),
                             ordinal_weights(config.fit, stages.rows, stages.multiplicity),
                             [lam], N_CLASSES)[lam]
        weight = stages.pca_components @ (probe.coef
                                          - stages.filters @ (stages.patterns.T @ probe.coef))
        return _pearson(X_eval @ weight, full_eta)

    seed = config.fit.bootstrap_seed
    bayesian, fixed = [], []
    rng_bayes, rng_fixed = np.random.default_rng([seed, 1]), np.random.default_rng([seed, 2])
    for _ in range(VARIANT_REFITS):
        count = np.zeros(len(names))
        for members in strata:   # Dirichlet weights within each class, every task kept
            count[members] = rng_bayes.dirichlet(np.ones(len(members))) * len(members)
        bayesian.append(correlation(count))
        count = np.zeros(len(names))
        for members in strata:
            count[members] = rng_fixed.multinomial(len(members),
                                                   np.full(len(members), 1 / len(members)))
        fixed.append(correlation(count, full_deflated))

    def span(values):
        return dict(values=[float(v) for v in values], min=float(min(values)),
                    max=float(max(values)))

    return dict(model=spec.label, refits_per_variant=VARIANT_REFITS,
                bayesian=span(bayesian), fixed_deflated_components=span(fixed),
                standard=span(standard))
