"""Stage 3: compute every value the manuscript reports, once, and write one folder per section.

Every value is computed into a single store:
    dataset, eval_sets   training and evaluation data statistics (diagnostics)
    models/<label>       per model: corpora (metrics of evaluation.corpora), uncertainty (their
                         two-part intervals), fit (diagnostics.fit), refit_stability
    variants             the bootstrap check of diagnostics.variants
    kendall_w            concordance of the models on the stakes ladders
    guttman              the analyses of evaluation.guttman
and evaluation.sections then copies each section's values into
`<output_dir>/manuscript/<section>/values.json`. A value cited in several sections is copied,
not recomputed.
"""
import traceback

from scipy.stats import norm

from ..metrics import REFERENCE, SCORE, kendall_w, summary
from . import diagnostics, guttman, sections
from .uncertainty import evaluate_model, log


def concordance(frames_by_model):
    """Kendall's W of the full-fit scores across models (raters) over the stakes-ladder prompts
    (items, matched on source_row), over all prompts and within each ladder."""
    labels = sorted(frames_by_model)
    if len(labels) < 2:
        return None
    wide = frames_by_model[labels[0]][['source_row', 'template_id', SCORE]].rename(
        columns={SCORE: labels[0]})
    for label in labels[1:]:
        wide = wide.merge(frames_by_model[label][['source_row', SCORE]].rename(
            columns={SCORE: label}), on='source_row', validate='one_to_one')
    return dict(models=labels, prompts=len(wide), w=kendall_w(wide[labels].to_numpy()),
                within_template=summary(kendall_w(g[labels].to_numpy())
                                        for _, g in wide.groupby('template_id', sort=False)))


def _model(config, spec, store, workers, references):
    evaluation = config.evaluate
    frames, results, errors, block = evaluate_model(
        config.model_dir(spec), evaluation.level, evaluation.test_resamples, evaluation.seed,
        workers)
    entry = store['models'][spec.label] = dict(slug=spec.slug, corpora=results,
                                               uncertainty=block, errors=errors)
    references[spec.label] = frames[REFERENCE]
    if 'eval_sets' not in store:
        store['eval_sets'] = diagnostics.eval_sets(frames)
    entry['fit'] = diagnostics.fit(config, spec)
    if not (config.model_dir(spec) / 'ordinal' / 'bootstrap.npz').is_file():
        return
    from ..fit import load_training

    log(f'{spec.slug}: refit stability')
    rows, X, settings = load_training(config.model_dir(spec))
    entry['refit_stability'] = diagnostics.refit_stability(config, spec, X)
    if spec.slug == diagnostics.VARIANT_MODEL and evaluation.variants:
        log(f'{spec.slug}: Bayesian and fixed-k bootstrap refits')
        store['variants'] = diagnostics.variants(
            config, spec, rows, X, settings,
            entry['refit_stability']['first_refits_correlation_evaluation'])


def run(config, specs, workers):
    """Evaluate the models in `specs` and write the section folders; return {name: outcome}."""
    fit, evaluation = config.fit, config.evaluate
    settings = dict(pca_components=fit.pca_components, min_between_task=fit.min_between_task,
                    deflation_shrinkage=fit.deflation_shrinkage,
                    bcpc_components=fit.bcpc_components,
                    bootstrap_replicates=fit.bootstrap_replicates, bootstrap_seed=fit.bootstrap_seed,
                    test_resamples=evaluation.test_resamples, level=evaluation.level,
                    z=float(norm.ppf((1 + evaluation.level) / 2)),
                    permutations=evaluation.permutations)
    store = dict(settings=settings, dataset=diagnostics.dataset(), models={})
    status, references = {}, {}
    for spec in specs:
        try:
            _model(config, spec, store, workers, references)
            errors = store['models'][spec.label]['errors']
            status[spec.name] = 'complete' if not errors else f'errors: {sorted(errors)}'
        except Exception as exc:
            traceback.print_exc()
            status[spec.name] = f'failed: {type(exc).__name__}: {exc}'
    store['kendall_w'] = concordance(references)
    ready = [spec for spec in specs if spec.label in references]
    try:
        store['guttman'] = guttman.run(config, ready, config.evaluate.permutations,
                                       config.evaluate.seed) if ready else None
    except Exception as exc:
        traceback.print_exc()
        store['guttman'] = None
        status['guttman'] = f'failed: {type(exc).__name__}: {exc}'
    written = sections.write(store, config.output_dir / 'manuscript')
    log(f'wrote {len(written)} section folders under {config.output_dir / "manuscript"}')
    return status

