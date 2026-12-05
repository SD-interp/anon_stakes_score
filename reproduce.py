"""Reproduce the paper's results.

    python reproduce.py                      # uses config.yaml beside this file
    python reproduce.py --config my.yaml
    python reproduce.py --skip-cache         # load no model; refit from an earlier run's caches
    python reproduce.py --skip-bootstrap     # no bootstrap refits or resamples, so no intervals
    python reproduce.py --skip-qwen-kernels  # do not install Qwen3.8's kernels; it runs slower

Stages:
    1. cache      final-prompt-token activations of every model on every corpus
    2. fit        PCA, deflation, BCPC and the ordinal stakes readout of every model, with
                  bootstrap refits on task resamples unless skipped
    3. evaluate   every value the manuscript reports, computed once, and written to one folder
                  per section: <output_dir>/manuscript/<section>/values.json
    4. figures    every figure the manuscript shows, drawn from the fits, in the folder of the
                  section that includes it: <output_dir>/manuscript/<section>/<figure>.pdf

Outputs go under `output_dir` of the config, one folder per model. Finished caches are
reused, so an interrupted run resumes where it stopped; a model whose caches are all finished
is not loaded, so its weights are not downloaded again. No activation caches or fits are
shipped, only the manuscript's values and figures under artifacts/manuscript, so the first
run must cache (stage 1); --skip-cache then reruns stages 2-4 from those caches. A model whose caching fails is not
fitted, and one whose fit fails is neither evaluated nor drawn. The exit status is nonzero if
any model failed at any stage, or any figure could not be drawn.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--config', type=Path, default=ROOT / 'config.yaml',
                        help='path to a .yaml config (default: config.yaml)')
    parser.add_argument('--skip-cache', action='store_true',
                        help='load no model: fit every model whose cache files from an earlier '
                             'run all exist in output_dir (none are shipped)')
    parser.add_argument('--skip-bootstrap', action='store_true',
                        help='no bootstrap refits, test resamples or bootstrap variants')
    parser.add_argument('--skip-qwen-kernels', action='store_true',
                        help="do not pip-install Qwen3.8's linear-attention kernels "
                             '(flash-linear-attention, causal-conv1d); Qwen3.8 then runs on the '
                             'slower PyTorch fallback')
    args = parser.parse_args(argv)
    if not args.config.is_file():
        parser.error(f'no such file: {args.config}')

    # Kernels go in before anything imports transformers, which caches their availability.
    from stakes_score import models
    # Not needed when no model runs (--skip-cache), or when the user opts out.
    if not (args.skip_cache or args.skip_qwen_kernels):
        try:
            models.ensure_kernels(models.MODELS)
        except Exception as exc:
            parser.exit(1, f'\nInstalling the Qwen3.8 kernels failed: {type(exc).__name__}: '
                           f'{exc}\nRerun with --skip-qwen-kernels to run Qwen3.8 on the slower '
                           'PyTorch fallback instead.\n')

    from stakes_score import cache, evaluation, figures, fit
    from stakes_score.config import load_config

    config = load_config(args.config)
    if args.skip_bootstrap:
        config = config.without_bootstrap()

    if args.skip_cache:
        print('== Stage 1: skipped; using the existing caches ==', flush=True)
        cached = cache.existing(config)
    else:
        print('== Stage 1: caching activations ==', flush=True)
        cached = cache.run(config)

    print('\n== Stage 2: fitting the stakes readout ==', flush=True)
    # A failed weight cleanup ('complete; weight cleanup failed: ...') still leaves the caches.
    ready = [spec for spec in models.MODELS if cached[spec.name].startswith('complete')]
    fitted = fit.run(config, ready)

    ready = [spec for spec in ready if fitted[spec.name] == 'complete']
    if ready:
        print('\n== Stage 3: evaluating ==', flush=True)
        evaluated = evaluation.run(config, ready, config.evaluate.workers or os.cpu_count() or 1)

        print('\n== Stage 4: drawing the figures ==', flush=True)
        drawn = figures.run(config, ready)
    else:
        # Evaluating without a fit would overwrite <output_dir>/manuscript with null values.
        print(f'\n== Stages 3 and 4: not run ==\n{_why_nothing_fitted(fitted, args.skip_cache)}\n'
              f'The values and figures already in {config.output_dir / "manuscript"} were left '
              'unchanged.', flush=True)
        evaluated, drawn = {}, None

    print('\nSummary:')
    status = {}
    for spec in models.MODELS:
        if spec.name in evaluated:
            status[spec.name] = f'evaluate {evaluated[spec.name]}'
        elif spec.name in fitted:
            status[spec.name] = f'fit {fitted[spec.name]}'
        else:
            status[spec.name] = f'cache {cached[spec.name]}'
        print(f'  {spec.name}: {status[spec.name]}')
    if 'guttman' in evaluated:
        status['guttman'] = f'evaluate {evaluated["guttman"]}'
        print(f'  guttman analyses: {status["guttman"]}')
    if drawn is None:
        print('  figures: not drawn')
        return 1
    undrawn = {name: outcome for name, outcome in drawn.items() if outcome != 'complete'}
    print(f'  figures: {len(drawn) - len(undrawn)} of {len(drawn)} drawn')
    for name, outcome in undrawn.items():
        print(f'    {name}: {outcome}')
    complete = all(outcome == 'evaluate complete' for outcome in status.values())
    return 0 if complete and not undrawn else 1


def _why_nothing_fitted(fitted, skip_cache):
    """Why no model reached stage 3: no complete caches, or every fit failed."""
    if fitted:
        return 'Every model failed to fit (see the errors above and the summary below).'
    if skip_cache:
        return ('No model has a complete set of activation caches in output_dir. --skip-cache '
                'only refits from the caches of an earlier run, and none are shipped: run '
                'without --skip-cache to compute them (this needs the models and a GPU).')
    return ('Caching did not complete for any model (see the errors above and the summary '
            'below), so there was nothing to fit.')


if __name__ == '__main__':
    sys.exit(main())
