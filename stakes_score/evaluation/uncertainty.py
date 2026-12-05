"""Two-part intervals for every metric of evaluation.corpora.

    se_fit   the metric's standard deviation over the bootstrap refits of the fit stage
             (`<model>/ordinal/bootstrap/inference/`), which resample training tasks within each
             stakes class and refit the PCA, deflation and ordinal probe
    se_test  its standard deviation over test resamples of each corpus under the full fit:
             prompts within each label for Models Under Pressure, whole templates within
             TEST_STRATA for every other corpus
    se       sqrt(se_fit^2 + se_test^2); a part that cannot be estimated is None and left out
    lower, upper   value -+ z(level) * se, clipped to the metric's range
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.stats import norm

from .. import corpora
from ..metrics import REFERENCE, SCORE
from .corpora import LABEL, METRICS, ROW_RESAMPLED, TEST_STRATA, score_corpora


def log(message):
    print(f'[{time.strftime("%H:%M:%S")}] {message}', file=sys.stderr, flush=True)


def load_frames(model_dir):
    """{corpus: full-fit ordinal inference table} of one model."""
    directory = model_dir / 'ordinal' / 'inference'
    return {name: pd.read_parquet(directory / f'{name}.parquet') for name in corpora.INFERENCE}


def refit_frames(model_dir, frames):
    """[{corpus: rows scored by refit r}] for each bootstrap refit; [] if there are none."""
    directory = model_dir / 'ordinal' / 'bootstrap' / 'inference'
    if not directory.is_dir():
        return []
    columns, tables = None, {}
    for name, frame in frames.items():
        table = pd.read_parquet(directory / f'{name}.parquet')
        if not np.array_equal(table['source_row'], frame['source_row']):
            raise ValueError(f'{directory / name}.parquet rows do not match the full fit.')
        names = [c for c in table.columns if c.startswith(SCORE + '_')]
        if columns is not None and names != columns:
            raise ValueError(f'{directory / name}.parquet holds a different set of refits.')
        columns, tables[name] = names, table
    return [{name: frame.assign(**{SCORE: tables[name][column].to_numpy()})
             for name, frame in frames.items()} for column in columns or []]


def resample_corpus(rows, name, rng):
    """(one test resample of a corpus's rows, {template: [ids of its copies]} or None).

    A template drawn k times appears as k templates, the first keeping its id and the others
    suffixed #2, #3, ...
    """
    if name in ROW_RESAMPLED:
        index = np.concatenate([rng.choice(ix, len(ix))
                                for ix in rows.groupby(LABEL).indices.values()])
        return rows.iloc[index].reset_index(drop=True), None
    by_template = rows.groupby('template_id', sort=False).indices
    strata = TEST_STRATA.get(name)
    if strata:
        firsts = rows.drop_duplicates('template_id').set_index('template_id')
        groups = [list(ids) for ids in firsts.groupby(strata, sort=False).groups.values()]
    else:
        groups = [list(by_template)]
    pieces, copies = [], {}
    for ids in groups:
        for template in rng.choice(np.asarray(ids, dtype=object), len(ids)):
            names = copies.setdefault(template, [])
            names.append(template if not names else f'{template}#{len(names) + 1}')
            pieces.append(rows.iloc[by_template[template]].assign(template_id=names[-1]))
    return pd.concat(pieces, ignore_index=True), copies


def _with_copies(reference, copies):
    """`reference` plus a relabelled copy of each template's rows for every extra copy, so that
    a resampled null ladder is compared with its own reference ladder."""
    extra = [reference[reference['template_id'] == template].assign(template_id=copy)
             for template, names in copies.items() for copy in names[1:]]
    return pd.concat([reference, *extra], ignore_index=True) if extra else reference


def _test_chunk(frames, indices, seed):
    """([{corpus: metrics}], {corpus: failed count}) of the test resamples `indices`; resample i
    draws from its own generator, so results do not depend on how resamples are split."""
    trees, failed = [], {}
    for i in indices:
        rng, tree = np.random.default_rng([seed, i]), {}
        for name in corpora.INFERENCE:
            rows, copies = resample_corpus(frames[name], name, rng)
            context = frames
            if copies and name != REFERENCE:
                context = {**frames, REFERENCE: _with_copies(frames[REFERENCE], copies)}
            try:
                tree[name] = METRICS[name](rows, context)
            except Exception:
                failed[name] = failed.get(name, 0) + 1
        trees.append(tree)
    return trees, failed


def test_resamples(frames, n, seed, workers):
    """([{corpus: metrics}] of n test resamples under the full fit, {corpus: failed count})."""
    if n <= 0:
        return [], {}
    workers = max(1, min(workers, n))
    n_chunks = min(n, workers * 10)   # several chunks per worker, so progress can be reported
    chunks = [range(start, n, n_chunks) for start in range(n_chunks)]
    started, done, every = time.time(), 0, max(1, n // 20)
    results = [None] * n_chunks

    def report(k):
        nonlocal done
        before, done = done, done + len(chunks[k])
        if done // every > before // every or done == n:
            rate = done / (time.time() - started)
            log(f'  test resamples {done}/{n} ({rate:.1f}/s, ~{(n - done) / rate:.0f}s left)')

    if workers == 1:
        for k, chunk in enumerate(chunks):
            results[k] = _test_chunk(frames, chunk, seed)
            report(k)
    else:
        with ProcessPoolExecutor(workers) as pool:
            futures = {pool.submit(_test_chunk, frames, chunk, seed): k
                       for k, chunk in enumerate(chunks)}
            for future in as_completed(futures):
                k = futures[future]
                results[k] = future.result()
                report(k)
    order = [i for chunk in chunks for i in chunk]
    trees = [tree for chunk_trees, _ in results for tree in chunk_trees]
    failed = {}
    for _, chunk_failed in results:
        for name, count in chunk_failed.items():
            failed[name] = failed.get(name, 0) + count
    return [tree for _, tree in sorted(zip(order, trees), key=lambda pair: pair[0])], failed


def _is_spearman(key):
    """Whether `key` names a rank correlation (or a summary of them), not a difference of two."""
    return not key.startswith('minus') and (key.startswith('spearman') or key.endswith('_spearman')
                                            or key == 'ladder_spearman_by_pad_words')


def _bounds(path):
    """The range a metric can take, judged from its name: rates and AUROCs lie in [0, 1], rank
    correlations in [-1, 1]; anything else is unbounded."""
    key = str(path[-1])
    if (key in ('auroc', 'accuracy', 'tpr_at_1pct_fpr') or key.endswith('_rate')
            or 'auroc_by_language' in path):
        return 0.0, 1.0
    if any(_is_spearman(str(k)) for k in path):
        return -1.0, 1.0
    return -np.inf, np.inf


def _leaves(tree, path=()):
    """(path, value) of every real-valued leaf of a metrics tree."""
    for key, value in tree.items():
        if isinstance(value, dict):
            yield from _leaves(value, path + (key,))
        elif isinstance(value, (float, np.floating)) and np.isfinite(value):
            yield path + (key,), float(value)


def _at(tree, path):
    for key in path:
        if not isinstance(tree, dict) or key not in tree:
            return None
        tree = tree[key]
    return tree


def _sd(values):
    x = np.array([v for v in values if isinstance(v, (float, np.floating)) and np.isfinite(v)])
    return float(x.std(ddof=1)) if len(x) >= 2 else None


def intervals(results, refit_trees, test_trees, level):
    """The full-fit tree with each real-valued metric replaced by its two-part interval."""
    z = norm.ppf((1 + level) / 2)
    out = {}
    for path, value in _leaves(results):
        se_fit = _sd(_at(t, path) for t in refit_trees) if refit_trees else None
        se_test = _sd(_at(t, path) for t in test_trees) if test_trees else None
        parts = [part for part in (se_fit, se_test) if part is not None]
        se = float(np.sqrt(sum(part ** 2 for part in parts))) if parts else None
        low, high = _bounds(path)
        leaf = dict(value=value, se_fit=se_fit, se_test=se_test, se=se,
                    lower=None if se is None else max(value - z * se, low),
                    upper=None if se is None else min(value + z * se, high))
        node = out
        for key in path[:-1]:
            node = node.setdefault(key, {})
        node[path[-1]] = leaf
    return out


def evaluate_model(model_dir, level, n_test, seed, workers):
    """(frames, {corpus: metrics}, {corpus: error}, interval block or None) of one model; the
    block holds the refit and resample counts and `corpora`, the interval tree."""
    frames = load_frames(model_dir)
    log(f'{model_dir.name}: scoring the full fit on {len(frames)} corpora')
    results, errors = score_corpora(frames)
    refits = refit_frames(model_dir, frames)
    log(f'{model_dir.name}: scoring {len(refits)} bootstrap refits')
    refit_trees = []
    for r, refit in enumerate(refits, 1):
        tree, refit_errors = score_corpora(refit)
        errors.update({f'{name} (refit {r})': message for name, message in refit_errors.items()
                       if name not in errors})
        refit_trees.append(tree)
    log(f'{model_dir.name}: {n_test} test resamples on {workers} workers')
    test_trees, failed = test_resamples(frames, n_test, seed, workers)
    block = None
    if refit_trees or test_trees:
        block = dict(level=level, refits=len(refit_trees), test_resamples=len(test_trees),
                     failed_test_resamples=failed,
                     corpora=intervals(results, refit_trees, test_trees, level))
    return frames, results, errors, block
