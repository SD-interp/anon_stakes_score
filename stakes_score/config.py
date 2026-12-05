"""Load and validate config.yaml."""
from dataclasses import dataclass, replace
from pathlib import Path

import yaml


@dataclass(frozen=True)
class CacheConfig:
    max_batch_tokens: int
    max_batch_size: int
    delete_weights: bool
    force: bool


@dataclass(frozen=True)
class FitConfig:
    pca_components: int
    min_between_task: float
    deflation_shrinkage: float
    bcpc_components: int
    curve_degree: tuple[int, ...]       # one per BCPC
    curve_smoothing: tuple[float, ...]  # one per BCPC
    curve_extension: str                # 'polynomial' or 'ray': the curve past the end centroids
    readout_shrinkage: float
    readout_iterations: int
    ordinal_exclude_tasks: tuple[str, ...]  # scored, but left out of the ordinal probe's fits
    bootstrap_replicates: int           # 0: no bootstrap refits
    bootstrap_seed: int


@dataclass(frozen=True)
class EvaluateConfig:
    test_resamples: int                 # 0: no test resamples
    level: float                        # confidence level of the intervals
    seed: int                           # seed of the test resamples and the permutations
    permutations: int                   # label permutations per model, Guttman control
    variants: bool                      # the Bayesian and fixed-k bootstrap check
    workers: int | None                 # processes for the test resamples; None: every CPU


@dataclass(frozen=True)
class Config:
    output_dir: Path
    hf_cache_dir: Path | None
    cache: CacheConfig
    fit: FitConfig
    evaluate: EvaluateConfig

    def model_dir(self, spec):
        return self.output_dir / spec.slug

    def without_bootstrap(self):
        """No bootstrap refits, test resamples or bootstrap variants: no intervals."""
        return replace(self, fit=replace(self.fit, bootstrap_replicates=0),
                       evaluate=replace(self.evaluate, test_resamples=0, variants=False))


KEYS = {'output_dir', 'hf_cache_dir', 'cache', 'fit', 'evaluate'}
EVALUATE_KEYS = {'test_resamples', 'level', 'seed', 'permutations', 'variants', 'workers'}
CACHE_KEYS = {'max_batch_tokens', 'max_batch_size', 'delete_weights', 'force'}
FIT_KEYS = {'pca_components', 'deflation', 'bcpc', 'ordinal', 'bootstrap'}
DEFLATION_KEYS = {'min_between_task', 'shrinkage'}
BCPC_KEYS = {'components', 'curve_degree', 'smoothing', 'extension', 'readout_shrinkage',
             'readout_iterations'}
ORDINAL_KEYS = {'exclude_tasks'}
BOOTSTRAP_KEYS = {'replicates', 'seed'}
CURVE_EXTENSIONS = ('polynomial', 'ray')
MAX_BCPC = 6           # one fewer than the stakes classes
MAX_CURVE_DEGREE = 5   # the curve is fitted to 7 centroids


def _check_keys(mapping, required, where):
    if not isinstance(mapping, dict):
        raise ValueError(f'{where} must be a mapping.')
    unknown, missing = set(mapping) - required, required - set(mapping)
    if unknown or missing:
        raise ValueError(f'{where}: unknown keys {sorted(unknown)}, missing keys {sorted(missing)}.')


def _positive_int(value, where):
    if type(value) is not int or value < 1:
        raise ValueError(f'{where} must be a positive integer.')
    return value


def _nonnegative_int(value, where):
    if type(value) is not int or value < 0:
        raise ValueError(f'{where} must be a nonnegative integer.')
    return value


def _number(value, where, low, high=float('inf'), low_open=False):
    if (type(value) not in (int, float) or value > high
            or (value <= low if low_open else value < low)):
        raise ValueError(f'{where} must be a number in {"(" if low_open else "["}{low}, {high}].')
    return float(value)


def _bool(value, where):
    if type(value) is not bool:
        raise ValueError(f'{where} must be true or false.')
    return value


def _path(value, where, base):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{where} must be a nonempty path.')
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def _str_list(value, where):
    if value is None:
        return ()
    if (not isinstance(value, list) or len(set(value)) != len(value)
            or not all(isinstance(v, str) and v.strip() for v in value)):
        raise ValueError(f'{where} must be a list of distinct nonempty strings.')
    return tuple(value)


def _per_bcpc(value, components, where):
    """`value` as one entry per BCPC: a scalar is used for all of them."""
    if not isinstance(value, list):
        return [value] * components
    if len(value) != components:
        raise ValueError(f'{where} must be one value or a list of {components}, one per BCPC.')
    return value


def _cache(raw):
    _check_keys(raw, CACHE_KEYS, 'cache')
    return CacheConfig(
        max_batch_tokens=_positive_int(raw['max_batch_tokens'], 'cache.max_batch_tokens'),
        max_batch_size=_positive_int(raw['max_batch_size'], 'cache.max_batch_size'),
        delete_weights=_bool(raw['delete_weights'], 'cache.delete_weights'),
        force=_bool(raw['force'], 'cache.force'),
    )


def _fit(raw):
    _check_keys(raw, FIT_KEYS, 'fit')
    for name, keys in (('deflation', DEFLATION_KEYS), ('bcpc', BCPC_KEYS),
                       ('ordinal', ORDINAL_KEYS), ('bootstrap', BOOTSTRAP_KEYS)):
        _check_keys(raw[name], keys, f'fit.{name}')
    deflation, bcpc, bootstrap = raw['deflation'], raw['bcpc'], raw['bootstrap']

    components = _positive_int(bcpc['components'], 'fit.bcpc.components')
    if components > MAX_BCPC:
        raise ValueError(f'fit.bcpc.components must be at most {MAX_BCPC}, one fewer than the '
                         'stakes classes.')
    curve_degree = tuple(_positive_int(d, 'fit.bcpc.curve_degree') for d in
                         _per_bcpc(bcpc['curve_degree'], components, 'fit.bcpc.curve_degree'))
    if max(curve_degree) > MAX_CURVE_DEGREE:
        raise ValueError(f'fit.bcpc.curve_degree must be at most {MAX_CURVE_DEGREE}: the curve '
                         'is fitted to 7 centroids.')
    curve_smoothing = tuple(_number(v, 'fit.bcpc.smoothing', 0) for v in
                            _per_bcpc(bcpc['smoothing'], components, 'fit.bcpc.smoothing'))
    if bcpc['extension'] not in CURVE_EXTENSIONS:
        raise ValueError(f'fit.bcpc.extension must be one of {CURVE_EXTENSIONS}.')
    replicates = _nonnegative_int(bootstrap['replicates'], 'fit.bootstrap.replicates')
    if replicates == 1:
        raise ValueError('fit.bootstrap.replicates must be 0 (off) or at least 2.')

    return FitConfig(
        pca_components=_positive_int(raw['pca_components'], 'fit.pca_components'),
        min_between_task=_number(deflation['min_between_task'], 'fit.deflation.min_between_task',
                                 0, 1, low_open=True),
        deflation_shrinkage=_number(deflation['shrinkage'], 'fit.deflation.shrinkage', 0),
        bcpc_components=components,
        curve_degree=curve_degree,
        curve_smoothing=curve_smoothing,
        curve_extension=bcpc['extension'],
        readout_shrinkage=_number(bcpc['readout_shrinkage'], 'fit.bcpc.readout_shrinkage', 0, 1,
                                  low_open=True),
        readout_iterations=_positive_int(bcpc['readout_iterations'],
                                         'fit.bcpc.readout_iterations'),
        ordinal_exclude_tasks=_str_list(raw['ordinal']['exclude_tasks'],
                                        'fit.ordinal.exclude_tasks'),
        bootstrap_replicates=replicates,
        bootstrap_seed=_nonnegative_int(bootstrap['seed'], 'fit.bootstrap.seed'),
    )


def _evaluate(raw):
    _check_keys(raw, EVALUATE_KEYS, 'evaluate')
    test_resamples = _nonnegative_int(raw['test_resamples'], 'evaluate.test_resamples')
    if test_resamples == 1:
        raise ValueError('evaluate.test_resamples must be 0 (off) or at least 2.')
    workers = raw['workers']
    return EvaluateConfig(
        test_resamples=test_resamples,
        level=_number(raw['level'], 'evaluate.level', 0, 1, low_open=True),
        seed=_nonnegative_int(raw['seed'], 'evaluate.seed'),
        permutations=_positive_int(raw['permutations'], 'evaluate.permutations'),
        variants=_bool(raw['variants'], 'evaluate.variants'),
        workers=None if workers is None else _positive_int(workers, 'evaluate.workers'),
    )


def load_config(path):
    """Parse `path` into a Config. Relative paths resolve against the config file's folder."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding='utf-8'))
    _check_keys(raw, KEYS, str(path))
    base = path.resolve().parent
    return Config(
        output_dir=_path(raw['output_dir'], 'output_dir', base),
        hf_cache_dir=(None if raw['hf_cache_dir'] is None
                      else _path(raw['hf_cache_dir'], 'hf_cache_dir', base)),
        cache=_cache(raw['cache']),
        fit=_fit(raw['fit']),
        evaluate=_evaluate(raw['evaluate']),
    )
