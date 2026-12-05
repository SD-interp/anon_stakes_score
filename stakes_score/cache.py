"""Stage 1: cache activations for every model and corpus.

Per model, under `<output_dir>/<model slug>/`:
    activations/{training,inference}/<corpus>.pt   one activation cache per corpus
    activations/model.json                         the model's name, cached layer and layer count

Models run in order, each loaded at most once. Before a model is loaded, its existing caches are
checked against their fingerprints, which need only the model's config and tokenizer. A model
whose caches are all present and valid is not loaded, so its weights are not downloaded again
when an interrupted run resumes. A failed model does not stop later ones.
"""
import json
import traceback

from . import activations, corpora, models


def run_model(config, spec, records):
    model_config = models.load_config(spec, config.hf_cache_dir)
    layers = models.num_layers(model_config)
    if not spec.layer < layers:
        raise ValueError(f'{spec.name}: layer {spec.layer} is outside [0, {layers}).')
    model_dir = config.model_dir(spec)
    info = model_dir / 'activations' / 'model.json'
    info.parent.mkdir(parents=True, exist_ok=True)
    info.write_text(json.dumps(dict(name=spec.name, layer=spec.layer, num_layers=layers), indent=2),
                    encoding='utf-8')

    tokenizer = models.load_tokenizer(spec, model_config, config.hf_cache_dir)
    dtype = models.activation_dtype()
    print(f'\n=== {spec.name}: layer {spec.layer} of {layers} ===', flush=True)
    try:
        module_name = models.layer_module_name_without_weights(model_config, spec.layer)
    except Exception as exc:
        # Without the module name the caches cannot be checked before loading the model;
        # cache_corpus still checks each one once the model is loaded.
        print(f'WARNING: could not build {spec.name} without its weights '
              f'({type(exc).__name__}: {exc}); loading it to check the caches.', flush=True)
        module_name = None
    if module_name is None:
        pending = list(corpora.KINDS.items())
    else:
        extraction = activations.settings(spec, module_name, dtype, tokenizer)
        pending = [(name, kind) for name, kind in corpora.KINDS.items()
                   if not activations.reusable(activations.cache_path(model_dir, kind, name),
                                               records[name], extraction, config.cache.force)]
        if not pending:
            print(f'All {len(corpora.KINDS)} caches are present and valid; '
                  f'{spec.name} is not loaded.', flush=True)
            del tokenizer
            return

    model = None
    try:
        model = models.load_model(spec, model_config, config.hf_cache_dir)
        loaded_name = models.layer_module_name(model, spec.layer)
        if module_name is not None and loaded_name != module_name:
            raise RuntimeError(f'{spec.name}: layer {spec.layer} is {loaded_name} in the loaded '
                               f'model but {module_name} in the model built without weights.')
        print(f'Loaded {spec.name} to cache {len(pending)} corpora; layer module {loaded_name}',
              flush=True)
        models.report_placement(model)
        extraction = activations.settings(spec, loaded_name, dtype, tokenizer)
        for name, kind in pending:
            path = activations.cache_path(model_dir, kind, name)
            activations.cache_corpus(path, records[name], extraction, model, tokenizer,
                                     config.cache.max_batch_tokens, config.cache.max_batch_size,
                                     config.cache.force)
            models.free_memory()
    finally:
        del model, tokenizer
        models.free_memory()


def existing(config):
    """{model name: outcome} without loading any model: 'complete' if every corpus has a cache
    file, else the missing ones. Fingerprints are not checked, since that needs the tokenizer."""
    status = {}
    for spec in models.MODELS:
        missing = [name for name, kind in corpora.KINDS.items()
                   if not activations.cache_path(config.model_dir(spec), kind, name).is_file()]
        status[spec.name] = 'complete' if not missing else f'missing caches: {missing}'
    return status


def run(config):
    """Cache every corpus for every model; return {model name: outcome}."""
    records = corpora.build_all()
    status = {}
    for spec in models.MODELS:
        try:
            run_model(config, spec, records)
            status[spec.name] = 'complete'
        except Exception as exc:
            traceback.print_exc()
            status[spec.name] = f'failed: {type(exc).__name__}: {exc}'
        finally:
            if config.cache.delete_weights:
                try:
                    models.delete_weights(spec.name, config.hf_cache_dir)
                except Exception as exc:
                    status[spec.name] = (status.get(spec.name, 'interrupted')
                                         + f'; weight cleanup failed: {exc}')
    return status
