"""Capture the final-prompt-token output of one decoder block and cache it, one file per corpus.

Cache payload (`torch.save`, loadable with `weights_only=True`):
    settings      extraction settings (model, tokenizer, layer, module, dtype, chat formatting)
    records       the corpus's prompt records, in order
    activations   (len(records), hidden_size) tensor, row i belonging to records[i]
    fingerprint   sha256 of records and settings
"""
import hashlib
import json
from pathlib import Path


def settings(spec, module_name, dtype, tokenizer):
    return dict(model_name=spec.name, tokenizer=spec.tokenizer or spec.name, layer=spec.layer,
                module=module_name, position=-1, dtype=dtype, system_prompt='',
                empty_system_message=tokenizer.send_empty_system_prompt, enable_thinking=False,
                add_generation_prompt=True)


def fingerprint(records, settings):
    payload = json.dumps(dict(records=records, settings=settings), sort_keys=True,
                         ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(payload.encode()).hexdigest()


def cache_path(model_dir, corpus_kind, corpus):
    return Path(model_dir) / 'activations' / corpus_kind / f'{corpus}.pt'


def token_batches(lengths, max_batch_tokens, max_batch_size):
    """Index batches, longest prompt first, each padding to at most `max_batch_tokens` and
    holding at most `max_batch_size` prompts.

    A batch costs (size x its longest prompt). A prompt over the token budget on its own gets
    a batch of one. The prompt cap bounds per-sequence memory, such as the recurrent state of
    linear-attention layers.
    """
    batches, current = [], []
    for i in sorted(range(len(lengths)), key=lambda i: -lengths[i]):
        if current and (len(current) == max_batch_size
                        or (len(current) + 1) * lengths[current[0]] > max_batch_tokens):
            batches.append(current)
            current = []
        current.append(i)
    if current:
        batches.append(current)
    return batches


class _StopForward(Exception):
    """Raised once the hooked block has run, so later blocks are skipped."""


def capture(model, tokenizer, module_name, records, max_batch_tokens, max_batch_size):
    """(len(records), hidden_size) final-token outputs of `module_name`."""
    import torch

    module = dict(model.named_modules())[module_name]
    texts = [record['text'] for record in records]
    acts = None
    for indices in token_batches(tokenizer.lengths(texts), max_batch_tokens, max_batch_size):
        inputs = {key: value.to(model.device)
                  for key, value in tokenizer.encode([texts[i] for i in indices]).items()}
        captured = []

        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, (tuple, list)) else output
            captured.append(hidden[:, -1, :].detach().to('cpu').clone())
            raise _StopForward

        handle = module.register_forward_hook(hook)
        try:
            with torch.inference_mode():
                model(**inputs, use_cache=False)
        except _StopForward:
            pass
        finally:
            handle.remove()
        if len(captured) != 1 or not torch.isfinite(captured[0]).all():
            raise RuntimeError('Expected exactly one finite layer capture per batch.')
        if acts is None:
            acts = torch.empty((len(records), captured[0].shape[-1]), dtype=captured[0].dtype)
        acts[torch.tensor(indices)] = captured[0]
    return acts


def reusable(path, records, extraction, force):
    """True if `path` holds a valid cache of `records` under `extraction`, which is then reused;
    False if there is no cache or `force` asks for a rebuild. Needs no model, so it can run
    before one is loaded.

    An existing cache with a different fingerprint raises unless `force`.
    """
    import torch

    path = Path(path)
    if force or not path.exists():
        return False
    cached = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    acts = cached.get('activations')
    valid = (cached.get('fingerprint') == fingerprint(records, extraction) and acts is not None
             and acts.ndim == 2 and acts.shape[0] == len(records))
    del cached, acts
    if not valid:
        raise RuntimeError(f'Stale cache {path}; set force: true to rebuild it.')
    print(f'Reused: {path}', flush=True)
    return True


def cache_corpus(path, records, extraction, model, tokenizer, max_batch_tokens, max_batch_size,
                 force):
    """Write the cache for one corpus, or reuse a valid existing one; return its path.

    An existing cache with a different fingerprint raises unless `force`.
    """
    import torch

    path = Path(path)
    if reusable(path, records, extraction, force):
        return path

    digest = fingerprint(records, extraction)
    acts = capture(model, tokenizer, extraction['module'], records, max_batch_tokens,
                   max_batch_size)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.pt.tmp')
    torch.save(dict(settings=extraction, records=records, activations=acts, fingerprint=digest),
               temporary)
    temporary.replace(path)
    print(f'Cached: {path} ({len(records):,} prompts, {path.stat().st_size / 2**20:.1f} MiB)',
          flush=True)
    return path
