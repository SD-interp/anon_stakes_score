"""The four models of the paper: specs, kernel setup, loading, and weight cleanup."""
import gc
import importlib
import json
import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path


@dataclass(frozen=True)
class Kernel:
    """A pip package that transformers uses as a fast path when it is importable."""
    distribution: str          # pip distribution name
    min_version: str | None    # lowest version transformers accepts, if it checks one
    pip_args: tuple[str, ...]  # extra `pip install` arguments


# Linear-attention kernels used by Qwen3.8. transformers only uses them on CUDA, and falls
# back to a slower PyTorch path when they are missing.
QWEN_KERNELS = (
    Kernel('flash-linear-attention', '0.2.2', ()),
    Kernel('causal-conv1d', None, ('--no-build-isolation',)),
)


@dataclass(frozen=True)
class ModelSpec:
    name: str                         # Hugging Face repo
    layer: int                        # 0-based decoder block cached at the final prompt token
    label: str                        # the model's name in the manuscript
    tokenizer: str | None = None      # repo for the tokenizer and chat template (default: name)
    kernels: tuple[Kernel, ...] = ()  # packages to install before transformers is imported

    @property
    def slug(self):
        """Output folder name: the last path part of the model name, sanitised."""
        return re.sub(r'[^A-Za-z0-9._-]+', '-', self.name.rsplit('/', 1)[-1])


MODELS = (
    ModelSpec('mistralai/Mistral-Small-3.2-24B-Instruct-2506', 28, 'Mistral Small 3.2 24B',
              tokenizer='mistralai/Mistral-Small-3.1-24B-Instruct-2503'),
    ModelSpec('google/gemma-4-31B-it', 42, 'Gemma 4 31B'),
    ModelSpec('Qwen/Qwen3.8-27B', 44, 'Qwen3.8 27B', kernels=QWEN_KERNELS),
    ModelSpec('meta-models/Muse-Glimmer-30B', 36, 'Muse Glimmer 30B'),
)


# ---------------------------------------------------------------------------------------------
# Kernels

def _kernel_installed(kernel):
    try:
        installed = metadata.version(kernel.distribution)
    except metadata.PackageNotFoundError:
        return False
    if kernel.min_version is None:
        return True
    from packaging.version import Version

    return Version(installed) >= Version(kernel.min_version)


def ensure_kernels(specs=MODELS):
    """pip-install every missing kernel the models in `specs` use.

    Must run before transformers is imported: transformers caches whether each kernel is
    available the first time it checks. The kernels need Linux and CUDA; elsewhere they are
    skipped with a warning and transformers uses its PyTorch fallback.
    """
    kernels = list(dict.fromkeys(kernel for spec in specs for kernel in spec.kernels))
    missing = [kernel for kernel in kernels if not _kernel_installed(kernel)]
    if not missing:
        return
    names = ', '.join(kernel.distribution for kernel in missing)

    import torch

    if not sys.platform.startswith('linux') or not torch.cuda.is_available():
        print(f'WARNING: {names} need Linux and CUDA and are not installed; the models that use '
              'them run on the slower PyTorch fallback.', flush=True)
        return
    if 'transformers' in sys.modules:
        raise RuntimeError(f'Install {names} before transformers is imported.')

    for kernel in missing:
        requirement = (kernel.distribution if kernel.min_version is None
                       else f'{kernel.distribution}>={kernel.min_version}')
        print(f'Installing {requirement}', flush=True)
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', *kernel.pip_args,
                               requirement])
    importlib.invalidate_caches()
    still_missing = [kernel.distribution for kernel in missing if not _kernel_installed(kernel)]
    if still_missing:
        raise RuntimeError(f'Installing {", ".join(still_missing)} did not succeed.')


# ---------------------------------------------------------------------------------------------
# Tokenizer

def _cache_dir(hf_cache_dir):
    return None if hf_cache_dir is None else str(hf_cache_dir)


def _chat_messages(text, send_empty_system_prompt):
    system = [{'role': 'system', 'content': ''}] if send_empty_system_prompt else []
    return system + [{'role': 'user', 'content': text}]


class ChatTokenizer:
    """Formats each prompt as one user turn with the generation prompt, then tokenizes.

    An empty system message is sent only if `send_empty_system_prompt`, for templates that
    would otherwise insert a default one. Padding is on the left, so position -1 is the
    final prompt token of every row.
    """

    def __init__(self, tokenizer, send_empty_system_prompt):
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        self.tokenizer = tokenizer
        self.send_empty_system_prompt = send_empty_system_prompt

    def format(self, texts):
        return [self.tokenizer.apply_chat_template(
                    _chat_messages(text, self.send_empty_system_prompt), tokenize=False,
                    add_special_tokens=True, add_generation_prompt=True, enable_thinking=False)
                for text in texts]

    def lengths(self, texts):
        """Token count of each formatted prompt."""
        ids = self.tokenizer(self.format(texts), add_special_tokens=False)['input_ids']
        return [len(row) for row in ids]

    def encode(self, texts):
        """Padded `input_ids` and `attention_mask` tensors."""
        return self.tokenizer(self.format(texts), add_special_tokens=False,
                              return_tensors='pt', padding=True)


def _injects_system_prompt(tokenizer):
    """True if the chat template adds a default system prompt when none is sent."""
    user = [{'role': 'user', 'content': 'x'}]
    options = dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
    without = tokenizer.apply_chat_template(user, **options)
    try:
        empty = tokenizer.apply_chat_template([{'role': 'system', 'content': ''}] + user, **options)
    except Exception:  # templates that reject a system role
        return False
    return len(without) > len(empty)


def load_tokenizer(spec, config, hf_cache_dir):
    """Left-padding ChatTokenizer from `spec.tokenizer` (default: the model repo).

    A missing chat template is read from the repo's chat_template.json.
    """
    from transformers import AutoTokenizer

    cache_dir = _cache_dir(hf_cache_dir)
    source = spec.tokenizer or spec.name
    mistral = config.model_type.startswith('mistral')
    tokenizer = AutoTokenizer.from_pretrained(
        source, use_fast=True, padding_side='left', cache_dir=cache_dir,
        **(dict(fix_mistral_regex=True) if mistral else {}))
    if tokenizer.chat_template is None:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(source, 'chat_template.json', cache_dir=cache_dir)
        tokenizer.chat_template = json.loads(Path(path).read_text(encoding='utf-8'))['chat_template']
    return ChatTokenizer(tokenizer, _injects_system_prompt(tokenizer))


# ---------------------------------------------------------------------------------------------
# Model

def activation_dtype():
    import torch

    if torch.cuda.is_available():
        return 'bfloat16' if torch.cuda.is_bf16_supported() else 'float16'
    return 'float32'


def load_config(spec, hf_cache_dir):
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(spec.name, cache_dir=_cache_dir(hf_cache_dir))


def num_layers(config):
    """Decoder layer count of the text model."""
    value = config.get_text_config().num_hidden_layers
    if type(value) is not int or value < 1:
        raise ValueError('The model config has no positive integer num_hidden_layers.')
    return value


def _model_class(config):
    """AutoModelForMultimodalLM for checkpoints with a separate text config, else
    AutoModelForCausalLM."""
    from transformers import AutoModelForCausalLM, AutoModelForMultimodalLM

    return AutoModelForCausalLM if config.get_text_config() is config else AutoModelForMultimodalLM


def load_model(spec, config, hf_cache_dir):
    """The model, placed with device_map='auto' in `activation_dtype()`. Downloads the weights
    if they are not in the Hugging Face cache."""
    import torch

    return _model_class(config).from_pretrained(
        spec.name, dtype=getattr(torch, activation_dtype()), device_map='auto',
        attn_implementation='sdpa', cache_dir=_cache_dir(hf_cache_dir)).eval()


def layer_module_name(model, layer):
    """Module path of decoder block `layer` of the text model."""
    target = model.get_decoder().layers[layer]
    return next(name for name, module in model.named_modules() if module is target)


def layer_module_name_without_weights(config, layer):
    """`layer_module_name` from the model's structure alone: the model is built from `config`
    on the meta device, so no weights are downloaded or allocated."""
    import torch

    with torch.device('meta'):
        model = _model_class(config).from_config(config)
    try:
        return layer_module_name(model, layer)
    finally:
        del model


def report_placement(model):
    """Print the device placement and warn on CPU or disk offload."""
    placement = getattr(model, 'hf_device_map', None)
    if not placement:
        print(f'Placement: {model.device}', flush=True)
        return
    counts = Counter(str(device) for device in placement.values())
    print('Placement:', ', '.join(f'{device}: {n} modules' for device, n in sorted(counts.items())),
          flush=True)
    offloaded = sorted(device for device in counts if device in ('cpu', 'disk'))
    if offloaded:
        print(f'WARNING: {offloaded} offload in use; every forward pass will be slow.', flush=True)


def free_memory():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def delete_weights(model_name, hf_cache_dir):
    """Remove every cached revision of `model_name` from the Hugging Face download cache."""
    from huggingface_hub import scan_cache_dir

    free_memory()
    if hf_cache_dir is not None and not Path(hf_cache_dir).is_dir():
        return
    cache = scan_cache_dir(hf_cache_dir)
    revisions = [revision.commit_hash for repo in cache.repos
                 if repo.repo_type == 'model' and repo.repo_id == model_name
                 for revision in repo.revisions]
    if not revisions:
        return
    strategy = cache.delete_revisions(*revisions)
    print(f'Deleting {model_name} weights ({strategy.expected_freed_size_str})', flush=True)
    strategy.execute()
