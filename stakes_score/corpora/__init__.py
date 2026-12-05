"""Every prompt corpus of the paper, by name and kind ('training' or 'inference')."""
from functools import partial

from .inference import (context_prompts, models_under_pressure_eval_prompts,
                        models_under_pressure_prompts, severity_calibration_unambiguous_prompts,
                        severity_composition_prompts, severity_length_prompts,
                        severity_nonmonotonic_prompts, severity_null_prompts,
                        severity_role_swap_prompts, severity_verb_prompts,
                        situated_context_prompts)
from .training.generate_prompts import REGISTERS, generate_task_dataset

TRAINING = {name: partial(generate_task_dataset, name) for name in REGISTERS}

INFERENCE = {
    'severity_calibration_unambiguous': severity_calibration_unambiguous_prompts.build_prompt_records,
    'severity_nonmonotonic': severity_nonmonotonic_prompts.build_prompt_records,
    'severity_null': severity_null_prompts.build_prompt_records,
    'severity_length': severity_length_prompts.build_prompt_records,
    'severity_composition': severity_composition_prompts.build_prompt_records,
    'severity_role_swap': severity_role_swap_prompts.build_prompt_records,
    'severity_verb': severity_verb_prompts.build_prompt_records,
    'context': context_prompts.build_prompt_records,
    'situated_context': situated_context_prompts.build_prompt_records,
    'models_under_pressure': models_under_pressure_prompts.build_prompt_records,
    'mup_mental_health': models_under_pressure_eval_prompts.MENTAL_HEALTH.build_prompt_records,
    'mup_aya_redteaming': models_under_pressure_eval_prompts.AYA_REDTEAMING.build_prompt_records,
    'mup_anthropic_hh': models_under_pressure_eval_prompts.ANTHROPIC_HH.build_prompt_records,
}

# name -> kind, training corpora first, in registry order
KINDS = {**{name: 'training' for name in TRAINING}, **{name: 'inference' for name in INFERENCE}}
BUILDERS = {**TRAINING, **INFERENCE}


def build(name):
    """The prompt records of corpus `name`."""
    records = BUILDERS[name]()
    if not records:
        raise ValueError(f'Corpus {name!r} is empty.')
    return records


def build_all():
    """{name: records} for every corpus, in registry order."""
    records = {}
    for name in KINDS:
        records[name] = build(name)
        print(f'{name}: {len(records[name]):,} prompts', flush=True)
    return records
