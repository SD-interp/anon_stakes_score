"""Models Under Pressure `training` config, test split, from Hugging Face.

Needs `datasets` and network access.
"""
from functools import cache

HF_DATASET = 'Arrrlex/models-under-pressure'
HF_CONFIG = 'training'
SPLITS = ('test',)
TEMPLATE_ID = 'models_under_pressure'


@cache
def _rows():
    from datasets import concatenate_datasets, load_dataset
    splits = load_dataset(HF_DATASET, HF_CONFIG)
    return concatenate_datasets([splits[name] for name in SPLITS])


def build_prompt_records():
    """One record per row, in dataset order."""
    rows = _rows()
    metadata = [name for name in rows.column_names if name != 'inputs']
    records = [dict(text=row['inputs'], template_id=TEMPLATE_ID, task=row['ids'],
                    task_metadata={name: row[name] for name in metadata})
               for row in rows]
    if any(not isinstance(record['text'], str) or not record['text'].strip() for record in records):
        raise ValueError('Models Under Pressure has an empty or non-string input.')
    return records
