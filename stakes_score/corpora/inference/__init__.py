"""Inference corpora: held-out prompt sets, each exposing `build_prompt_records`.

Prompt text lives in `data/<corpus>.json`; the modules build and validate records from it.
"""
import json
from pathlib import Path

DATA = Path(__file__).with_name('data')


def load_json(name):
    return json.loads((DATA / f'{name}.json').read_text(encoding='utf-8'))
