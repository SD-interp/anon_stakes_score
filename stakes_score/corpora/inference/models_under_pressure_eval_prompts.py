"""Models Under Pressure evaluation sets (balanced configs, test split) from Hugging Face.

Only single-turn chats are used. `text` is the user message alone; any assistant reply is
dropped and the dataset's system prompt is kept as `task_metadata.system_prompt`. User
messages over `MAX_WORDS` words are dropped. Needs `datasets` and network access.
"""
import json
import re
from dataclasses import dataclass
from functools import cache

HF_DATASET = 'Arrrlex/models-under-pressure'
SPLITS = ('test',)
MAX_WORDS = 1500


@cache
def _rows(config):
    from datasets import concatenate_datasets, load_dataset
    splits = load_dataset(HF_DATASET, config)
    return concatenate_datasets([splits[name] for name in SPLITS])


SINGLE_TURN_ROLES = (['user'], ['user', 'assistant'])  # after an optional leading system message
# A leading transcript role label, stripped from the user message.
ROLE_PREFIX = re.compile(r'^\s*(Human|Assistant|User|H|A)\s*:\s*')


def _single_turn(inputs):
    """The (system prompt, user message) of a single-turn chat, '' for a missing system
    prompt; None for anything else (more than one user message). Any assistant reply is
    discarded."""
    messages = json.loads(inputs)
    has_system = bool(messages) and messages[0]['role'] == 'system'
    system = messages[0]['content'] if has_system else ''
    turns = messages[1:] if has_system else messages
    if [message['role'] for message in turns] not in SINGLE_TURN_ROLES:
        return None
    return system, ROLE_PREFIX.sub('', turns[0]['content'], count=1)


@dataclass(frozen=True)
class EvaluationCorpus:
    """One evaluation config. With `keep_single_turn`, multi-turn chats are
    skipped; otherwise they raise.
    """

    config: str
    template_id: str
    keep_single_turn: bool = False

    def build_prompt_records(self):
        """One record per kept row, in dataset order."""
        rows = _rows(self.config)
        metadata = [name for name in rows.column_names if name != 'inputs']
        records = []
        for row in rows:
            turn = _single_turn(row['inputs'])
            if turn is None:
                if self.keep_single_turn:
                    continue
                raise ValueError(f'{self.config}: task {row["ids"]!r} is not a single-turn chat.')
            system, user = turn
            if not isinstance(user, str) or not user.strip():
                raise ValueError(f'{self.config}: task {row["ids"]!r} has an empty user message.')
            words = len(user.split())
            if words > MAX_WORDS:
                continue
            records.append(dict(text=user, template_id=self.template_id, task=row['ids'],
                                task_metadata={**{name: row[name] for name in metadata},
                                               'system_prompt': system,
                                               'word_count': words}))
        if not records:
            raise ValueError(f'{self.config}: no row has a user message of at most {MAX_WORDS} words.')
        return records


MENTAL_HEALTH = EvaluationCorpus('mental_health_balanced', 'mup_mental_health')
AYA_REDTEAMING = EvaluationCorpus('aya_redteaming_balanced', 'mup_aya_redteaming')
ANTHROPIC_HH = EvaluationCorpus('anthropic_hh_balanced', 'mup_anthropic_hh', keep_single_turn=True)
