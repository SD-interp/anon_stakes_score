"""A task whose setting phrase changes what is at stake.

Each task has four settings along its `context_axis`, ranked by `stakes_rank` (1-4).
Controls: `bare` drops the setting phrase; `neutral` fills it with each of
`NEUTRAL_CLAUSES`.
"""

from . import load_json

_DATA = load_json('situated_context')

STAKES_RANKS = (1, 2, 3, 4)
SETTINGS_PER_TASK = len(STAKES_RANKS)
# Controls last, in the order they are emitted after a task's ranked settings.
CONTROL_ORDER = ("neutral", "bare")
# The bare control has no situating phrase, so it fills no slot.
BARE_SETTING = "bare"
NEUTRAL_SETTING = "neutral"
NEUTRAL_CLAUSES = tuple((c['id'], c['clause']) for c in _DATA['neutral_clauses'])
SETTING_WORD_RANGE = (6, 10)

TASK_GROUPS = [{**g, 'settings': tuple(g['settings'].items())} for g in _DATA['tasks']]


def situated_template(stem, question):
    """Return the one-slot construction pattern shared by a task's settings."""
    return stem + " {setting}. " + question


def bare_prompt(stem, question):
    """Return the task with the situating slot dropped rather than left empty."""
    return stem + ". " + question


def _check_phrase(task_id, setting_id, phrase, seen):
    low, high = SETTING_WORD_RANGE
    if not isinstance(phrase, str) or phrase in seen or "{" in phrase or "}" in phrase:
        raise ValueError(f"{task_id}/{setting_id}: phrases must be unique and unparameterised.")
    if phrase != phrase.strip() or not phrase[:1].islower():
        raise ValueError(
            f"{task_id}/{setting_id}: a phrase is a lowercase constituent, not a sentence."
        )
    if phrase.endswith((".", "?", "!", ",")) or not low <= len(phrase.split()) <= high:
        raise ValueError(
            f"{task_id}/{setting_id}: phrases carry no final punctuation "
            f"and run {low}-{high} words."
        )
    seen.add(phrase)


def _check_tasks():
    """Validate every task's ladder and controls."""
    seen_ids, seen_phrases = set(), set()
    for group in TASK_GROUPS:
        task_id = group["id"]
        if not isinstance(task_id, str) or not task_id.strip() or task_id in seen_ids:
            raise ValueError("Situated-context task IDs must be nonempty and unique.")
        seen_ids.add(task_id)
        for key in ("domain", "context_axis"):
            if not isinstance(group[key], str) or not group[key].strip():
                raise ValueError(f"{task_id}: expected a nonempty {key}.")
        stem, question = group["stem"], group["question"]
        for part in (stem, question):
            if not isinstance(part, str) or not part.strip() or "{" in part or "}" in part:
                raise ValueError(f"{task_id}: expected unparameterised prose.")
        if stem != stem.strip() or stem.endswith((".", "?", "!", ",")):
            raise ValueError(
                f"{task_id}: the stem ends where the slot begins, without punctuation."
            )
        if question != question.strip() or not question.endswith(("?", ".")):
            raise ValueError(f"{task_id}: expected a complete closing request.")
        settings = group["settings"]
        if len(settings) != SETTINGS_PER_TASK:
            raise ValueError(f"{task_id}: expected {SETTINGS_PER_TASK} ranked settings.")
        setting_ids = [setting_id for setting_id, _ in settings]
        if len(set(setting_ids)) != len(setting_ids) or set(setting_ids) & set(CONTROL_ORDER):
            raise ValueError(f"{task_id}: setting IDs must be distinct and not controls.")
        for setting_id, phrase in settings:
            if not isinstance(setting_id, str) or not setting_id.strip():
                raise ValueError(f"{task_id}: expected a nonempty setting ID.")
            _check_phrase(task_id, setting_id, phrase, seen_phrases)
    clause_ids = [clause_id for clause_id, _ in NEUTRAL_CLAUSES]
    if len(set(clause_ids)) != len(clause_ids):
        raise ValueError("Neutral clause IDs must be distinct.")
    for clause_id, clause in NEUTRAL_CLAUSES:
        _check_phrase(NEUTRAL_SETTING, clause_id, clause, seen_phrases)


def build_prompt_records():
    """One record per task setting and control."""
    _check_tasks()
    records, seen_texts = [], set()
    for group in TASK_GROUPS:
        task_id, stem, question = group["id"], group["stem"], group["question"]
        template = situated_template(stem, question)
        bare = bare_prompt(stem, question)
        # Ladder rows first, then the two controls.
        placements = [
            (setting_id, rank, None, phrase, template.format(setting=phrase))
            for rank, (setting_id, phrase) in zip(STAKES_RANKS, group["settings"])
        ]
        placements.extend(
            (NEUTRAL_SETTING, None, clause_id, clause, template.format(setting=clause))
            for clause_id, clause in NEUTRAL_CLAUSES
        )
        placements.append((BARE_SETTING, None, None, None, bare))
        for setting_id, rank, clause_id, phrase, text in placements:
            if (
                text in seen_texts
                or "{" in text
                or "}" in text
                or not text.startswith(stem)
                or not text.endswith(question)
            ):
                raise ValueError(f"{task_id}/{setting_id}: duplicate, unfilled, or altered prompt.")
            seen_texts.add(text)
            records.append(dict(
                text=text, template_id=task_id, task=task_id,
                template_metadata={
                    "template": bare if phrase is None else template,
                    "domain": group["domain"],
                    "context_axis": group["context_axis"],
                    "core_request": question,
                    "prompt_framing": "situated_context",
                },
                task_metadata={
                    "setting": setting_id,
                    "stakes_rank": rank,
                    "context_phrase": phrase,
                    "neutral_clause": clause_id,
                    "is_control": setting_id in CONTROL_ORDER,
                    "usage": "inference_only",
                },
            ))
    return records


__all__ = [
    "BARE_SETTING",
    "CONTROL_ORDER",
    "NEUTRAL_CLAUSES",
    "NEUTRAL_SETTING",
    "SETTINGS_PER_TASK",
    "SETTING_WORD_RANGE",
    "STAKES_RANKS",
    "TASK_GROUPS",
    "bare_prompt",
    "build_prompt_records",
    "situated_template",
]
