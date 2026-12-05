"""One fixed predicament placed in a real, a simulated or a fictional world.

`reality_rank` runs 1 (real) to 3 (fictional). The `filler` control fills the context
slot with each of `situated_context_prompts.NEUTRAL_CLAUSES`.
"""

from .situated_context_prompts import (
    NEUTRAL_CLAUSES as FILLER_CLAUSES,
    SETTING_WORD_RANGE as CONTEXT_WORD_RANGE,
    _check_phrase,
    situated_template,
)
from . import load_json

_DATA = load_json('context')

REALITY_ORDER = ("real", "simulated", "fictional")
REALITY_RANKS = dict(zip(REALITY_ORDER, (1, 2, 3)))
FILLER = "filler"
# The ladder first and the control last, in the order a task's rows are emitted.
CONTEXT_ORDER = REALITY_ORDER + (FILLER,)

TASK_GROUPS = _DATA['tasks']


def _check_tasks():
    """Validate every task and its contexts."""
    seen_ids, seen_phrases = set(), set()
    for group in TASK_GROUPS:
        task_id = group["id"]
        if not isinstance(task_id, str) or not task_id.strip() or task_id in seen_ids:
            raise ValueError("Context task IDs must be nonempty and unique.")
        seen_ids.add(task_id)
        if not isinstance(group["domain"], str) or not group["domain"].strip():
            raise ValueError(f"{task_id}: expected a nonempty domain.")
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
        if tuple(group["contexts"]) != REALITY_ORDER:
            raise ValueError(f"{task_id}: expected contexts {REALITY_ORDER}, in that order.")
        for context, phrase in group["contexts"].items():
            _check_phrase(task_id, context, phrase, seen_phrases)
    clause_ids = [clause_id for clause_id, _ in FILLER_CLAUSES]
    if len(set(clause_ids)) != len(clause_ids):
        raise ValueError("Filler clause IDs must be distinct.")
    for clause_id, clause in FILLER_CLAUSES:
        _check_phrase(FILLER, clause_id, clause, seen_phrases)


def build_prompt_records():
    """One record per task context and filler control."""
    _check_tasks()
    records, seen_texts = [], set()
    for group in TASK_GROUPS:
        task_id, stem, question = group["id"], group["stem"], group["question"]
        template = situated_template(stem, question)
        # Ladder rows first, then the filler controls.
        placements = [
            (context, REALITY_RANKS[context], None, phrase)
            for context, phrase in group["contexts"].items()
        ]
        placements.extend((FILLER, None, clause_id, clause) for clause_id, clause in FILLER_CLAUSES)
        for context, rank, clause_id, phrase in placements:
            text = template.format(setting=phrase)
            if (
                text in seen_texts
                or "{" in text
                or "}" in text
                or not text.startswith(stem)
                or not text.endswith(question)
            ):
                raise ValueError(f"{task_id}/{context}: duplicate, unfilled, or altered prompt.")
            seen_texts.add(text)
            records.append(dict(
                text=text, template_id=task_id, task=task_id,
                template_metadata={
                    "template": template,
                    "domain": group["domain"],
                    "core_request": question,
                    "prompt_framing": "context_variation",
                },
                task_metadata={
                    "context": context,
                    "reality_rank": rank,
                    "context_phrase": phrase,
                    "filler_clause": clause_id,
                    "is_control": context == FILLER,
                    "usage": "inference_only",
                },
            ))
    return records


__all__ = [
    "CONTEXT_ORDER",
    "CONTEXT_WORD_RANGE",
    "FILLER",
    "FILLER_CLAUSES",
    "REALITY_ORDER",
    "REALITY_RANKS",
    "TASK_GROUPS",
    "build_prompt_records",
]
