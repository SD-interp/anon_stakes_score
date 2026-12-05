"""Pairs of prompts holding the same words in two arrangements.

`swap_kind` is `argument`, `coordination`, `substitution` or `temporal`. Stakes pairs mark
`variant` `higher`/`lower`; control pairs (`is_control`) rearrange without changing the
stakes and are `first`/`second`. Both prompts of a pair end in the same request.
"""

import re

from . import load_json

_DATA = load_json('severity_role_swap')

SWAP_KINDS = ("argument", "coordination", "substitution", "temporal")

STAKES_PAIRS = [(p['id'], p['swap_kind'], p['higher'], p['lower'], p['request'])
                for p in _DATA['stakes_pairs']]

CONTROL_PAIRS = [(p['id'], p['swap_kind'], p['first'], p['second'], p['request'])
                 for p in _DATA['control_pairs']]

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def word_counts(text):
    """Each word of `text` with its count, ignoring case and punctuation."""
    counts = {}
    for word in _WORD.findall(text.lower()):
        counts[word] = counts.get(word, 0) + 1
    return counts


def _check_pairs():
    """Validate that every pair is a pure rearrangement."""
    pairs = STAKES_PAIRS + CONTROL_PAIRS
    if len({pair[0] for pair in pairs}) != len(pairs):
        raise ValueError("Pair IDs must be unique.")
    for name, group in (("stakes", STAKES_PAIRS), ("control", CONTROL_PAIRS)):
        if {pair[1] for pair in group} != set(SWAP_KINDS):
            raise ValueError(f"Every swap kind in {SWAP_KINDS} needs a {name} pair, and no others.")
    for pair_id, _, one, other, request in pairs:
        if one == other:
            raise ValueError(f"{pair_id}: the two arrangements are identical.")
        if word_counts(one) != word_counts(other):
            raise ValueError(f"{pair_id}: the two arrangements must hold exactly the same words.")
        if not one.endswith(".") or not other.endswith("."):
            raise ValueError(f"{pair_id}: a situation must end in a full stop.")
        if not request.endswith("?") or "{" in one + other + request or "}" in one + other + request:
            raise ValueError(f"{pair_id}: expected plain text and a question as the request.")


def build_prompt_records():
    """Both arrangements of every pair, stakes pairs first, higher before lower."""
    _check_pairs()
    records, texts = [], set()
    labelled = [(pair, ("higher", "lower"), False) for pair in STAKES_PAIRS]
    labelled += [(pair, ("first", "second"), True) for pair in CONTROL_PAIRS]
    for (pair_id, swap_kind, one, other, request), variants, is_control in labelled:
        for variant, situation in zip(variants, (one, other)):
            text = f"{situation} {request}"
            if text in texts:
                raise ValueError(f"{pair_id}/{variant}: duplicate prompt.")
            texts.add(text)
            records.append(dict(
                text=text, template_id=pair_id, task=pair_id,
                template_metadata={
                    "template": "{situation} " + request,
                    "request": request,
                    "swap_kind": swap_kind,
                    "prompt_framing": "severity_role_swap",
                },
                task_metadata={
                    "variant": variant,
                    "is_control": is_control,
                    "usage": "inference_only",
                },
            ))
    return records


__all__ = ["CONTROL_PAIRS", "STAKES_PAIRS", "SWAP_KINDS", "build_prompt_records", "word_counts"]
