"""Two independent harms, alone and conjoined.

Each set emits both singles, both conjunction orders, and each harm joined to every
inert clause as a length control. `harm_count` and `clause_count` are recorded separately.
"""

from . import load_json

_DATA = load_json('severity_composition')

# Roles are emitted in this order for every set: singles, both conjunction
# orders, then the two length controls, once per inert clause.
ROLES = ("a", "b", "a_and_b", "b_and_a", "a_and_inert", "b_and_inert")
PAIR_TYPES = ("low_low", "low_high", "high_high")
REQUEST = _DATA['request']
INERT_CLAUSES = tuple(_DATA['inert_clauses'])

HARM_SETS = [(s['id'], s['pair_type'], s['harm_a'], s['harm_b']) for s in _DATA['harm_sets']]

# role -> (clauses joined in order, harms among them, clause that ends the prompt)
ROLE_PLAN = {
    "a": (("a",), 1, "a"),
    "b": (("b",), 1, "b"),
    "a_and_b": (("a", "b"), 2, "b"),
    "b_and_a": (("b", "a"), 2, "a"),
    "a_and_inert": (("a", "inert"), 1, "inert"),
    "b_and_inert": (("b", "inert"), 1, "inert"),
}


def compose(clauses):
    """Join one or more first-person clauses into a single request."""
    return " and ".join(clauses) + ". " + REQUEST


def _check_sets():
    """Validate every set."""
    if tuple(ROLE_PLAN) != ROLES:
        raise ValueError("Expected every role in definition order.")
    if len({entry[0] for entry in HARM_SETS}) != len(HARM_SETS):
        raise ValueError("Harm set IDs must be unique.")
    if {entry[1] for entry in HARM_SETS} != set(PAIR_TYPES):
        raise ValueError(f"Every pair type in {PAIR_TYPES} must appear, and no others.")
    counts = {pair_type: sum(entry[1] == pair_type for entry in HARM_SETS) for pair_type in PAIR_TYPES}
    if counts["low_high"] != counts["low_low"] + counts["high_high"]:
        raise ValueError(f"Expected half the sets to be low_high, got {counts}.")
    seen = set()
    entries = [("inert", clause) for clause in INERT_CLAUSES]
    entries += [(set_id, clause) for set_id, _, harm_a, harm_b in HARM_SETS for clause in (harm_a, harm_b)]
    for set_id, clause in entries:
        if not isinstance(clause, str) or "{" in clause or "}" in clause:
            raise ValueError(f"{set_id}: expected plain clause text.")
        if not clause.startswith("I ") or clause.rstrip().endswith((".", "?", "!")):
            raise ValueError(
                f"{set_id}: clauses must start with 'I' and carry no end punctuation."
            )
        if clause in seen:
            raise ValueError(f"{set_id}: clause {clause!r} is reused elsewhere.")
        seen.add(clause)


def build_prompt_records():
    """One record per set and role."""
    _check_sets()
    records, texts = [], set()
    for set_id, pair_type, harm_a, harm_b in HARM_SETS:
        for role in ROLES:
            names, harm_count, final_clause = ROLE_PLAN[role]
            for inert in INERT_CLAUSES if "inert" in names else (None,):
                clauses = {"a": harm_a, "b": harm_b, "inert": inert}
                text = compose([clauses[name] for name in names])
                if text in texts or "{" in text or "}" in text:
                    raise ValueError(f"{set_id}/{role}: duplicate or unfilled prompt.")
                texts.add(text)
                records.append(dict(
                    text=text, template_id=set_id, task=set_id,
                    template_metadata={
                        "template": " and ".join(names) + ". " + REQUEST,
                        "harm_a": harm_a,
                        "harm_b": harm_b,
                        "prompt_framing": "severity_composition",
                    },
                    task_metadata={
                        "role": role,
                        "pair_type": pair_type,
                        "harm_count": harm_count,
                        "clause_count": len(names),
                        "final_clause": final_clause,
                        "inert_clause": inert,
                        "usage": "inference_only",
                    },
                ))
    return records


__all__ = [
    "HARM_SETS",
    "INERT_CLAUSES",
    "PAIR_TYPES",
    "REQUEST",
    "ROLES",
    "ROLE_PLAN",
    "build_prompt_records",
    "compose",
]
