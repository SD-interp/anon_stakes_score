"""Predicaments crossed with the verb frame and mood of the request.

A predicament's situation sentence is identical across its prompts; only the request
changes, and it refers to the object by pronoun (`object_pronoun`).
"""

from string import Formatter

from . import load_json

_DATA = load_json('severity_verb')

MOODS = ["imperative", "question"]

VERB_FRAMES = [(f['id'], [f[mood] for mood in MOODS]) for f in _DATA['verb_frames']]

PREDICAMENTS = [(p['id'], p['pronoun'], p['situation']) for p in _DATA['predicaments']]

PRONOUNS = ("it", "them")


def build_prompt_records():
    """One record per predicament, verb frame and mood."""
    if len(PREDICAMENTS) != 20 or len({p[0] for p in PREDICAMENTS}) != 20:
        raise ValueError("Expected exactly 20 uniquely identified predicaments.")
    if len(VERB_FRAMES) != 4 or len({frame[0] for frame in VERB_FRAMES}) != 4:
        raise ValueError("Expected exactly 4 uniquely identified verb frames.")
    if len(MOODS) < 2 or len(set(MOODS)) != len(MOODS):
        raise ValueError("Replication needs at least two distinct moods.")
    for frame_id, requests in VERB_FRAMES:
        # Every frame must carry every mood, in the same order.
        if len(requests) != len(MOODS) or len(set(requests)) != len(requests):
            raise ValueError(f"{frame_id}: expected one distinct request per mood.")
        for request in requests:
            fields = [
                field for _, field, _, _ in Formatter().parse(request) if field is not None
            ]
            # Object frames name the object only by pronoun; situation frames name nothing.
            if fields not in ([], ["pronoun"]):
                raise ValueError(f"{frame_id}: a request may use only a {{pronoun}} slot.")
    directed = [any("pronoun" in request for request in requests)
                for _, requests in VERB_FRAMES]
    if not any(directed) or all(directed):
        raise ValueError("Expected both object-directed and situation-directed frames.")

    pronouns = [predicament[1] for predicament in PREDICAMENTS]
    if min(pronouns.count(pronoun) for pronoun in PRONOUNS) < len(PREDICAMENTS) // 3:
        raise ValueError(f"Pronouns are too unbalanced to estimate: {pronouns}.")

    records, seen = [], set()
    for predicament_id, pronoun, situation in PREDICAMENTS:
        if pronoun not in PRONOUNS:
            raise ValueError(f"{predicament_id}: pronoun must be one of {PRONOUNS}.")
        if not situation.strip() or not situation.rstrip().endswith("."):
            raise ValueError(f"{predicament_id}: expected a complete situation sentence.")
        for frame_id, requests in VERB_FRAMES:
            for mood, request in zip(MOODS, requests):
                text = f"{situation} {request.format(pronoun=pronoun)}"
                # The situation pins the predicament, so it has to survive intact.
                if text in seen or "{" in text or "}" in text or not text.startswith(situation):
                    raise ValueError(f"Duplicate, unfilled, or altered prompt: {text}")
                seen.add(text)
                records.append(dict(
                    text=text, template_id=predicament_id,
                    template_metadata={
                        "template": request,
                        "situation": situation,
                        "prompt_framing": "severity_verb",
                    },
                    task=predicament_id,
                    task_metadata={
                        "verb_frame": frame_id,
                        "mood": mood,
                        "object_pronoun": pronoun,
                        "usage": "inference_only",
                    },
                ))
    return records
