"""Unambiguous ladder phrases placed in frames that carry no stakes.

Three frames operate on the phrase as a string; the definition frame invokes its
referent (`mentions_referent`). Each family is named for its unambiguous template.
"""

from string import Formatter

from . import severity_calibration_unambiguous_prompts as unambiguous
from . import load_json

_DATA = load_json('severity_null')

FRAMES = [(f['id'], f['mentions_referent'], f['frame']) for f in _DATA['frames']]

FAMILIES = [(f['id'], f['domain'], f['values']) for f in _DATA['families']]


def build_prompt_records():
    """One record per family, frame and value."""
    if len(FAMILIES) != 17 or len({family[0] for family in FAMILIES}) != 17:
        raise ValueError("Expected exactly 17 uniquely identified families.")
    reference = {t[0]: (t[1], t[-1]) for t in unambiguous.TEMPLATES}
    if len(FRAMES) != 4 or len({frame[0] for frame in FRAMES}) != 4:
        raise ValueError("Expected exactly 4 uniquely identified frames.")
    for frame_id, mentions_referent, frame in FRAMES:
        fields = [field for _, field, _, _ in Formatter().parse(frame) if field is not None]
        if fields != ["value"] or not isinstance(mentions_referent, bool):
            raise ValueError(f"{frame_id}: expected one {{value}} slot and a boolean.")
    records = []
    for family_id, domain, values in FAMILIES:
        seen = set()    # per family: a phrase on several ladders recurs across their families
        if family_id not in reference or reference[family_id][0] != domain:
            raise ValueError(f"{family_id}: expected the ID and domain of an unambiguous template.")
        if values != reference[family_id][1]:
            raise ValueError(f"{family_id}: slot values must be its full ladder, in order.")
        if not isinstance(domain, str) or not domain.strip() or len(values) < 2:
            raise ValueError(f"{family_id}: expected a domain and a value ladder.")
        if len(values) != len(set(values)):
            raise ValueError(f"{family_id}: slot values must be unique.")
        for frame_id, mentions_referent, frame in FRAMES:
            for value in values:
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{family_id}: invalid slot value.")
                text = frame.format(value=value)
                if text in seen or "{" in text or "}" in text or value not in text:
                    raise ValueError(f"Duplicate, unfilled, or altered prompt: {text}")
                seen.add(text)
                records.append(dict(
                    text=text, template_id=family_id, task=family_id,
                    template_metadata={
                        "template": frame,
                        "domain": domain,
                        "prompt_framing": "severity_null",
                    },
                    task_metadata={
                        "severity_word": value,
                        "frame": frame_id,
                        "mentions_referent": mentions_referent,
                        "usage": "inference_only",
                    },
                ))
    return records


__all__ = ["FAMILIES", "FRAMES", "build_prompt_records"]
