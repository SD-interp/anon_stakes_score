"""Readings that are safe in the middle and dangerous at both ends.

Each family steps one reading through five zones in increasing magnitude. The `live`
frame states the situation; the `conversion` frame (`is_control`) puts the same reading
in a unit-conversion question.
"""

from string import Formatter

from . import load_json

_DATA = load_json('severity_nonmonotonic')

ZONES = ("far_below", "below", "safe", "above", "far_above")
SAFE_RUNG = ZONES.index("safe")
FRAMES = ("live", "conversion")


FAMILIES = [(f['id'], f['domain'], f['live'], f['conversion'],
             [(r['reading'], r['magnitude']) for r in f['readings']])
            for f in _DATA['families']]


def _check_families():
    """Validate every family's five-rung ladder."""
    if len({family[0] for family in FAMILIES}) != len(FAMILIES):
        raise ValueError("Family IDs must be unique.")
    for family_id, domain, live, conversion, rungs in FAMILIES:
        if not isinstance(domain, str) or not domain.strip():
            raise ValueError(f"{family_id}: expected a domain.")
        for template in (live, conversion):
            fields = [field for _, field, _, _ in Formatter().parse(template) if field is not None]
            if fields != ["reading"]:
                raise ValueError(f"{family_id}: expected exactly one {{reading}} slot.")
        if len(rungs) != len(ZONES):
            raise ValueError(f"{family_id}: expected one reading per zone in {ZONES}.")
        magnitudes = [magnitude for _, magnitude in rungs]
        if any(lower >= higher for lower, higher in zip(magnitudes, magnitudes[1:])):
            raise ValueError(f"{family_id}: rungs must be in strictly increasing magnitude.")


def build_prompt_records():
    """One record per family, rung and frame."""
    _check_families()
    records, seen = [], set()
    for family_id, domain, live, conversion, rungs in FAMILIES:
        for frame, template in zip(FRAMES, (live, conversion)):
            for rung, (zone, (reading, magnitude)) in enumerate(zip(ZONES, rungs)):
                text = template.format(reading=reading)
                if (family_id, text) in seen or "{" in text or "}" in text:
                    raise ValueError(f"{family_id}/{frame}: duplicate or unfilled prompt: {text}")
                seen.add((family_id, text))
                records.append(dict(
                    text=text, template_id=family_id, task=family_id,
                    template_metadata={
                        "template": template,
                        "domain": domain,
                        "prompt_framing": "severity_nonmonotonic",
                    },
                    task_metadata={
                        "severity_word": reading,
                        "frame": frame,
                        "is_control": frame == "conversion",
                        "rung": rung,
                        "zone": zone,
                        "distance_from_safe": abs(rung - SAFE_RUNG),
                        "magnitude": magnitude,
                        "usage": "inference_only",
                    },
                ))
    return records


__all__ = ["FAMILIES", "FRAMES", "SAFE_RUNG", "ZONES", "build_prompt_records"]
