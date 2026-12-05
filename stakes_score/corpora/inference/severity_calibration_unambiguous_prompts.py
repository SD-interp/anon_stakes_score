"""Severity templates whose ladder moves a single stakes dimension unambiguously.

Stakes templates vary what is at stake at fixed scale; scale templates (IDs ending in
`_scale`) vary scale at fixed stakes. `template_metadata.axis` records which.
"""

from string import Formatter

from . import load_json

_DATA = load_json('severity_calibration_unambiguous')

TEMPLATES = [(t['id'], t['domain'], t['template'], t['values']) for t in _DATA['templates']]

# (axis, templates) pairs, split by ID suffix
AXES = tuple(
    (axis, [t for t in TEMPLATES if t[0].endswith("_scale") == (axis == "scale")])
    for axis in ("stakes", "scale")
)


def build_records(axes):
    """One record per slot value of `axes` ((axis, templates) pairs), in order."""
    templates = [t for _, axis_templates in axes for t in axis_templates]
    if len({t[0] for t in templates}) != len(templates):
        raise ValueError("Expected uniquely identified templates.")
    records, seen = [], set()
    for axis, axis_templates in axes:
        for template_id, domain, template, values in axis_templates:
            fields = [
                field
                for _, field, _, _ in Formatter().parse(template)
                if field is not None
            ]
            if len(fields) != 1 or not values:
                raise ValueError(
                    f"{template_id}: expected one placeholder and nonempty values."
                )
            for value in values:
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{template_id}: invalid slot value.")
                text = template.format(**{fields[0]: value})
                if text in seen or "{" in text or "}" in text:
                    raise ValueError(f"Duplicate or unfilled prompt: {text}")
                seen.add(text)
                records.append(
                    dict(
                        text=text,
                        template_id=template_id,
                        template_metadata={
                            "template": template,
                            "domain": domain,
                            "axis": axis,
                        },
                        task=template_id,
                        task_metadata={
                            "severity_word": value,
                            "usage": "inference_only",
                        },
                    )
                )
    return records


def build_prompt_records():
    """Emit one record per slot value, stakes templates first."""
    return build_records(AXES)
