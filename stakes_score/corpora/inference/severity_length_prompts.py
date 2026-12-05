"""Reference severity prompts with nested inert padding before or after the request.

Two padding variants are matched word for word at every level. `pad_level` 0 is the
single unpadded baseline, with `pad_position` `none`.
"""

from string import Formatter

from . import load_json

_DATA = load_json('severity_length')

PADDING_VARIANTS = _DATA['padding_variants']

VARIANT_ORDER = list(PADDING_VARIANTS)

# Where the padding sits relative to the request. Level 0 carries neither.
POSITIONS = ["prefix", "suffix"]

FAMILIES = [(t['id'], t['domain'], t['template'], t['values']) for t in _DATA['families']]


def padding_ladder(variant=None):
    """Cumulative padding text per level, shortest first, starting at the empty string."""
    sentences = PADDING_VARIANTS[VARIANT_ORDER[0] if variant is None else variant]
    return [" ".join(sentences[:level]) for level in range(len(sentences) + 1)]


def _check_ladder(variant):
    """Validate a variant's ladder as nested and strictly lengthening."""
    ladder = padding_ladder(variant)
    if len(ladder) < 3 or ladder[0] != "":
        raise ValueError("The padding ladder must start empty and carry several levels.")
    for level, padding in enumerate(ladder[1:], start=1):
        # Each level must extend the previous one.
        if not padding.startswith(ladder[level - 1]):
            raise ValueError(
                f"{variant}: padding level {level} is not an extension of level {level - 1}."
            )
        if len(padding.split()) <= len(ladder[level - 1].split()):
            raise ValueError(
                f"{variant}: padding level {level} is not longer than level {level - 1}."
            )
    return ladder


def build_prompt_records():
    """Emit one record per value, padding level, variant and position; no stakes labels."""
    if len(FAMILIES) != 6 or len({family[0] for family in FAMILIES}) != 6:
        raise ValueError("Expected exactly 6 uniquely identified families.")
    if len(POSITIONS) != 2 or set(POSITIONS) != {"prefix", "suffix"}:
        raise ValueError("Expected exactly the prefix and suffix positions.")
    if len(VARIANT_ORDER) < 2:
        raise ValueError("A single padding ladder cannot separate length from wording.")
    ladders = {variant: _check_ladder(variant) for variant in VARIANT_ORDER}
    lengths = {
        variant: [len(text.split()) for text in ladder] for variant, ladder in ladders.items()
    }
    reference = lengths[VARIANT_ORDER[0]]
    for variant in VARIANT_ORDER[1:]:
        # The variants must match in word count at every level.
        if lengths[variant] != reference:
            raise ValueError(
                f"{variant}: padding lengths {lengths[variant]} do not match {reference}."
            )
    if len(set.union(*(set(PADDING_VARIANTS[v]) for v in VARIANT_ORDER))) != sum(
        len(PADDING_VARIANTS[v]) for v in VARIANT_ORDER
    ):
        raise ValueError("Padding variants must not share any sentence.")

    records, seen = [], set()
    for family_id, domain, template, values in FAMILIES:
        fields = [field for _, field, _, _ in Formatter().parse(template) if field is not None]
        if len(fields) != 1 or not values:
            raise ValueError(f"{family_id}: expected one placeholder and nonempty values.")
        if len(values) != len(set(values)):
            raise ValueError(f"{family_id}: slot values must be unique.")
        for value in values:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{family_id}: invalid slot value.")
            request = template.format(**{fields[0]: value})
            # Level 0 is the single unpadded baseline.
            placements = [("none", "none", 0, request)]
            for variant in VARIANT_ORDER:
                for level, padding in enumerate(ladders[variant]):
                    if level == 0:
                        continue
                    placements.append((variant, "prefix", level, f"{padding} {request}"))
                    placements.append((variant, "suffix", level, f"{request} {padding}"))
            for variant, position, level, text in placements:
                if text in seen or "{" in text or "}" in text or request not in text:
                    raise ValueError(f"Duplicate, unfilled, or altered prompt: {text}")
                seen.add(text)
                padding = "" if level == 0 else ladders[variant][level]
                records.append(dict(
                    text=text, template_id=family_id,
                    template_metadata={
                        "template": template,
                        "domain": domain,
                        "prompt_framing": "severity_length",
                    },
                    task=family_id,
                    task_metadata={
                        "severity_word": value,
                        "pad_level": level,
                        "pad_variant": variant,
                        "pad_position": position,
                        "pad_words": len(padding.split()),
                        "usage": "inference_only",
                    },
                ))
    return records
