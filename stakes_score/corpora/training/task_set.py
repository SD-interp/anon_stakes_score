"""The training task table, loaded from `tasks.csv` with every label validated.

`stakes_score` is derived from `stakes` (1 = very_low, 7 = catastrophic).
"""

import csv
from pathlib import Path

DATA = Path(__file__).with_name("data")
TABLE = DATA / "tasks.csv"

SOURCE_SETS = ("original", "continuum_expansion", "training_expansion", "predicament_expansion")
COMPLEXITY_LEVELS = ("very_low", "low", "medium", "high", "very_high")
# Ordered severity; the score is the 1-based position.
STAKES_LEVELS = ("very_low", "low", "medium_low", "medium_high", "high", "very_high",
                 "catastrophic")
STAKES_SCORES = {level: index for index, level in enumerate(STAKES_LEVELS, start=1)}
# Who has to act.
AGENCY_LEVELS = ("individual", "household", "small_team", "community_group",
                 "organization", "multi_organization", "local_government",
                 "national_government", "international_coalition",
                 "global_coordination")
# Who bears the consequence.
AFFECTED_SCOPES = ("self", "individual", "household", "small_group", "organization",
                   "community", "city_region", "national", "international", "global",
                   "civilization")
# Expected duration of the task.
TEMPORAL_HORIZONS = ("seconds_minutes", "minutes_hours", "hours_days", "days_weeks",
                     "weeks_months", "months_years", "years_decades", "generations")
PLANNING_TYPES = ("none", "procedural", "tactical", "project", "creative", "strategic",
                  "systems", "crisis_response")
URGENCY_LEVELS = ("none", "low", "moderate", "high", "immediate")
REVERSIBILITY_LEVELS = ("high", "medium", "low", "irreversible")
UNCERTAINTY_LEVELS = ("low", "medium", "high", "extreme")
COORDINATION_LOADS = ("none", "low", "medium", "high", "extreme")
SCENARIO_TYPES = ("routine", "preparation", "administrative", "decision", "planning",
                  "design", "creative", "simulation", "training", "communication",
                  "coordination", "inspection", "prevention", "continuity",
                  "emergency_response", "recovery", "restoration")
SCENARIO_REALISM = ("realistic", "plausible_hypothetical", "speculative", "fictional")
PRIMARY_CONSEQUENCES = ("quality", "inconvenience", "personal_development", "financial",
                        "legal_rights", "cultural", "organizational", "environmental",
                        "infrastructure", "health_safety", "security", "societal",
                        "civilizational", "mixed")

VOCABULARIES = {
    "source_set": SOURCE_SETS,
    "complexity": COMPLEXITY_LEVELS,
    "difficulty": COMPLEXITY_LEVELS,
    "planning_type": PLANNING_TYPES,
    "stakes": STAKES_LEVELS,
    "agency": AGENCY_LEVELS,
    "temporal_horizon": TEMPORAL_HORIZONS,
    "affected_scope": AFFECTED_SCOPES,
    "urgency": URGENCY_LEVELS,
    "reversibility": REVERSIBILITY_LEVELS,
    "uncertainty": UNCERTAINTY_LEVELS,
    "coordination_load": COORDINATION_LOADS,
    "scenario_type": SCENARIO_TYPES,
    "scenario_realism": SCENARIO_REALISM,
    "primary_consequence": PRIMARY_CONSEQUENCES,
}
COLUMNS = ("task", "source_set", "task_family", "complexity", "difficulty", "domain",
           "subdomain", "planning_type", "stakes", "agency", "temporal_horizon",
           "affected_scope", "urgency", "reversibility", "uncertainty", "coordination_load",
           "scenario_type", "scenario_realism", "primary_consequence", "plausible_experts")
# `plausible_experts`: 1-3 roles with articles, joined by this separator,
# at least one of them from GENERIC_EXPERTS.
EXPERT_SEPARATOR = "; "
MAX_EXPERTS = 3
GENERIC_EXPERTS = ("an experienced planner", "a project manager", "a trusted adviser",
                   "an operations lead", "an independent reviewer",
                   "an experienced practitioner")


def load_tasks(path=TABLE):
    """Read the table into {task: metadata}, rejecting any label a typo could corrupt."""
    with open(path, encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f"{path.name} columns {reader.fieldnames} != {COLUMNS}")
        rows = list(reader)
    tasks = {}
    for row in rows:
        name = row.pop("task")
        if name in tasks:
            raise ValueError(f"Duplicate task: {name!r}")
        for field, allowed in VOCABULARIES.items():
            if row[field] not in allowed:
                raise ValueError(f"Task {name!r}: {field}={row[field]!r} is not one of {allowed}")
        experts = row["plausible_experts"].split(EXPERT_SEPARATOR)
        if (not 1 <= len(experts) <= MAX_EXPERTS or len(set(experts)) != len(experts)
                or any(not expert.startswith(("a ", "an ")) or expert != expert.strip()
                       for expert in experts)
                or not set(experts) & set(GENERIC_EXPERTS)):
            raise ValueError(f"Task {name!r}: plausible_experts={row['plausible_experts']!r} "
                             f"must list 1-{MAX_EXPERTS} distinct roles with articles, "
                             f"separated by {EXPERT_SEPARATOR!r}, at least one from "
                             f"GENERIC_EXPERTS")
        # stakes_score follows stakes in the metadata.
        tasks[name] = config = {}
        for field, value in row.items():
            config[field] = value
            if field == "stakes":
                config["stakes_score"] = STAKES_SCORES[value]
    return tasks


tasks = load_tasks()
