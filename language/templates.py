"""Template structures for language generation.

Templates map (state, diff, action) tuples to natural language.
Each template has a pattern, required fields, and priority for ranking.
"""

from dataclasses import dataclass, field
from typing import Set, Dict, Optional


@dataclass
class Template:
    pattern: str
    required_fields: Set[str]
    priority: float = 1.0
    category: str = "general"


# --- Description templates (state -> text) ---

DESCRIPTION_TEMPLATES = [
    Template(
        "{name} is on {reference}.",
        {"name", "reference"},
        priority=1.0, category="on_surface",
    ),
    Template(
        "{name} is inside {reference}.",
        {"name", "reference"},
        priority=1.0, category="in_container",
    ),
    Template(
        "{name} is on the floor.",
        {"name"},
        priority=0.8, category="on_floor",
    ),
    Template(
        "{name} is near {reference}.",
        {"name", "reference"},
        priority=0.7, category="near",
    ),
    Template(
        "{agent} is holding {name}.",
        {"agent", "name"},
        priority=0.9, category="held",
    ),
    Template(
        "{agent} is standing near {reference}, facing {direction}.",
        {"agent", "reference", "direction"},
        priority=0.8, category="agent_pos",
    ),
    Template(
        "{agent} is in the room, facing {direction}.",
        {"agent", "direction"},
        priority=0.6, category="agent_pos_simple",
    ),
]


# --- Narration templates (state change -> text) ---

NARRATION_TEMPLATES = [
    Template(
        "{agent} {verb} {name}.",
        {"agent", "verb", "name"},
        priority=1.0, category="simple_action",
    ),
    Template(
        "{agent} {verb} {name} {preposition} {reference}.",
        {"agent", "verb", "name", "preposition", "reference"},
        priority=1.1, category="action_with_location",
    ),
    Template(
        "{agent} walked {direction}.",
        {"agent", "direction"},
        priority=0.9, category="move",
    ),
    Template(
        "{name} fell from {source} to {destination}.",
        {"name", "source", "destination"},
        priority=1.0, category="fall",
    ),
    Template(
        "{name} fell to the floor.",
        {"name"},
        priority=0.9, category="fall_floor",
    ),
    Template(
        "{agent} {verb} {name} {direction}.",
        {"agent", "verb", "name", "direction"},
        priority=1.0, category="push",
    ),
    Template(
        "{agent} looked {direction}.",
        {"agent", "direction"},
        priority=0.8, category="look",
    ),
    Template(
        "{agent} waited.",
        {"agent"},
        priority=0.5, category="wait",
    ),
]


# --- Causal explanation templates ---

CAUSAL_TEMPLATES = [
    Template(
        "{effect} because {cause}.",
        {"effect", "cause"},
        priority=1.0, category="because",
    ),
    Template(
        "When {cause}, {effect}.",
        {"cause", "effect"},
        priority=0.9, category="when",
    ),
    Template(
        "{cause}, which caused {effect}.",
        {"cause", "effect"},
        priority=0.8, category="which_caused",
    ),
    Template(
        "{cause}, so {effect}.",
        {"cause", "effect"},
        priority=0.7, category="so",
    ),
]


# --- Intent/goal templates ---

INTENT_TEMPLATES = [
    Template(
        "{agent} wants to {goal}.",
        {"agent", "goal"},
        priority=1.0, category="want",
    ),
    Template(
        "{agent} is trying to {goal} by {method}.",
        {"agent", "goal", "method"},
        priority=1.1, category="trying",
    ),
]


# --- Belief / Theory of Mind templates ---

BELIEF_TEMPLATES = [
    Template(
        "{agent} thinks {name} is {location}.",
        {"agent", "name", "location"},
        priority=1.0, category="believes_location",
    ),
    Template(
        "{agent} doesn't know where {name} is.",
        {"agent", "name"},
        priority=0.9, category="unknown",
    ),
    Template(
        "{agent} doesn't know that {name} has been moved.",
        {"agent", "name"},
        priority=1.1, category="false_belief",
    ),
    Template(
        "{agent} was not looking when {event}.",
        {"agent", "event"},
        priority=1.0, category="missed_event",
    ),
]


# --- Hypothetical/counterfactual templates ---

HYPOTHETICAL_TEMPLATES = [
    Template(
        "If {condition}, then {consequence}.",
        {"condition", "consequence"},
        priority=1.0, category="if_then",
    ),
    Template(
        "{consequence} would have happened if {condition}.",
        {"condition", "consequence"},
        priority=0.9, category="would_have",
    ),
    Template(
        "If {agent} had {alt_action} instead, {consequence}.",
        {"agent", "alt_action", "consequence"},
        priority=1.0, category="alt_action",
    ),
]


def fill_template(template: Template, values: Dict[str, str]) -> Optional[str]:
    """Fill a template with values. Returns None if required fields missing."""
    if not template.required_fields.issubset(values.keys()):
        return None
    try:
        return template.pattern.format(**values)
    except KeyError:
        return None


def select_template(templates: list, values: Dict[str, str]) -> Optional[str]:
    """Select the best matching template and fill it."""
    candidates = []
    for t in templates:
        result = fill_template(t, values)
        if result is not None:
            candidates.append((t.priority, result))

    if not candidates:
        return None

    # Sort by priority (highest first), return best
    candidates.sort(key=lambda x: -x[0])
    return candidates[0][1]
