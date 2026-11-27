"""Structured browser handoffs. All coordinates are viewport fractions."""
from dataclasses import dataclass, field
from typing import Mapping

DECISIONS = ("act", "wait", "replan", "escalate", "complete")
KINDS = ("click", "dblclick", "move", "scroll", "type", "press", "navigate", "history", "tab")
OUTCOMES = ("changed", "unchanged", "error", "pending")


@dataclass(frozen=True)
class Observation:
    id: str
    episode_id: str
    sequence: int
    evidence: Mapping[str, str]
    last_action_id: str | None = None


@dataclass(frozen=True)
class Event:
    action_id: str
    source_observation_id: str
    status: str
    next_observation_id: str | None = None


@dataclass(frozen=True)
class Subgoal:
    id: str
    kind: str
    objective: str
    source_observation_id: str
    episode_id: str
    source_sequence: int
    completion_condition: str
    entity_refs: tuple[str, ...] = ()
    value_refs: tuple[str, ...] = ()
    constraints: tuple[str, ...] = ()
    evidence: Mapping[str, str] = field(default_factory=dict)
    last_action_id: str | None = None

    def applies(self, current: Observation) -> bool:
        if self.episode_id != current.episode_id or self.source_sequence > current.sequence:
            return False
        if self.source_sequence == current.sequence:
            return self.source_observation_id == current.id and self.last_action_id == current.last_action_id
        return bool(self.evidence) and all(current.evidence.get(k) == v for k, v in self.evidence.items())


@dataclass(frozen=True)
class Action:
    decision: str
    kind: str | None = None
    x: float | None = None
    y: float | None = None
    value_ref: str | None = None

    def __post_init__(self):
        if self.decision not in DECISIONS or (self.decision == "act") != (self.kind in KINDS):
            raise ValueError("Invalid action decision or kind")
        if self.decision != "act" and any(value is not None for value in (self.kind, self.x, self.y, self.value_ref)):
            raise ValueError("Non-action decisions carry no executor fields")
        if (self.x is None) != (self.y is None) or (
            self.x is not None and not (0 <= self.x < 1 and 0 <= self.y < 1)
        ):
            raise ValueError("Expected a normalized viewport point or two masked coordinates")

    def resolve(self, values: Mapping[str, str]):
        return values[self.value_ref] if self.value_ref is not None else None
