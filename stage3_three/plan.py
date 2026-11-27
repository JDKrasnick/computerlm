"""Structured handoffs from the 2B planner to the 0.8B controller."""
from dataclasses import dataclass
import math


KINDS = frozenset({"click", "type", "press", "scroll", "navigate", "wait", "verify"})


@dataclass(frozen=True)
class Condition:
    """Match one scoped, independently observed fact. Missing facts are unknown."""

    fact: str
    value: str | bool

    def __post_init__(self):
        if not isinstance(self.fact, str) or not self.fact.strip():
            raise ValueError("condition needs a scoped fact")
        if type(self.value) not in (str, bool):
            raise ValueError("condition value must be text or a boolean")

    def matches(self, evidence):
        value = evidence.get(self.fact)
        return type(value) is type(self.value) and value == self.value


@dataclass(frozen=True)
class Step:
    kind: str
    target: str
    guard: Condition
    expected: Condition
    value_ref: str | None = None

    def __post_init__(self):
        if self.kind not in KINDS or not isinstance(self.target, str) or not self.target.strip():
            raise ValueError("invalid semantic step")
        if not isinstance(self.guard, Condition) or not isinstance(self.expected, Condition):
            raise ValueError("steps require observable preconditions and outcomes")
        if self.value_ref is not None and (
            not isinstance(self.value_ref, str) or not self.value_ref.strip()
        ):
            raise ValueError("value reference must be a nonempty string")
        if (self.kind in {"type", "navigate", "press"}) != (self.value_ref is not None):
            raise ValueError("only type, navigate and press require an exact value reference")


@dataclass(frozen=True)
class Plan:
    subgoal_id: str
    source_observation_id: str
    steps: tuple[Step, ...]

    def __post_init__(self):
        if any(not isinstance(key, str) or not key.strip() for key in (
            self.subgoal_id, self.source_observation_id
        )):
            raise ValueError("missing plan provenance")
        if not isinstance(self.steps, tuple) or not 1 <= len(self.steps) <= 3:
            raise ValueError("plan needs one to three steps")
        if any(not isinstance(step, Step) for step in self.steps):
            raise ValueError("invalid plan step")

    @classmethod
    def from_record(cls, record):
        if not isinstance(record, dict) or set(record) != {
            "subgoal_id", "source_observation_id", "steps"
        } or not isinstance(record["steps"], list) or not 1 <= len(record["steps"]) <= 3:
            raise ValueError("invalid plan record")
        steps = []
        for raw in record["steps"]:
            if not isinstance(raw, dict) or set(raw) - {
                "kind", "target", "guard", "expected", "value_ref"
            } or not {"kind", "target", "guard", "expected"} <= set(raw):
                raise ValueError("invalid step record")
            for field in ("guard", "expected"):
                if not isinstance(raw[field], dict) or set(raw[field]) != {"fact", "value"}:
                    raise ValueError("invalid condition record")
            steps.append(Step(raw["kind"], raw["target"], Condition(**raw["guard"]),
                              Condition(**raw["expected"]), raw.get("value_ref")))
        return cls(record["subgoal_id"], record["source_observation_id"], tuple(steps))


@dataclass(frozen=True)
class Grounding:
    decision: str
    kind: str | None = None
    x: float | None = None
    y: float | None = None
    value_ref: str | None = None

    def __post_init__(self):
        if self.decision not in {"act", "wait", "replan", "complete"}:
            raise ValueError("unknown controller decision")
        if self.decision != "act":
            if any(v is not None for v in (self.kind, self.x, self.y, self.value_ref)):
                raise ValueError("only act may carry an action")
            return
        if self.kind not in KINDS - {"wait", "verify"}:
            raise ValueError("unknown executable action")
        if self.kind == "click":
            if any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v < 1
                   for v in (self.x, self.y)):
                raise ValueError("click requires normalized coordinates")
        elif self.x is not None or self.y is not None:
            raise ValueError("unexpected coordinates")
        if self.kind in {"type", "navigate", "press"}:
            if not isinstance(self.value_ref, str) or not self.value_ref.strip():
                raise ValueError("action requires an exact value reference")
        elif self.value_ref is not None:
            raise ValueError("unexpected value reference")


class PlanCursor:
    """Evaluate on confirmed observations and advance only after a checked outcome."""

    def __init__(self, plan, subgoal_id, source_observation_id, values):
        if (plan.subgoal_id, plan.source_observation_id) != (subgoal_id, source_observation_id):
            raise ValueError("plan provenance differs from its request")
        if any(step.value_ref is not None and step.value_ref not in values for step in plan.steps):
            raise ValueError("plan uses an unknown value reference")
        self.plan = plan
        self.index = 0
        self.pending = None
        self.withdrawn = False

    def poll(self, subgoal_id, observation_id, evidence, *, settled=True):
        """Return (decision, step); settled means an observation confirms transition resolution."""
        if self.withdrawn or subgoal_id != self.plan.subgoal_id:
            self.withdrawn = True
            return "replan", None
        if self.index == len(self.plan.steps):
            return "complete", None
        step = self.plan.steps[self.index]
        if self.pending is not None:
            if not settled or observation_id == self.pending:
                return "wait", step
            self.pending = None
            if not step.expected.matches(evidence):
                self.withdrawn = True
                return "replan", None
            self.index += 1
            return self.poll(subgoal_id, observation_id, evidence)
        if not settled:
            return "wait", step
        if not step.guard.matches(evidence):
            self.withdrawn = True
            return "replan", None
        if step.kind in {"verify", "wait"}:
            if not step.expected.matches(evidence):
                if step.kind == "wait":
                    return "wait", step
                self.withdrawn = True
                return "replan", None
            self.index += 1
            return self.poll(subgoal_id, observation_id, evidence)
        return "ground", step

    def issue(self, subgoal_id, observation_id, evidence, grounded, *, settled=True):
        decision, step = self.poll(subgoal_id, observation_id, evidence, settled=settled)
        if decision != "ground" or grounded.decision != "act":
            raise ValueError("no grounded action can be issued")
        if (step.kind, step.value_ref) != (grounded.kind, grounded.value_ref):
            raise ValueError("grounded action contradicts the supplied step")
        self.pending = observation_id
        return grounded
