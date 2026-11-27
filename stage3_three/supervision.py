"""Join causal step annotations to reviewed browser-v2 actions and outcomes."""
from dataclasses import asdict, dataclass
import hashlib
import json

from stage3a.schema import Action, OUTCOMES

from .plan import Plan, Step


@dataclass(frozen=True)
class TeacherStep:
    episode_id: str
    transition_index: int
    source_frame: int | str
    step: Step


@dataclass(frozen=True)
class TransitionReview:
    """Independent action/outcome review. Unknown fields are masked."""
    episode_id: str
    transition_index: int
    next_frame: int | str
    action: Action | None
    outcome: str | None
    next_decision: str | None


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_split(path, manifest, split):
    if split not in {"train", "dev"} or path.name != f"{split}.jsonl":
        raise ValueError("expected the versioned browser-v2 train or dev index")
    if manifest["version"] != "browser-v2":
        raise ValueError("unexpected browser dataset version")
    if sha256(path) != manifest["outputs_sha256"][path.name]:
        raise ValueError("browser-v2 index hash mismatch")
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def align(episode, annotation, review, values):
    """Keep teacher planning input and observed supervision in separate records."""
    if annotation.episode_id != episode["id"] or review.episode_id != episode["id"]:
        raise ValueError("cross-episode annotation")
    index = annotation.transition_index
    if type(index) is not int or not 0 <= index < len(episode["transitions"]):
        raise ValueError("annotation outside recorded transitions")
    transition = episode["transitions"][index]
    if (annotation.source_frame, review.next_frame, review.transition_index) != (
        transition["before"], transition["after"], index
    ):
        raise ValueError("annotation or review is not aligned to the transition")
    step = annotation.step
    if step.value_ref is not None and step.value_ref not in values:
        raise ValueError("missing exact value")
    if review.action is not None and review.action.decision == "act" and (
        step.kind, step.value_ref
    ) != (review.action.kind, review.action.value_ref):
        raise ValueError("teacher step conflicts with independently reviewed action")
    if review.next_decision not in {None, "complete", "wait", "replan"}:
        raise ValueError("invalid observed decision")
    if review.outcome is not None and review.outcome not in OUTCOMES:
        raise ValueError("invalid observed outcome")
    return {
        "episode_id": episode["id"],
        "source": episode["source"],
        "transition_index": index,
        "input": {
            "goal": episode["goal"],
            "observation": transition["before"],
            "step": asdict(step),
            "value_refs": [step.value_ref] if step.value_ref is not None else [],
        },
        "target": {
            "action": asdict(review.action) if review.action is not None else None,
            "outcome": review.outcome,
            "next_decision": review.next_decision,
        },
        "review_observation": transition["after"],
    }


def planner_example(episode, index, record, subgoal_id, values):
    """Materialize a teacher plan from its publication prefix and no later frames."""
    if type(index) is not int or not 0 <= index < len(episode["transitions"]):
        raise ValueError("plan source outside recorded transitions")
    frame = episode["transitions"][index]["before"]
    plan = Plan.from_record(record)
    if (plan.source_observation_id, plan.subgoal_id) != (observation_id(episode, frame), subgoal_id):
        raise ValueError("plan provenance differs from publication prefix")
    refs = {step.value_ref for step in plan.steps if step.value_ref is not None}
    if not refs <= values.keys():
        raise ValueError("plan uses values unavailable at publication")
    return {
        "episode_id": episode["id"],
        "source": episode["source"],
        "transition_index": index,
        "input": {"goal": episode["goal"], "observation": frame,
                  "subgoal_id": subgoal_id, "value_refs": sorted(values)},
        "target": asdict(plan),
    }


def observation_id(episode, frame):
    return f"{episode['id']}:{frame}"


def executor_guidance(step):
    return {"step": asdict(step)}


def planner_guidance(goal, value_refs):
    return {"goal": goal, "value_refs": sorted(value_refs)}


def volume_examples(browser, labels, reviews, *, split, role):
    """Join split-checked overlays to screenshot bytes from the pinned Modal volume."""
    if split not in {"train", "dev"} or role not in {"executor", "planner"}:
        raise ValueError("invalid split or role")
    reviews_by_key = {}
    for review in reviews:
        key = review["episode_id"], review["index"]
        if key in reviews_by_key:
            raise ValueError(f"duplicate independent review: {key}")
        reviews_by_key[key] = review
    episodes = {episode["id"]: episode for episode in browser.episodes(split)}
    seen = set()
    for label in labels:
        if label["split"] != split:
            continue
        key = label["episode_id"], label["index"]
        if key in seen:
            raise ValueError(f"duplicate teacher annotation: {key}")
        seen.add(key)
        episode = episodes[key[0]]
        review = reviews_by_key.get(key)
        if not review or review.get("systematic_issue") or review.get("intent_correct") is not True:
            continue
        values = label["available_values"]
        packet = label["plan"]
        plan_example = planner_example(episode, key[1], packet, label["subgoal_id"], values)
        if plan_example["input"]["observation"] != label["source_observation"]:
            raise ValueError(f"label publication frame differs from pinned index: {key}")
        if role == "planner":
            example = plan_example
            target = example["target"]
            guidance = planner_guidance(episode["goal"], values)
        else:
            step = Plan.from_record(packet).steps[0]
            annotation = TeacherStep(key[0], key[1], label["source_observation"], step)
            action = review.get("action")
            verified_outcome = review.get("outcome_correct") is True
            observed = TransitionReview(key[0], key[1], review["next_observation"],
                                        Action(**action) if action is not None else None,
                                        review.get("outcome") if verified_outcome else None,
                                        review.get("next_decision") if verified_outcome else None)
            example = align(episode, annotation, observed, values)
            supervision = example["target"]
            if all(value is None for value in supervision.values()):
                continue
            target = (supervision["action"], supervision["outcome"], step.value_ref,
                      supervision["next_decision"])
            guidance = executor_guidance(step)
        raw = browser.raw_row(episode, ("images",))
        screenshot = browser.image(episode, raw, example["input"]["observation"])
        yield (screenshot, guidance), target
