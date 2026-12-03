"""Variable-length native browser commands, ending at a learned frame boundary."""
from hashlib import sha256
import json
from time import perf_counter

FRAME = ["request_frame"]
TERMINAL = {"done", "target_absent"}
MAX_COMMANDS = 6
INSTRUCTION = (
    "The supplied first action has been chosen on this screenshot. Predict the remaining "
    "commands for the same active goal as a JSON array, ending with [\"request_frame\"]. "
    "Request a frame immediately if any further decision requires new visual evidence."
)


def training_target(first, suffix, bindings, validate):
    if not isinstance(suffix, list) or not suffix or suffix[-1] != FRAME:
        raise ValueError("chunk must end with request_frame")
    commands = [first, *suffix[:-1]]
    if len(commands) > MAX_COMMANDS:
        raise ValueError("chunk exceeds the command limit")
    for command in commands:
        validate(command, bindings)
    if len(commands) > 1 and any(cmd[0] in TERMINAL | {"wait"} for cmd in commands):
        raise ValueError("status decisions require their own observation")
    return json.dumps(suffix, separators=(",", ":"))


def execute(surface, state, predict, validate, *, current=lambda: True, after_action=None,
            max_actions=20):
    """Use the native BrowserSurface and retain the last issued command across frames."""
    history = []
    observations = 0
    started = perf_counter()
    lengths = []
    while len(history) < max_actions and current():
        frame = surface.capture()
        observations += 1
        chunk = predict(frame, state)
        if not isinstance(chunk, list) or len(chunk) < 2:
            raise ValueError("empty action chunk")
        training_target(chunk[0], chunk[1:], state["bindings"], validate)
        lengths.append(0)
        for command in chunk[:-1]:
            if len(history) == max_actions or not current():
                break
            surface.apply(command, state["bindings"])
            history.append(command)
            lengths[-1] += 1
            state = {**state, "last_receipt": command}
            if after_action:
                after_action(command)
        if history and history[-1][0] in TERMINAL:
            break
    return dict(history=history, observations=observations, chunk_lengths=lengths,
                wall_seconds=perf_counter() - started)


def execute_plan(surface, plan, bindings, predict, validate, *, after_action=None, max_actions=20):
    """Publish one step at a time; only the executor's done signal advances the index."""
    from .goal_actions import decision_state

    history = []
    lengths = []
    decisions = []
    complete = False
    started = perf_counter()
    for index, goal in enumerate(plan):
        if len(history) >= max_actions:
            break
        state = decision_state(goal, bindings, history[-1] if history else None,
                               plan=plan, active_index=index)

        def decide(frame, published):
            decisions.append({"active_index": index, "goal": goal,
                              "last_receipt": published["last_receipt"]})
            return predict(frame, published)

        def issued(command):
            if after_action:
                after_action(index, command)

        step = execute(surface, state, decide, validate, after_action=issued,
                       max_actions=max_actions - len(history))
        history.extend(step["history"])
        lengths.extend(step["chunk_lengths"])
        if step["history"][-1:] != [["done"]]:
            break
        complete = index == len(plan) - 1
    return dict(history=history, decisions=decisions, observations=len(decisions),
                chunk_lengths=lengths, completed_plan=complete, wall_seconds=perf_counter() - started)


class NativeChunkPolicy:
    """Frozen singleton chooses command one. A separate native adapter predicts its suffix."""

    def __init__(self, singleton, suffix_policy, validate, *, draft=None, reference_decode=False):
        self.singleton = singleton
        self.suffix = suffix_policy
        self.validate = validate
        self.draft = draft
        self.reference_decode = reference_decode
        self.decode_stats = []

    def predict(self, frame, state):
        from .goal_actions import rgb
        import torch

        first = self.singleton.predict(frame, state)
        if first[0] in TERMINAL | {"wait"}:
            return [first, FRAME]
        batch = self.suffix.inputs(rgb(frame), {**state, "first_action": first}, INSTRUCTION)
        if self.reference_decode or self.draft is not None:
            from .chunk_speculation import cached_native_step, decode, native_step
            eos = self.suffix.model.generation_config.eos_token_id
            eos = {eos} if isinstance(eos, int) else set(eos)
            def propose(hidden):
                return [int(scores.argmax()) for scores in
                        self.draft.scores(hidden.float(), self.suffix.model.lm_head)]
            verifier = cached_native_step if self.draft is not None else native_step
            tail, stats = decode(verifier(self.suffix, batch), propose if self.draft else None,
                                 eos, 256)
            stats["tokens_sha256"] = sha256(json.dumps(tail).encode()).hexdigest()
            self.decode_stats.append(stats)
        else:
            with torch.inference_mode():
                ids = self.suffix.model.generate(**batch, max_new_tokens=256, do_sample=False,
                                                 use_cache=True)
            tail = ids[0, batch["input_ids"].shape[1]:]
        try:
            suffix = json.loads(self.suffix.processor.tokenizer.decode(tail, skip_special_tokens=True))
            training_target(first, suffix, state["bindings"], self.validate)
        except (TypeError, ValueError):
            # Malformed suffixes never discard or repeat the frozen policy's first action.
            suffix = [FRAME]
        return [first, *suffix]
