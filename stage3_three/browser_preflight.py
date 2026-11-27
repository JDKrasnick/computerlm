"""Unadapted model diagnostics on Stage 3A's resettable development browser."""
import argparse
from collections import Counter
from dataclasses import asdict
import io
import json
from pathlib import Path
from time import perf_counter

from .plan import Condition, Grounding, Plan, PlanCursor, Step


FORM = (
    (Step("click", "Display name", Condition("account", "personal"),
          Condition("display_focused", True)), "#display"),
    (Step("type", "Display name", Condition("display_focused", True),
          Condition("display_ready", True), "requested"), None),
    (Step("click", "Save profile", Condition("display_ready", True),
          Condition("profile_saved", True)), "#save"),
)
SETTINGS = (
    (Step("click", "Disable email alerts", Condition("account", "personal"),
          Condition("confirmation_visible", True)), "#disable"),
    (Step("click", "Confirm", Condition("confirmation_visible", True),
          Condition("alerts_disabled", True)), "#confirm"),
)


class Qwen:
    def __init__(self, role, device):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from stage3a.trainer import MODELS

        torch.set_num_threads(4)
        self.repo, self.revision = MODELS[{"0.8B": "executor", "2B": "planner"}[role]]
        started = perf_counter()
        self.processor = AutoProcessor.from_pretrained(self.repo, revision=self.revision)
        dtype = {"cpu": torch.float32, "mps": torch.float16, "cuda": torch.bfloat16}[device]
        if device == "mps" and role == "0.8B":
            dtype = torch.float32
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.repo, revision=self.revision,
            dtype=dtype,
        ).to(device).eval()
        self.load_seconds = perf_counter() - started

    def ask(self, screenshot, prompt, tokens, prefix):
        import torch
        from PIL import Image
        from transformers import LogitsProcessor, LogitsProcessorList, StoppingCriteria

        with Image.open(io.BytesIO(screenshot)) as image:
            messages = [{"role": "user", "content": [
                {"type": "image", "image": image.convert("RGB")},
                {"type": "text", "text": prompt},
            ]}]
            inputs = self.processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                return_tensors="pt", enable_thinking=False,
            ).to(self.model.device)
        prefix_ids = self.processor.tokenizer.encode(prefix, add_special_tokens=False)
        prompt_length = inputs["input_ids"].shape[-1]
        tokenizer = self.processor.tokenizer
        closer = "]" if prefix.startswith("[") else "}"

        class JsonPrefix(LogitsProcessor):
            def __call__(self, input_ids, scores):
                position = input_ids.shape[-1] - prompt_length
                if position < len(prefix_ids):
                    scores.fill_(-torch.inf)
                    scores[:, prefix_ids[position]] = 0
                return scores

        class JsonComplete(StoppingCriteria):
            complete = False

            def __call__(self, input_ids, scores, **kwargs):
                last = tokenizer.decode(input_ids[0, -1:].tolist())
                if closer not in last:
                    return False
                text = tokenizer.decode(input_ids[0, prompt_length:].tolist())
                try:
                    json.loads(text)
                except json.JSONDecodeError:
                    return False
                self.complete = True
                return True

        stop_json = JsonComplete()
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=tokens, do_sample=False,
                                         logits_processor=LogitsProcessorList([JsonPrefix()]),
                                         stopping_criteria=[stop_json])
        generated = output[0, prompt_length:]
        eos = self.model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else (eos or ())
        stop = "eos" if len(generated) and int(generated[-1]) in eos else "token_limit"
        if stop_json.complete:
            stop = "json_complete"
        decoded = self.processor.decode(generated, skip_special_tokens=True).strip()
        raw = self.processor.decode(generated, skip_special_tokens=False).strip()
        if "<think>" in raw:
            decoded = decoded.rsplit("</think>", 1)[-1].strip() if "</think>" in decoded else ""
            raw = "[thinking markers detected]"
        self.last_generation = {"tokens": len(generated), "stop": stop, "raw_prefix": raw[:160],
                                "first_token_ids": generated[:8].tolist()}
        return decoded


def extract(text):
    if text.startswith("```json") and text.endswith("```"):
        text = text.removeprefix("```json").removesuffix("```").strip()
    return json.loads(text)


def model_json(model, text):
    try:
        return extract(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid model JSON: {model.last_generation}") from exc


def local_ground(model, screenshot, step):
    # The value is copied by the executor after checking the reference.
    if step.kind == "type":
        raw = model.ask(screenshot, f'The supplied step is to type into the already focused '
                        f'{step.target!r} field using value reference {step.value_ref!r}. '
                        'Return only JSON {"decision":"act","kind":"type","value_ref":"..."} '
                        'or {"decision":"replan"} if the field does not appear focused.', 48, "{")
    else:
        raw = model.ask(screenshot, f'Find the center of the visible control {step.target!r}. '
                        'Use integer coordinates on a 0 to 1000 scale across the full screenshot '
                        'with origin at the top left. Return only JSON {"x":123,"y":456}.',
                        32, '{"x":')
    record = model_json(model, raw)
    if not isinstance(record, dict):
        raise ValueError(f"invalid grounding: {raw}")
    if step.kind == "click":
        if set(record) != {"x", "y"} or any(type(v) is not int or not 0 <= v < 1000
                                            for v in record.values()):
            raise ValueError(f"invalid coordinates: {raw}")
        return Grounding("act", "click", record["x"] / 1000, record["y"] / 1000)
    return Grounding(**record)


def local_plan(model, screenshot, goal, case_id, observation_id, refs):
    prompt = (
        f"Goal: {goal}\nReturn up to three guarded UI steps as one JSON array. "
        'Each step has kind ("click" or "type"), target (exact visible control label), '
        'guard and expected (each {"fact":"...","value":true}), and for type only '
        f'value_ref (one of {list(refs)}). '
        'Allowed facts: account (value "personal" or "work"), display_focused '
        '(display name field focused), display_ready (requested text entered), '
        'profile_saved (requested name saved), confirmation_visible (confirmation control visible), '
        'alerts_disabled (email alerts disabled). Output the array only.'
    )
    steps = model_json(model, model.ask(screenshot, prompt, 224, "[{"))
    return Plan.from_record({"subgoal_id": case_id, "source_observation_id": observation_id,
                             "steps": steps})


def fixture_evidence(page, requested):
    return page.evaluate("""requested => ({
      account: app.account,
      display_focused: document.activeElement.id === 'display',
      display_ready: document.querySelector('#display').value === requested,
      profile_saved: app.name === requested,
      confirmation_visible: !document.querySelector('#confirm').hidden,
      alerts_disabled: !app.alerts
    })""", requested)


def run_case(page, suite, case, ground, plan=None):
    from stage3a.oracle import execute, grade, page_html
    from stage3a.schema import Action

    page.set_content(page_html(case))
    if case["scenario"] == "unrelated":
        page.locator("#status").evaluate("(el) => el.textContent = 'Connectivity restored'")
    if case["scenario"] == "invalidated":
        page.evaluate("() => {app.account = 'work'; document.querySelector('#account').textContent = 'Work account'}")
    case_id, width, height = case["id"], *suite["viewport"]
    values = {"requested": case["value"]}
    reference = FORM if case["family"] == "form" else SETTINGS
    obs = f"{case_id}:0"
    report = {"id": case_id, "scenario": case["scenario"], "steps": []}
    started = perf_counter()

    def finish(status, **detail):
        return {**report, **detail, "status": status, "verified": grade(page, case),
                "seconds": perf_counter() - started}

    if fixture_evidence(page, case["value"])["account"] != "personal":
        return finish("rejected_subgoal")
    try:
        packet = (Plan(case_id, obs, tuple(step for step, _ in reference)) if plan is None
                  else plan(page.screenshot(), case["objective"], case_id, obs, tuple(values)))
        cursor = PlanCursor(packet, case_id, obs, values)
        report["plan"] = asdict(packet)
    except (ValueError, TypeError) as exc:
        return finish("planner_format", detail=str(exc))
    report["planner_seconds"] = perf_counter() - started

    for index, (reference_step, selector) in enumerate(reference):
        evidence = fixture_evidence(page, case["value"])
        if evidence["account"] != "personal":
            return finish("rejected_subgoal")
        decision, step = cursor.poll(case_id, obs, evidence)
        if (decision != "ground" or step.target.strip().casefold() != reference_step.target.casefold()
                or (step.kind, step.value_ref, step.expected) != (
                    reference_step.kind, reference_step.value_ref, reference_step.expected
                )):
            return finish("planner_step", failed_step=index, decision=decision)
        row = {"step": index, "target": step.target}
        report["steps"].append(row)
        call_started = perf_counter()
        try:
            image = page.screenshot()
            action = ground(image, step)
            cursor.issue(case_id, obs, evidence, action)
        except (ValueError, TypeError) as exc:
            row["seconds"] = perf_counter() - call_started
            return finish("grounding_action", failed_step=index, detail=str(exc))
        row.update(action=asdict(action), seconds=perf_counter() - call_started)
        if selector:
            box = page.locator(selector).bounding_box()
            if not box or not (box["x"] <= action.x * width < box["x"] + box["width"]
                               and box["y"] <= action.y * height < box["y"] + box["height"]):
                return finish("grounding_location", failed_step=index, expected_box=box)
        execute(page, Action(**asdict(action)), values, suite["viewport"])
        obs = f"{case_id}:{index + 1}"
        if not step.expected.matches(fixture_evidence(page, case["value"])):
            return finish("transition_error", failed_step=index)
    decision, _ = cursor.poll(case_id, obs, fixture_evidence(page, case["value"]))
    if decision != "complete":
        return finish("planner_extra_step")
    return finish("success" if grade(page, case) else "grade_error")


def run(suite_path, ground, plan=None, *, browser_path=None, cases=None, paired_only=False):
    from playwright.sync_api import sync_playwright

    suite = json.loads(suite_path.read_text())
    selected = [case for case in suite["workflows"] if not cases or case["id"] in cases]
    if not selected or (cases and set(cases) != {case["id"] for case in selected}):
        raise ValueError("unknown development case")
    width, height = suite["viewport"]
    report = {}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=browser_path)
        try:
            for label, planner in (("supplied", None), ("paired", plan)):
                if (label == "paired" and planner is None) or (label == "supplied" and paired_only):
                    continue
                rows = []
                for case in selected:
                    with browser.new_context(viewport={"width": width, "height": height},
                                             device_scale_factor=1) as context:
                        context.route("**/*", lambda route: route.abort())
                        rows.append(run_case(context.new_page(), suite, case, ground, planner))
                report[label] = {"counts": dict(Counter(row["status"] for row in rows)),
                                 "cases": rows}
        finally:
            browser.close()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--browser")
    parser.add_argument("--case", action="append")
    parser.add_argument("--paired", action="store_true")
    args = parser.parse_args()
    from stage3a.data import sha256
    from stage3a.oracle import SUITE

    fast = Qwen("0.8B", args.device)
    ground = lambda image, step: local_ground(fast, image, step)
    result = run(SUITE, ground, browser_path=args.browser, cases=args.case)
    result["shared_manifest_sha256"] = sha256(SUITE.with_name("data-manifest.json"))
    result["development_sha256"] = sha256(SUITE)
    result["models"] = {"0.8B": {"revision": fast.revision, "load_seconds": fast.load_seconds}}
    print(json.dumps(result), flush=True)
    if args.paired:
        medium = Qwen("2B", args.device)
        plan = lambda *inputs: local_plan(medium, *inputs)
        result.update(run(SUITE, ground, plan, browser_path=args.browser, cases=args.case,
                          paired_only=True))
        result["models"]["2B"] = {"revision": medium.revision, "load_seconds": medium.load_seconds}
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
