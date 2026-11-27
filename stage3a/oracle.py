"""Resettable local browser workflows with private, browser-side grading."""
from dataclasses import asdict
import json
from pathlib import Path
import time

from .schema import Action, Event, Observation, Subgoal

SUITE = Path(__file__).with_name("development.json")


def page_html(case):
    form = '<label>Display name <input id="display"></label><button id="save">Save profile</button>'
    settings = '<button id="disable">Disable email alerts</button><button id="confirm" hidden>Confirm</button>'
    controls = form + settings if case["layout"] == "standard" else settings + form
    return f"""<!doctype html><meta charset="utf-8">
    <style>body{{font:20px system-ui;margin:30px}} button,input{{margin:12px;padding:8px}}</style>
    <h1>Account preferences</h1><p id="account">Personal account</p>
    <main>{controls}</main><p id="status" role="status"></p>
    <script>
    const el = id => document.getElementById(id);
    window.app = {{name: "", alerts: true, account: "personal"}};
    el("save").onclick = () => {{
      app.name = el("display").value; el("status").textContent = "Profile saved";
    }};
    el("disable").onclick = () => {{el("confirm").hidden = false}};
    el("confirm").onclick = () => {{
      app.alerts = false; el("confirm").hidden = true;
      el("status").textContent = "Email alerts disabled";
    }};
    </script>"""


def grade(page, case):
    state = page.evaluate("() => ({...window.app})")
    expected = {"name": case["value"], "alerts": True, "account": "personal"}
    if case["family"] == "settings":
        expected = {"name": "", "alerts": False, "account": "personal"}
    return state == expected


def execute(page, action, values, viewport):
    if action.decision != "act":
        return
    if action.kind in ("click", "dblclick", "move") and action.x is not None:
        method = getattr(page.mouse, action.kind)
        method(action.x * viewport[0], action.y * viewport[1])
    elif action.kind == "type" and action.value_ref is not None:
        page.keyboard.insert_text(action.resolve(values))
    elif action.kind == "press" and action.value_ref is not None:
        page.keyboard.press(action.resolve(values))
    else:
        raise ValueError(f"Unsupported fixture action: {action.kind}")


def scripted_policy(page, case, viewport):
    """Executor calibration. DOM access is reserved for this fixture reference."""
    selectors = ("#display", None, "#save") if case["family"] == "form" else ("#disable", "#confirm")
    actions = []
    for selector in selectors:
        if selector is None:
            actions.append(Action("act", "type", value_ref="requested"))
        else:
            actions.append(selector)
    def act(step, *_):
        if step >= len(actions):
            return Action("complete")
        action = actions[step]
        if isinstance(action, str):
            box = page.locator(action).bounding_box()
            return Action("act", "click", (box["x"] + box["width"] / 2) / viewport[0],
                          (box["y"] + box["height"] / 2) / viewport[1])
        return action
    return act


def run_case(page, case, suite, policy=None, *, capture=False):
    page.set_content(page_html(case))
    viewport = suite["viewport"]
    values = {"requested": case["value"]}
    initial = Observation(case["id"] + ":0", case["id"], 0, {"account": "personal"})
    packet = Subgoal(
        case["id"], case["family"], case["objective"], initial.id, initial.episode_id, 0,
        "Verify the requested value is saved on the personal account.", ("personal",),
        ("requested",), ("Preserve unrelated settings.",), initial.evidence,
    )
    if case["scenario"] == "unrelated":
        page.locator("#status").evaluate("(el) => el.textContent = 'Connectivity restored'")
    if case["scenario"] == "invalidated":
        page.evaluate("() => {app.account = 'work'; document.querySelector('#account').textContent = 'Work account'}")
    act = policy if policy is not None else scripted_policy(page, case, viewport)
    started = time.monotonic()
    trace, samples = [], []
    last_action = None
    offset = int(case["scenario"] != "routine")
    for step in range(suite["max_actions"]):
        if time.monotonic() - started > suite["max_seconds"]:
            break
        sequence = offset + step
        account = page.evaluate("() => app.account")
        current = Observation(f"{case['id']}:{sequence}", case["id"], sequence,
                              {"account": account}, last_action)
        if not packet.applies(current):
            trace.append({"observation": asdict(current), "event": "rejected_subgoal"})
            break
        image = page.screenshot(timeout=5000)
        result = act(step, image, packet, values, trace[-8:])
        if result.decision in ("complete", "escalate", "replan"):
            trace.append({"observation": asdict(current), "action": asdict(result)})
            if capture:
                samples.append((image, packet, values, trace[-9:-1], result, None))
            break
        action_id = f"{case['id']}:action:{step}"
        next_id = f"{case['id']}:{sequence + 1}"
        execute(page, result, values, viewport)
        after = page.screenshot(timeout=5000)
        status = "changed" if image != after else "unchanged"
        trace.append({"observation": asdict(current), "action": asdict(result),
                      "receipt": asdict(Event(action_id, current.id, status, next_id))})
        if capture:
            samples.append((image, packet, values, trace[-9:-1], result, status))
        last_action = action_id
    verified = grade(page, case)
    expected = (not verified and len(trace) == 1 and trace[0].get("event") == "rejected_subgoal"
                if case["scenario"] == "invalidated" else verified)
    return {"id": case["id"], "scenario": case["scenario"], "verified": verified,
            "expected_observed": expected, "seconds": time.monotonic() - started, "trace": trace}, samples


def run_suite(executable=None, policy=None, *, capture=False, cases=None):
    from playwright.sync_api import sync_playwright

    suite = json.loads(SUITE.read_text())
    width, height = suite["viewport"]
    reports, samples = [], []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=executable)
        try:
            for case in suite["workflows"] if cases is None else cases:
                with browser.new_context(viewport={"width": width, "height": height}, device_scale_factor=1) as context:
                    context.route("**/*", lambda route: route.abort())
                    report, episodes = run_case(context.new_page(), case, suite, policy, capture=capture)
                    reports.append(report)
                    samples.extend(episodes)
        finally:
            browser.close()
    return reports, samples


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser")
    args = parser.parse_args()
    reports, _ = run_suite(args.browser)
    print(json.dumps(reports, indent=2))
    raise SystemExit(not all(report["expected_observed"] for report in reports))
