"""Run ten supervised updates per role with an exact five-update replay."""
import argparse
from dataclasses import asdict
import io
import json
from pathlib import Path
from time import perf_counter

from PIL import Image
import torch

from stage3a.data import sha256
from stage3a.oracle import SUITE, run_suite
from stage3a.trainer import ScreenshotEncoder, exact_equal, train_updates

from .browser_preflight import FORM, SETTINGS
from .heads import ExecutorHead, PlannerHead
from .plan import Plan
from .supervision import executor_guidance, planner_guidance


SMOKE_CASES = [
    {"id": "three-path-smoke-form", "family": "form", "objective": "Save the display name Alex Chen.",
     "value": "Alex Chen", "layout": "reordered", "scenario": "routine"},
    {"id": "three-path-smoke-alerts", "family": "settings", "objective": "Turn off email alerts.",
     "value": "off", "layout": "standard", "scenario": "routine"},
]


def samples_for(role, browser):
    reports, samples = run_suite(browser, capture=True, cases=SMOKE_CASES)
    if not all(report["verified"] for report in reports):
        raise RuntimeError("smoke fixtures failed independent application checks")
    examples, positions = [], {}
    for screen, subgoal, values, events, action, outcome in samples:
        if action.decision != "act":
            continue
        index = positions.get(subgoal.id, 0)
        positions[subgoal.id] = index + 1
        steps = tuple(step for step, _ in (FORM if subgoal.kind == "form" else SETTINGS))
        if role == "planner" and index != 0:
            continue
        with Image.open(io.BytesIO(screen)) as image:
            screenshot = image.convert("RGB")
        if role == "planner":
            inputs = (screenshot, planner_guidance(subgoal.objective, values))
            target = asdict(Plan(subgoal.id, subgoal.source_observation_id, steps))
        else:
            step = steps[index]
            inputs = (screenshot, executor_guidance(step))
            target = (asdict(action), outcome, step.value_ref, "complete")
        examples.append((inputs, target))
    return examples


def smoke(role, device, output, browser=None, *, local_only=False):
    started = perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(7)
    examples = samples_for(role, browser)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    encoder = ScreenshotEncoder(role, device, local_only=local_only)
    vocab = PlannerHead.vocabulary([target for _, target in examples]) if role == "planner" else None
    if role == "planner":
        head = PlannerHead(encoder.hidden_size, vocab).to(device)
    else:
        head = ExecutorHead(encoder.hidden_size).to(device)

    manifest = SUITE.with_name("data-manifest.json")
    identity = {"role": role, "model": list(encoder.spec), "planner_vocab": vocab,
                "shared_manifest_sha256": sha256(manifest), "development_sha256": sha256(SUITE),
                "torch": str(torch.__version__), "scope": "fixture plumbing"}
    versions = [param._version for param in encoder.model.parameters()]
    loss = type(head).loss
    prepare = lambda pair: encoder(*pair)
    full = train_updates(head, examples, loss, output / "full", identity, save_at=(5,), prepare=prepare)
    resumed = train_updates(head, examples, loss, output / "resume", identity,
                            resume=output / "full/checkpoint-00005.pt", prepare=prepare)
    states = [torch.load(run["checkpoint"], map_location="cpu", weights_only=True)
              for run in (full, resumed)]
    frozen = versions == [param._version for param in encoder.model.parameters()] and all(
        not param.requires_grad and param.grad is None for param in encoder.model.parameters())
    result = {"identity": identity, "examples": len(examples), "exact_resume": exact_equal(*states),
              "frozen": frozen, "full": full, "resumed": resumed,
              "elapsed_seconds": perf_counter() - started}
    if device == "cuda":
        result["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        result["cuda_total_bytes"] = torch.cuda.get_device_properties(device).total_memory
    (output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    if not result["exact_resume"] or not frozen:
        raise RuntimeError("checkpoint or frozen-weight verification failed")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", required=True, choices=("executor", "planner"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--browser")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(smoke(args.role, args.device, args.output, args.browser,
                           local_only=args.local_only), indent=2))


if __name__ == "__main__":
    main()
