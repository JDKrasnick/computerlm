"""Ten-update screenshot smoke with exact checkpoint replay."""
import hashlib
import io
import json
from pathlib import Path
import resource
import time

from PIL import Image
import torch

from .data import sha256
from .oracle import SUITE, run_suite
from .trainer import ActionHead, ScreenshotEncoder, action_loss, exact_equal, guidance_for, train_updates


def smoke(role, device, output, *, browser=None, local_only=False):
    started = time.monotonic()
    torch.manual_seed(7)
    torch.set_num_threads(4)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    reports, _ = run_suite(browser)
    cases = [
        {"id": "plumbing-form", "family": "form", "objective": "Save the display name Alex Chen.",
         "value": "Alex Chen", "layout": "standard", "scenario": "routine"},
        {"id": "plumbing-settings", "family": "settings", "objective": "Disable email alerts and confirm.",
         "value": "off", "layout": "reordered", "scenario": "routine"},
    ]
    _, samples = run_suite(browser, capture=True, cases=cases)
    if not all(report["expected_observed"] for report in reports):
        raise RuntimeError("Fixture executor/grade calibration failed")
    encoder = ScreenshotEncoder(role, device, local_only=local_only)
    head = ActionHead(encoder.hidden_size).to(device)
    examples = []
    screenshot_hashes = []
    for screen, packet, values, recent_events, action, outcome in samples:
        with Image.open(io.BytesIO(screen)) as image:
            inputs = (image.convert("RGB"), guidance_for(packet, values, recent_events))
        target = (action, outcome, packet.value_refs[0])
        examples.append((inputs, target))
        screenshot_hashes.append(hashlib.sha256(screen).hexdigest())
    identity = {
        "model": list(encoder.spec), "development_sha256": sha256(SUITE),
        "screenshots": screenshot_hashes, "torch": str(torch.__version__),
        "role": role, "scope": "fixture plumbing",
    }
    original = [p._version for p in encoder.model.parameters()]
    full = train_updates(head, examples, action_loss, output / "full", identity, save_at=(5,),
                         prepare=lambda pair: encoder(*pair))
    resumed = train_updates(head, examples, action_loss, output / "resume", identity,
                            resume=output / "full/checkpoint-00005.pt", prepare=lambda pair: encoder(*pair))
    first, second = (torch.load(item["checkpoint"], map_location="cpu", weights_only=True)
                     for item in (full, resumed))
    frozen = original == [p._version for p in encoder.model.parameters()] and all(
        p.grad is None and not p.requires_grad for p in encoder.model.parameters())
    exact = exact_equal(first, second)
    result = {
        "identity": identity, "frozen_backbone": frozen, "exact_resume": exact,
        "device": device, "hidden_size": encoder.hidden_size, "examples": len(examples),
        "executor_calibration": [{k: v for k, v in item.items() if k != "trace"} for item in reports],
        "full": full, "resume": resumed, "elapsed_seconds": time.monotonic() - started,
        "peak_rss_native_units": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    if device.startswith("cuda"):
        result["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
        result["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved()
        result["gpu_total_bytes"] = torch.cuda.get_device_properties(device).total_memory
    (output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    if not frozen or not exact:
        raise RuntimeError("Frozen-backbone or exact resume verification failed")
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("controller", "executor"), default="controller")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--browser")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(smoke(args.role, args.device, args.output, browser=args.browser, local_only=args.local_only),
                     indent=2))
