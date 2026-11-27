"""Evaluate trained structured heads against the paired Stage 3A browser grader."""
import argparse
import io
import json
from pathlib import Path
from time import perf_counter

from PIL import Image
import torch

from stage3a.data import sha256
from stage3a.oracle import SUITE
from stage3a.trainer import ScreenshotEncoder

from .browser_preflight import run
from .heads import ExecutorHead, PlannerHead, executor_features
from .supervision import planner_guidance


def load_head(role, path, device, local_only):
    started = perf_counter()
    state = torch.load(path, map_location="cpu", weights_only=True)
    identity = state["identity"]
    if identity["role"] != role:
        raise ValueError(f"expected a {role} checkpoint")
    if identity["shared_manifest_sha256"] != sha256(SUITE.with_name("data-manifest.json")):
        raise ValueError("checkpoint and Stage 3A data manifest differ")
    encoder = ScreenshotEncoder(role, device, local_only=local_only)
    if identity["model"] != list(encoder.spec):
        raise ValueError("checkpoint and model revision differ")
    if role == "executor":
        head = ExecutorHead(encoder.hidden_size)
    else:
        head = PlannerHead(encoder.hidden_size, identity["planner_vocab"])
    head.load_state_dict(state["head"])
    return encoder, head.to(device).eval(), {
        "checkpoint_sha256": sha256(path), "model": identity["model"], "update": state["update"],
        "scope": identity.get("scope", "audited browser-v2"), "load_seconds": perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executor-checkpoint", type=Path, required=True)
    parser.add_argument("--planner-checkpoint", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--browser")
    parser.add_argument("--case", action="append")
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)

    fast, fast_head, fast_report = load_head("executor", args.executor_checkpoint,
                                           args.device, args.local_only)

    @torch.inference_mode()
    def ground(screenshot, step):
        return fast_head.predict(executor_features(fast, screenshot, step), step)

    result = run(SUITE, ground, browser_path=args.browser, cases=args.case)
    result["models"] = {"executor": fast_report}
    result["development_sha256"] = sha256(SUITE)
    result["shared_manifest_sha256"] = sha256(SUITE.with_name("data-manifest.json"))
    print(json.dumps(result), flush=True)

    if args.planner_checkpoint is not None:
        medium, medium_head, medium_report = load_head("planner", args.planner_checkpoint,
                                                      args.device, args.local_only)

        @torch.inference_mode()
        def plan(screenshot, goal, subgoal_id, observation_id, refs):
            with Image.open(io.BytesIO(screenshot)) as image:
                features = medium(image.convert("RGB"), planner_guidance(goal, refs))
            return medium_head.predict(features, subgoal_id, observation_id)

        result.update(run(SUITE, ground, plan, browser_path=args.browser, cases=args.case,
                          paired_only=True))
        result["models"]["planner"] = medium_report
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
