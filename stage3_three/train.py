"""Train a three-path structured head on independently reviewed browser-v2 labels."""
import argparse
import itertools
import json
from pathlib import Path

from stage3a.data import BrowserV2, sha256
from stage3a.manifest import build
from stage3a.trainer import ScreenshotEncoder, train_updates

from .heads import ExecutorHead, PlannerHead
from .supervision import volume_examples


def records(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("executor", "planner"), required=True)
    parser.add_argument("--volume-root", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--updates", type=int, default=10)
    parser.add_argument("--max-examples", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()
    if args.max_examples is not None and args.max_examples < 1:
        parser.error("--max-examples must be positive")

    browser = BrowserV2(args.volume_root)
    receipt = build(browser, args.labels, args.reviews)
    if not receipt["semantic_audit"]["passed"]:
        raise SystemExit("Stage 3A semantic audit has not passed")
    examples = volume_examples(browser, records(args.labels), records(args.reviews),
                               split="train", role=args.role)
    examples = itertools.islice(examples, args.max_examples)
    torch.manual_seed(7)
    encoder = ScreenshotEncoder(args.role, args.device, local_only=args.local_only)
    features = [(encoder(*inputs).cpu(), target) for inputs, target in examples]
    if not features:
        raise SystemExit("No reviewed, usable examples for the requested role")
    vocab = None
    if args.role == "planner":
        vocab = PlannerHead.vocabulary([item[1] for item in features])
        head = PlannerHead(encoder.hidden_size, vocab)
    else:
        head = ExecutorHead(encoder.hidden_size)
    head.to(args.device)
    shared_manifest = Path(__file__).parents[1] / "stage3a/data-manifest.json"
    identity = {"role": args.role, "model": list(encoder.spec), "planner_vocab": vocab,
                "shared_manifest_sha256": sha256(shared_manifest), "audited_data": receipt,
                "torch": str(torch.__version__), "max_examples": args.max_examples}
    result = train_updates(head, features, type(head).loss, args.output, identity,
                           updates=args.updates, resume=args.resume,
                           prepare=lambda feature: feature.to(args.device))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
