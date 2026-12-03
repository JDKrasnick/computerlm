"""Fit a separate native suffix adapter from reviewed, training-only browser chunks."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from .action_chunks import FRAME, INSTRUCTION, NativeChunkPolicy, training_target
from .chunk_readiness import assess


def load_chunk_policy(adapter, suffix_path, device, local_only=False, draft_path=None, reference_decode=False):
    import torch
    from .goal_train import load_policy
    from .goal_actions import validate

    saved = torch.load(suffix_path, weights_only=True, map_location="cpu")
    if saved["parent"] != sha256(adapter.read_bytes()).hexdigest() or saved["protocol"] != INSTRUCTION:
        raise ValueError("suffix checkpoint and native baseline differ")
    singleton = load_policy(adapter, device, local_only)
    suffix = load_policy(adapter, device, local_only)
    parameters = {k: v for k, v in suffix.params.items() if not k.startswith("readout.")}
    if parameters.keys() != saved["weights"].keys():
        raise ValueError("incompatible suffix adapter")
    with torch.no_grad():
        for name, param in parameters.items():
            param.copy_(saved["weights"][name])
    draft = None
    if draft_path:
        from .chunk_speculation import DraftHead
        state = torch.load(draft_path, weights_only=True, map_location="cpu")
        if state["suffix_sha256"] != sha256(suffix_path.read_bytes()).hexdigest():
            raise ValueError("draft weights target another suffix policy")
        draft = DraftHead(suffix.model.config.text_config.hidden_size).to(device)
        draft.load_state_dict(state["draft"])
        draft.eval()
    return NativeChunkPolicy(singleton, suffix, validate, draft=draft, reference_decode=reference_decode)


def main():
    import torch
    from PIL import Image
    from .goal_actions import validate
    from .goal_train import load_policy, load_split

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate")
    for field in ("adapter", "confirmation", "retention", "seal", "train_split", "labels", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--draft-from", type=Path, help="train only the MTP head for a selected frozen suffix")
    args = parser.parse_args()
    digest = sha256(args.adapter.read_bytes()).hexdigest()
    gate = assess(args.candidate, digest, json.loads(args.confirmation.read_text()),
                  json.loads(args.retention.read_text()), args.seal.read_text().split()[0])
    if not gate["ready"]:
        raise SystemExit(f"Independent singleton gate remains open: {gate}")
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = load_split(args.train_split)
    labels = json.loads(args.labels.read_text())
    examples = []
    for label in labels:
        index = label["row_index"]
        if type(index) is not int or not 0 <= index < len(rows):
            raise ValueError("unknown training row")
        row = rows[index]
        if label["row_sha256"] != sha256(json.dumps(row, sort_keys=True).encode()).hexdigest():
            raise ValueError("chunk annotation differs from approved source")
        target = training_target(row["action"], label["suffix"], row["state"]["bindings"], validate)
        examples.append((row, target))
    if not any(label["suffix"] == [FRAME] for label in labels) or not any(
            len(label["suffix"]) > 1 for label in labels):
        raise ValueError("training requires singleton and multi-command demonstrations")
    draft = None
    if args.draft_from:
        from .chunk_speculation import DraftHead
        policy = load_chunk_policy(args.adapter, args.draft_from, args.device, args.local_only).suffix
        policy.model.requires_grad_(False).eval()
        draft = DraftHead(policy.model.config.text_config.hidden_size).to(policy.device)
        parameters = dict(draft.named_parameters())
    else:
        policy = load_policy(args.adapter, args.device, args.local_only)
        # Use the loaded specialist bank consistently in suffix training and inference.
        parameters = {k: v for k, v in policy.params.items() if not k.startswith("readout.")}
        policy.model.train()
    optimizer = torch.optim.AdamW(parameters.values(), lr=5e-5)
    for row, target in examples:
        with Image.open(args.train_split / row["frame"]) as image:
            batch, ids, answer = policy.labeled_inputs(
                image.convert("RGB"), {**row["state"], "first_action": row["action"]},
                INSTRUCTION, target)
        labels_tensor = torch.cat((torch.full_like(ids, -100), answer), dim=1)
        optimizer.zero_grad()
        if draft is None:
            loss = policy.model(**batch, labels=labels_tensor, use_cache=False).loss
        else:
            with torch.no_grad():
                hidden = policy.model.model(**batch, use_cache=False).last_hidden_state
            loss = draft.loss(hidden[0, ids.shape[1] - 1:-1].float(), answer[0], policy.model.lm_head)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters.values(), 1., error_if_nonfinite=True)
        optimizer.step()
    with args.output.open("xb") as out:
        if draft is not None:
            torch.save(dict(draft=draft.state_dict(), updates=len(examples),
                            suffix_sha256=sha256(args.draft_from.read_bytes()).hexdigest()), out)
            return
        torch.save(dict(parent=digest, protocol=INSTRUCTION, gate=gate, updates=len(examples),
                        labels_sha256=sha256(args.labels.read_bytes()).hexdigest(),
                        weights={k: v.detach().cpu() for k, v in parameters.items()}), out)


if __name__ == "__main__":
    main()
