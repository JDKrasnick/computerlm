"""Native screenshot encoding and deterministic supervised head updates."""
from dataclasses import asdict
import json
from pathlib import Path
import time

import torch
from torch import nn

from .schema import Action, DECISIONS, KINDS, OUTCOMES

MODELS = {
    "executor": ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
    "planner": ("Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc"),
    "controller": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
    "slow": ("Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"),
}


class ScreenshotEncoder:
    def __init__(self, role, device, *, local_only=False, max_pixels=640 * 360, max_tokens=2048):
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        self.spec = MODELS[role]
        self.device = torch.device(device)
        self.max_tokens = max_tokens
        name, revision = self.spec
        options = {"revision": revision, "local_files_only": local_only}
        self.processor = AutoProcessor.from_pretrained(name, **options)
        self.processor.image_processor.size["longest_edge"] = max_pixels
        self.processor.image_processor.size["shortest_edge"] = min(3136, max_pixels)
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        full = AutoModelForMultimodalLM.from_pretrained(name, dtype=dtype, attn_implementation="eager", **options)
        self.model = full.model.requires_grad_(False).eval().to(self.device)
        self.hidden_size = self.model.config.text_config.hidden_size

    def inputs(self, image, guidance):
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": json.dumps(guidance, ensure_ascii=False, sort_keys=True)},
        ]}]
        batch = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                   return_dict=True, return_tensors="pt")
        if batch["input_ids"].shape[1] > self.max_tokens or not batch["pixel_values"].numel():
            raise ValueError("Expected a screenshot within the configured context limit")
        return batch.to(self.device)

    @torch.no_grad()
    def __call__(self, image, guidance):
        batch = self.inputs(image, guidance)
        return self.model(**batch, use_cache=False).last_hidden_state[:, -1].float()


class ActionHead(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.trunk = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, 256), nn.GELU())
        self.readouts = nn.ModuleDict({
            "decision": nn.Linear(256, len(DECISIONS)),
            "kind": nn.Linear(256, len(KINDS)),
            "point": nn.Linear(256, 2),
            "outcome": nn.Linear(256, len(OUTCOMES)),
            "copy": nn.Linear(256, 2),
        })

    def forward(self, features):
        latent = self.trunk(features)
        return {name: layer(latent) for name, layer in self.readouts.items()}


def action_loss(head, features, target):
    action, outcome, copy_ref = target
    output = head(features)
    labels = {"decision": DECISIONS.index(action.decision)}
    if action.kind is not None:
        labels["kind"] = KINDS.index(action.kind)
    if outcome is not None:
        labels["outcome"] = OUTCOMES.index(outcome)
    if copy_ref is not None:
        labels["copy"] = int(action.value_ref == copy_ref)
    losses = [
        nn.functional.cross_entropy(output[field], torch.tensor([value], device=features.device))
        for field, value in labels.items()
    ]
    if action.x is not None:
        point = features.new_tensor([[action.x, action.y]])
        losses.append(nn.functional.smooth_l1_loss(output["point"].sigmoid(), point))
    return torch.stack(losses).sum()


def policy_for(encoder, head):
    from PIL import Image
    import io

    @torch.no_grad()
    def policy(step, image, packet, values, recent_events):
        with Image.open(io.BytesIO(image)) as screen:
            features = encoder(screen.convert("RGB"), guidance_for(packet, values, recent_events))
        output = head(features)
        decision = DECISIONS[int(output["decision"].argmax())]
        if decision != "act":
            return Action(decision)
        kind = KINDS[int(output["kind"].argmax())]
        point = output["point"][0].sigmoid().clamp(max=1 - 1e-6).tolist()
        point = point if kind in ("click", "dblclick", "move") else [None, None]
        ref = packet.value_refs[0] if len(packet.value_refs) == 1 and int(output["copy"].argmax()) else None
        if (kind in ("type", "press") and ref is None) or kind not in ("click", "dblclick", "move", "type", "press"):
            return Action("replan")
        return Action("act", kind, *point, ref)
    return policy


def guidance_for(packet, values, recent_events=()):
    return {"subgoal": asdict(packet), "values": {key: values[key] for key in packet.value_refs},
            "recent_actions": [
                {"action": event["action"], "status": event.get("receipt", {}).get("status")}
                for event in recent_events if "action" in event
            ]}


def train_updates(head, examples, loss_fn, output, identity, *, updates=10, seed=7, resume=None,
                  save_at=(), prepare=None):
    """Save trainable state and sample position at update boundaries."""
    if not examples or updates < 1:
        raise ValueError("Expected examples and positive update count")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.003)
    generator = torch.Generator().manual_seed(seed + 1)
    start = 0
    if resume:
        checkpoint = torch.load(resume, weights_only=True, map_location="cpu")
        if checkpoint["identity"] != identity or checkpoint["seed"] != seed:
            raise ValueError("Resume manifest or seed changed")
        start = checkpoint["update"]
        if start >= updates:
            raise ValueError("Resume update must precede requested total")
        head.load_state_dict(checkpoint["head"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        generator.set_state(checkpoint["sampler"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if checkpoint["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    device = next(head.parameters()).device
    times, losses = [], []
    for index in range(start, updates):
        started = time.perf_counter()
        inputs, target = examples[int(torch.randint(len(examples), (), generator=generator))]
        optimizer.zero_grad(set_to_none=True)
        if prepare is not None:
            inputs = prepare(inputs)
        loss = loss_fn(head, inputs, target)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at update {index + 1}")
        loss.backward()
        gradients = [p.grad for p in head.parameters() if p.grad is not None]
        if not gradients or not all(torch.isfinite(grad).all() for grad in gradients):
            raise RuntimeError(f"Missing or non-finite gradients at update {index + 1}")
        optimizer.step()
        losses.append(float(loss.detach()))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append(time.perf_counter() - started)
        if index + 1 in save_at or index + 1 == updates:
            path = output / f"checkpoint-{index + 1:05d}.pt"
            temporary = path.with_suffix(".tmp")
            torch.save({
                "identity": identity, "seed": seed, "update": index + 1, "head": head.state_dict(),
                "optimizer": optimizer.state_dict(), "sampler": generator.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            }, temporary)
            temporary.replace(path)
    return {"losses": losses, "update_seconds": times, "checkpoint": str(path)}


def exact_equal(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(exact_equal(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return type(a) is type(b) and len(a) == len(b) and all(exact_equal(x, y) for x, y in zip(a, b))
    return a == b
