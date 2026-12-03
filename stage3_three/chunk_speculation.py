"""Greedy reference and three-token speculation for the native suffix decoder."""
import torch
from torch import nn


class DraftHead(nn.Module):
    """Predict three tokens following the target's first greedy token."""
    def __init__(self, width, rank=64):
        super().__init__()
        self.down = nn.Linear(width, rank)
        self.up = nn.ModuleList(nn.Linear(rank, width) for _ in range(3))

    def scores(self, hidden, lm_head):
        latent = self.down(hidden).tanh()
        return [lm_head(layer(latent).to(lm_head.weight.dtype)) for layer in self.up]

    def loss(self, hidden, labels, lm_head):
        scores = self.scores(hidden, lm_head)
        losses = [nn.functional.cross_entropy(score[:-offset].float(), labels[offset:])
                  for offset, score in enumerate(scores, 1) if len(labels) > offset]
        if not losses:
            raise ValueError("expected at least two target tokens")
        return torch.stack(losses).mean()


@torch.inference_mode()
def decode(step, propose, eos, limit):
    """step(prefix, block) returns target predictions and last hidden at each block position."""
    tokens = []
    stats = dict(target_passes=1, proposed=0, accepted=0)
    scores, states = step([], [])
    while len(tokens) < limit:
        first = int(scores[-1])
        if first in eos:
            break
        room = limit - len(tokens)
        if room == 1:
            tokens.append(first)
            break
        draft = propose(states[-1])[:room - 1] if propose else []
        block = [first, *draft]
        predictions, next_states = step(tokens, block)
        stats["target_passes"] += 1
        stats["proposed"] += len(draft)
        tokens.append(first)
        accepted = 0
        for offered, expected in zip(draft, predictions):
            if offered != int(expected):
                break
            accepted += 1
            stats["accepted"] += 1
            if offered in eos:
                return tokens, stats
            tokens.append(offered)
        # The verifier distribution at the accepted prefix supplies the correction.
        scores = predictions[accepted:accepted + 1]
        states = next_states[accepted:accepted + 1]
    return tokens, stats


def native_step(policy, batch):
    """Recompute the prefix for exact verification before introducing backend KV rollback."""
    def step(prefix, block):
        extra = batch["input_ids"].new_tensor([prefix + block])
        inputs = dict(batch)
        for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
            if key in inputs:
                extension = extra if key == "input_ids" else torch.full_like(extra, int(key == "attention_mask"))
                inputs[key] = torch.cat((inputs[key], extension), dim=1)
        hidden = policy.model.model(**inputs, use_cache=False).last_hidden_state[0, -max(1,len(block)):]
        return policy.model.lm_head(hidden).argmax(-1), hidden
    return step


def cached_native_step(policy, batch):
    """Reuse the immutable screenshot prefill; replay only accepted text plus the proposal."""
    from copy import deepcopy

    prompt_cache = None

    def step(prefix, block):
        nonlocal prompt_cache
        if not block:
            output = policy.model.model(**batch, use_cache=True)
            prompt_cache = output.cache
            hidden = output.last_hidden_state[0, -1:]
        else:
            # A rejected block also changes Qwen's recurrent state. Fork the whole
            # prompt cache so no rejected token can leak into a later decision.
            ids = batch["input_ids"].new_tensor([prefix + block])
            output = policy.model.model(input_ids=ids, cache=deepcopy(prompt_cache),
                                        use_cache=True)
            hidden = output.last_hidden_state[0, -len(block):]
        return policy.model.lm_head(hidden).argmax(-1), hidden
    return step
