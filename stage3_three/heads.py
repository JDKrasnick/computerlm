"""Structured 2B plan and 0.8B action/outcome heads on the shared vision encoder."""
import io

import torch
from PIL import Image
from torch import nn

from stage3a.schema import Action, DECISIONS, KINDS
from stage3a.trainer import ActionHead, action_loss

from .plan import Grounding, Plan
from .supervision import executor_guidance


class PlannerHead(nn.Module):
    """Three ordered positions, with independently predicted structured fields.

    Vocabularies are derived from training labels and recorded with the checkpoint.
    Out-of-vocabulary development targets must be counted separately.
    """

    FIELDS = ("kind", "target", "guard", "expected", "value_ref")

    def __init__(self, hidden_size, vocab):
        super().__init__()
        self.vocab = vocab
        self.trunk = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, 256), nn.GELU())
        self.length = nn.Linear(256, 3)
        self.fields = nn.ModuleDict({field: nn.Linear(256, 3 * len(vocab[field]))
                                     for field in self.FIELDS})

    @classmethod
    def vocabulary(cls, records):
        vocab = {field: [] for field in cls.FIELDS}
        for record in records:
            for step in record["steps"]:
                for field, entries in vocab.items():
                    value = step.get(field)
                    if value not in entries:
                        entries.append(value)
        if not all(vocab.values()):
            raise ValueError("planner vocabulary requires guarded training plans")
        return vocab

    def forward(self, features):
        latent = self.trunk(features)
        return self.length(latent), {
            field: layer(latent).reshape(-1, 3, len(self.vocab[field]))
            for field, layer in self.fields.items()
        }

    def loss(self, features, target):
        steps = target["steps"]
        length, fields = self(features)
        count = len(steps)
        loss = nn.functional.cross_entropy(length, torch.tensor([count - 1], device=features.device))
        for field, scores in fields.items():
            indices = [self.vocab[field].index(step.get(field)) for step in steps]
            labels = torch.tensor(indices, device=features.device)
            loss = loss + nn.functional.cross_entropy(scores[0, :count], labels)
        return loss

    def predict(self, features, subgoal_id, observation_id):
        length, fields = self(features)
        count = int(length.argmax()) + 1
        return Plan.from_record({
            "subgoal_id": subgoal_id, "source_observation_id": observation_id,
            "steps": [{field: self.vocab[field][int(scores[0, index].argmax())]
                       for field, scores in fields.items()} for index in range(count)],
        })


class ExecutorHead(ActionHead):
    def __init__(self, hidden_size):
        super().__init__(hidden_size)
        self.readouts["next_decision"] = nn.Linear(256, 3)

    def loss(self, features, target):
        action, outcome, copy_ref, next_decision = target
        losses = []
        if action is not None:
            losses.append(action_loss(self, features, (Action(**action), outcome, copy_ref)))
        output = self(features)
        if action is None and outcome is not None:
            from stage3a.schema import OUTCOMES
            label = torch.tensor([OUTCOMES.index(outcome)], device=features.device)
            losses.append(nn.functional.cross_entropy(output["outcome"], label))
        if next_decision is not None:
            label = torch.tensor([("complete", "wait", "replan").index(next_decision)],
                                 device=features.device)
            losses.append(nn.functional.cross_entropy(output["next_decision"], label))
        if not losses:
            raise ValueError("example contains no supervised fields")
        return torch.stack(losses).sum()

    def predict(self, features, step):
        result = self(features)
        decision = DECISIONS[int(result["decision"].argmax())]
        if decision != "act":
            return Grounding("replan" if decision == "escalate" else decision)
        kind = KINDS[int(result["kind"].argmax())]
        point = (result["point"][0].sigmoid().tolist() if kind == "click" else (None, None))
        ref = step.value_ref if int(result["copy"].argmax()) else None
        return Grounding("act", kind, *point, ref)


def executor_features(encoder, screenshot, step):
    with Image.open(io.BytesIO(screenshot)) as image:
        return encoder(image.convert("RGB"), executor_guidance(step))
