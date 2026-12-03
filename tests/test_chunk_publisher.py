import os
import unittest
from importlib.util import find_spec

from stage3_three.action_chunks import FRAME, execute_plan


@unittest.skipUnless(find_spec("stage3_three.goal_actions"), "requires the Canberra native action contract")
class PublisherTests(unittest.TestCase):
    class Surface:
        def __init__(self):
            self.issued = []

        def capture(self):
            return tuple(self.issued)

        def apply(self, command, bindings):
            self.issued.append(command)

    def test_singleton_and_chunk_have_identical_state_at_common_decisions(self):
        plan = ["Fill one field", "Submit once"]
        bindings = {"x": {"kind": "text", "value": "Alice"}}
        traces = []
        for grouped in (False, True):
            trace = {}
            def predict(frame, state):
                trace[len(frame)] = state
                self.assertEqual(set(state), {"goal", "plan", "active_index", "bindings", "last_receipt"})
                self.assertEqual(state["goal"], plan[state["active_index"]])
                self.assertEqual(state["last_receipt"], frame[-1] if frame else None)
                actions = [["click", 10, 20], ["type", "x"], ["done"], ["done"]]
                size = 2 if grouped and not frame else 1
                return [*actions[len(frame):len(frame) + size], FRAME]
            result = execute_plan(self.Surface(), plan, bindings, predict, lambda *_: None)
            self.assertTrue(result["completed_plan"])
            self.assertEqual(trace[2]["active_index"], 0)
            self.assertEqual(trace[3]["active_index"], 1)
            traces.append(trace)
        for i, state in traces[1].items():
            self.assertEqual(traces[0][i], state)

    def test_absent_or_exhausted_budget_does_not_advance(self):
        for action in (["target_absent"], ["wait"]):
            result = execute_plan(self.Surface(), ["first", "second"], {},
                                  lambda *_: [action, FRAME], lambda *_: None, max_actions=2)
            self.assertFalse(result["completed_plan"])
            self.assertEqual({r["active_index"] for r in result["decisions"]}, {0})

    @unittest.skipUnless(os.environ.get("CHUNK_COLD_ADAPTER"), "requires a local native checkpoint")
    def test_cold_native_loader_and_guided_forward(self):
        import hashlib
        from io import BytesIO
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import torch
        from PIL import Image
        from stage3_three.action_chunks import INSTRUCTION
        from stage3_three.goal_actions import decision_state
        from stage3_three.train_chunks import load_chunk_policy

        adapter = Path(os.environ["CHUNK_COLD_ADAPTER"])
        saved = torch.load(adapter, map_location="cpu", weights_only=True)
        weights = {k: v for k, v in saved["weights"].items() if not k.startswith("readout.")}
        with TemporaryDirectory() as temp:
            # Identity suffix for loader coverage only. No optimizer or browser rollouts.
            path = Path(temp) / "suffix.pt"
            torch.save(dict(parent=hashlib.sha256(adapter.read_bytes()).hexdigest(),
                            protocol=INSTRUCTION, weights=weights), path)
            policy = load_chunk_policy(adapter, path, "cpu", local_only=True)
            for native in (policy.singleton, policy.suffix):
                if saved["identity"].get("step_interface") == "indexed-publisher-v1":
                    self.assertTrue(native.indexed_refinement)
            plan = ["Fill contact", "Confirm submission"]
            state = decision_state(plan[1], {}, ["done"], plan=plan, active_index=1)
            image = Image.new("RGB", (128, 128), "white")
            raw = BytesIO()
            image.save(raw, format="PNG")
            first = policy.singleton.predict(raw.getvalue(), state)
            with torch.inference_mode():
                batch = policy.suffix.inputs(image, {**state, "first_action": first}, INSTRUCTION)
                prompt = policy.suffix.processor.tokenizer.decode(batch["input_ids"][0])
                for field in ("active_index", plan[0], "last_receipt", "first_action"):
                    self.assertIn(field, prompt)
                hidden = policy.suffix.model.model(**batch, use_cache=False).last_hidden_state
                self.assertTrue(torch.isfinite(hidden[:, -1]).all())
