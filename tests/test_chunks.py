import unittest
from stage3_three.action_chunks import FRAME, execute


class ChunkTests(unittest.TestCase):
    def test_bad_suffix_cannot_partially_execute(self):
        class Surface:
            def capture(self):
                return b"screen"
        with self.assertRaises(ValueError):
            execute(Surface(), {"bindings": {}}, lambda *_: [["click"], ["done"], FRAME],
                    lambda *_: None)

    def test_interrupted_chunk_keeps_only_issued_receipt(self):
        class Surface:
            def capture(self):
                return b"screen"

            def apply(self, command, bindings):
                pass
        issued = []
        result = execute(Surface(), {"bindings": {}}, lambda *_: [["click"], ["type"], FRAME],
                         lambda *_: None, current=lambda: not issued, after_action=issued.append)
        self.assertEqual(result["history"], [["click"]])
        self.assertEqual(result["observations"], 1)

    def test_three_token_speculation_matches_greedy(self):
        from stage3_three.chunk_speculation import decode
        # The target depends on all preceding tokens. Discarded proposals alter the suffix.
        def step(prefix, block):
            context = list(prefix)
            predictions, states = [], []
            for token in block or [None]:
                if token is not None:
                    context.append(token)
                predictions.append((sum(context) + len(context) + 3) % 13)
                states.append(tuple(context))
            return predictions, states

        for accepted in range(4):
            def propose(state):
                context = list(state)
                context.append(step(context, [])[0][0])
                tokens = []
                for i in range(3):
                    token = (step(context, [])[0][0] + int(i == accepted)) % 13
                    context.append(token)
                    tokens.append(token)
                return tokens
            for eos in (set(), {3}, {9}):
                for limit in range(1, 16):
                    self.assertEqual(decode(step, propose, eos, limit)[0],
                                     decode(step, None, eos, limit)[0])
