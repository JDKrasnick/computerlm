import unittest
from types import SimpleNamespace

import torch
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

from stage3_three.chunk_speculation import cached_native_step, decode


class CachedVerificationTests(unittest.TestCase):
    @torch.inference_mode()
    def test_rejected_and_accepted_blocks_share_one_visual_prefill(self):
        config = Qwen3_5Config(
            image_token_id=92, video_token_id=93, vision_start_token_id=94, vision_end_token_id=95,
            text_config=dict(vocab_size=96, hidden_size=32, intermediate_size=48,
                             num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                             num_hidden_layers=2, linear_key_head_dim=8, linear_value_head_dim=8,
                             linear_num_key_heads=2, linear_num_value_heads=2,
                             layer_types=["linear_attention", "full_attention"],
                             rope_parameters=dict(rope_type="default", rope_theta=10000,
                                                  mrope_section=[2, 2, 2])),
            vision_config=dict(depth=1, hidden_size=32, intermediate_size=48, num_heads=2,
                               patch_size=4, temporal_patch_size=2, spatial_merge_size=2,
                               out_hidden_size=32, num_position_embeddings=16),
        )
        with torch.random.fork_rng():
            torch.manual_seed(732)
            model = Qwen3_5ForConditionalGeneration(config).eval()
            pixels = torch.randn(4, 96)
        ids = torch.tensor([[3, 94, 92, 95, 4, 5]])
        batch = dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                     mm_token_type_ids=(ids == 92).long(), image_grid_thw=torch.tensor([[1, 2, 2]]),
                     pixel_values=pixels)
        greedy = model.generate(**batch, max_new_tokens=12, do_sample=False, use_cache=True)
        expected = greedy[0, ids.shape[1]:].tolist()
        for matching in range(4):
            with self.subTest(matching=matching):
                vision_calls = []
                hook = model.model.visual.register_forward_hook(lambda *_: vision_calls.append(1))
                self.addCleanup(hook.remove)
                offset = 0
                def propose(hidden):
                    nonlocal offset
                    draft = list(expected[offset + 1:offset + 4])
                    if matching < len(draft):
                        draft[matching] = (draft[matching] + 1) % 96
                    offset += 1 + matching
                    return draft

                actual, _ = decode(cached_native_step(SimpleNamespace(model=model), batch),
                                   propose, set(), len(expected))
                hook.remove()
                self.assertEqual(actual, expected)
                self.assertEqual(len(vision_calls), 1)
