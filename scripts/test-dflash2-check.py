import runpy
import unittest
from pathlib import Path

m = runpy.run_path(str(Path(__file__).with_name("dflash2-check.py")))


class Tests(unittest.TestCase):
    def setUp(self):
        self.c = dict(architecture="qwen3", embedding_length=64, vocab_size=100, block_count=8, context_length=128)
        self.target = dict(engine="nextora-native", compute_submitted=False, config=self.c)
        self.cfg = dict(target_layer_ids=[0, 4], block_size=8, mask_token_id=99,
                        conv_group_size=16, conv_kernel_size=2, selector_rank=32, selector_top_k=4)
        self.d = dict(architectures=["DFlash2DraftModel"], is_causal=False, dflash_config=self.cfg,
                      num_attention_heads=4, num_key_value_heads=2, num_target_layers=8,
                      hidden_size=64, vocab_size=100, max_position_embeddings=128)

    def test_bound_and_architecture(self):
        result = m["check"](self.target, self.d)
        self.assertEqual(result["verification_block_bytes"], (100 + 3*64)*8*4+4)
        self.assertTrue(result["target_geometry_passed"])
        self.assertFalse(result["native_dflash2_execution"])
        self.c.update(architecture="qwen4exp", vocab_size=5000000)
        self.assertEqual(len(m["check"](self.target, self.d)["conflicts"]), 3)

    def test_corrupt_config(self):
        for key, value in (("mask_token_id", True), ("target_layer_ids", [1, 1]), ("target_layer_ids", [8]),
                           ("target_layer_ids", [4, 2]), ("block_size", 33), ("selector_top_k", 101)):
            with self.assertRaises(ValueError):
                m["check"](self.target, dict(self.d, dflash_config={**self.cfg, key:value}))

    def test_rewind_and_baseline(self):
        report = m["check"](self.target, self.d)
        trace = {"greedy":[1, 2, 3, 4], "blocks":[dict(offset=0, draft=[1, 7, 9], target=[1, 2, 8]),
                                                dict(offset=2, draft=[3, 4], target=[3, 4])]}
        self.assertEqual(m["replay"](trace, report), dict(accepted=3, proposed=5, corrections=1,
                                                          discarded_suffix_rows=1, verified_output_tokens=4))
        for bad in (dict(offset=3), dict(target=[3, 0]), dict(draft=[True, 4]), dict(draft=[3], target=[3])):
            with self.assertRaises(ValueError):
                m["replay"]({**trace, "blocks":[trace["blocks"][0], {**trace["blocks"][1], **bad}]}, report)


if __name__ == "__main__":
    unittest.main()
