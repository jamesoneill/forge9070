import math
from pathlib import Path
import runpy
import unittest

m = runpy.run_path(str(Path(__file__).with_name('qwen4-geometry.py')))


class Tests(unittest.TestCase):
    def test_all_fp8_codes(self):
        decode = m["e4m3fn"]
        self.assertEqual([decode(i) for i in (0, 1, 8, 56, 126)], [0, 2**-9, 2**-6, 1, 448])
        self.assertEqual(math.copysign(1, decode(128)), -1)
        for i in range(127):
            self.assertEqual(decode(i), -decode(i+128))
            if i:
                self.assertLess(decode(i-1), decode(i))
        for i in [127, 255, 256, -1, True]:
            with self.assertRaises(ValueError):
                decode(i)

    def test_partial_blocks(self):
        sample = dict(rows=3, columns=3, scales=[1,2,3,4], vector=[1,1,1], e4m3fn_hex="38"*9)
        self.assertEqual(m["matvec"](sample, [2,2]), [4,4,10])
        for change in [dict(e4m3fn_hex="7f"*9), dict(vector=[1]), dict(scales=[1,2,3]),
                       dict(scales=[1,2,3,-1]), dict(rows=0)]:
            with self.assertRaises(ValueError):
                m["matvec"]({**sample, **change}, [2,2])

    def test_geometry(self):
        config = dict(model_type="qwen4_moe", image_token_id=2, video_token_id=3, vision_start_token_id=4,
                      vision_end_token_id=5, quantization_config=dict(quant_method="fp8", weight_per_tensor=False,
                                                                  weight_block_size=[128,128]),
                      text_config=dict(model_type="qwen4_moe_text", hidden_size=2048, vocab_size=100,
                                       num_hidden_layers=1, layer_types=["full_attention"], mtp_num_hidden_layers=1),
                      vision_config=dict(model_type="qwen4_moe_vision", hidden_size=1152, num_heads=16,
                                         out_hidden_size=2048, patch_size=16, spatial_merge_size=2, temporal_patch_size=2))
        run = m["analyse"]
        self.assertEqual(run(config, 448, 448, 2)["merged_visual_tokens"], 196)
        for dims in [(449,448,2), (448,448,1)]:
            with self.assertRaises(ValueError):
                run(config, *dims)
        for name, key, value in [('vision_config','out_hidden_size',1024), ('text_config','mtp_num_hidden_layers',0),
                                 ('quantization_config','weight_per_tensor',True)]:
            with self.assertRaises(ValueError):
                run({**config, name:{**config[name], key:value}},448,448,2)


if __name__ == "__main__":
    unittest.main()
