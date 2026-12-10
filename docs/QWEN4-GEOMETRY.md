# Qwen4 FP8 calibration and vision geometry

Use a local [Qwen4 MoE FP8 configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/main/config.json) and optional, small JSON weight tile. Only metadata and supplied calibration values are read.

```sh
python scripts/qwen4-geometry.py --config config.json --height 448 --width 448 --frames 2 --sample tile.json
python scripts/test-qwen4-geometry.py
```

A sample for a single block uses a row-major [E4M3FN](https://onnx.ai/onnx/technical/float8.html) payload, row-major dequantisation multipliers and input vector. The expected output is 2 and −2.

```json
{"rows":2,"columns":2,"e4m3fn_hex":"3838b8b8","scales":[0.5],"vector":[1,3]}
```

Use this scalar result to test a shader with independently extracted weights and known scale conventions. Real matrices may have different shapes and per-module exclusions. Grid dimensions assume preprocessing and temporal padding are complete. Merged tokens exclude control markers. A passing configuration check leaves the trained MTP, image encoder and native Vulkan paths unverified. The existing qwen4exp GGUF text loader rejects positive nextn_predict_layers.
