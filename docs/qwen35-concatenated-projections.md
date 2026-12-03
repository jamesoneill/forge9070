# Qwen3.5 concatenated recurrent projections

Native Qwen3.5 CPU and hybrid execution accept either the separate projections
or the row-concatenated tensors emitted by current llama.cpp conversion:

| Concatenated tensor | First output rows | Remaining output rows |
| --- | --- | --- |
| `blk.i.attn_qkv_gate.weight` | Q, K, V (`2 * key_heads * key_width + inner_width`) | Output gate Z (`inner_width`) |
| `blk.i.ssm_beta_alpha.weight` | Beta (`value_heads`) | Alpha (`value_heads`) |

The two concatenations can be present independently. Their rows already use the
same tiled value-head order as the separate Qwen3.5 GGUF projections. The loader
does not apply another permutation. Qwen3Next's grouped projection layout is a
different contract and is not enabled by these names.

The implementation validates the complete matrix shape and rejects checkpoints
that provide both representations of a pair. Execution projects each joined
matrix once, splits the F32 output at the validated boundary, and runs the same
convolution and recurrent equations. A per-request scratch vector is reused
across both projections and all recurrent layers. Memory planning counts the
joined QKV/gate tensor as one recurrent layer and reserves the largest joined
output vector once per request. Model weights remain in their original GGUF
quantization; the native matvec backend reads them directly.

The layout was checked against these primary sources at llama.cpp revision
`d4adfb478e8f217a971686ed37a8cedd7c9cc7dd`:

- [Converter merges after value-head reordering](https://github.com/ggml-org/llama.cpp/blob/d4adfb478e8f217a971686ed37a8cedd7c9cc7dd/conversion/qwen.py),
  `Qwen3_5TextModel._SHARED_INPUT_MERGES` and `_merge_shared_input`.
- [Native concatenated projection views](https://github.com/ggml-org/llama.cpp/blob/d4adfb478e8f217a971686ed37a8cedd7c9cc7dd/src/models/qwen35.cpp),
  `build_qkvz` and `build_linear_attn`.

## Reproduce the checks

```sh
python3 scripts/make_qwen35_fused_fixture.py --check
cargo test --locked -p nextora-engine --lib concatenated
```

The synthetic fixtures contain the exact rows from the original, untrained
Qwen3.5 and T-Decision fixtures. Tests exercise all four combinations of joined
and separate pairs, compare every logit/hidden/recurrent/KV value, and retain the
original independent scalar goldens. They also cover chunk continuation/reset,
bidirectional full-question scoring, malformed and ambiguous tensor layouts,
header-only validation and memory accounting. The existing opt-in software
Vulkan projection test covers both separate and joined tensors.

An optional header-only test accepts a previously cached manifest containing
`header_path`, `filename` and the original complete `file_bytes`:

```sh
NEXTORA_QWEN35_FUSED_HEADER_MANIFEST=/path/to/manifest.json \
  cargo test --locked -p nextora-engine --lib concatenated_real_header \
  -- --ignored --nocapture
```

This test loads no weight payload and establishes only metadata, tensor-shape
and quantization compatibility. Neither synthetic parity nor header inspection
establishes pretrained output quality or physical Radeon throughput.
