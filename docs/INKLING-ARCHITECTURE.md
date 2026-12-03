# Native Inkling 2 Mini text execution

**Status: executable native CPU baseline behind `experimental-inkling2`.** The runtime executes the trained fixed loop, attention, messages, gates and experts. It has independent synthetic numerical tests, including stored GGUF NVFP4 experts. Pretrained full-model logits, model quality and RX 9070 XT performance have not been verified.

## Run the available implementation

```bash
cargo build --release -p nextora-engine --features experimental-inkling2
./target/release/nextora generate \
  --model /path/to/mainline-Inkling-2-Mini.gguf \
  --backend cpu --ctx 8192 --prompt 'Write a small Rust parser.' \
  --max-tokens 64 --json
```

The existing `generate`, `bench`, `quality` and single-model `serve` entry points use this native model dispatch. `--backend auto` resolves to CPU before GPU discovery. Explicit `vulkan` and `hybrid` requests fail before GPU execution. Windows and WSL2 can build the CPU path; the recorded validation was Linux CPU execution, not a Windows or Radeon run. The feature is disabled in default builds.

Use a complete text GGUF with `general.architecture=inkling2_loop` and the checked mainline tensor contract. Do not rename metadata to bypass validation. The loader validates geometry, all tensor dimensions, supported storage formats and tokenizer size; it rejects unknown extra tensors, variable-loop checkpoints, vision tensors, adapters and draft heads.

## What runs for each token

The published fixed model stores 24 physical layers. The prelude uses layers 0–5, the core uses layers 6–17 three times, and the epilogue uses layers 18–23: 48 logical visits. Weights are shared across visits. Each visit has independent KV and four convolution histories. Passes two and three restart from the prelude output and block bank; learned attention retrieves four messages from the preceding core pass. Learned gain and forget projections modify the query, key, value and feed-forward inputs.

Depth attention mixes normalized completed residual blocks and the current partial block. Attention includes separate local/full layer geometry, GQA, learned query/relative-vector clipping, relative-position tables, logarithmic full-attention scaling, dynamic zero-value sinks and output gates. Full layers project input-dependent short-convolution taps; local layers use static taps. Post-attention and post-FFN convolutions preserve the source residual scaling. No RoPE is substituted for the trained relative attention.

The sigmoid router applies correction bias only when choosing experts. Every selected expert executes; the published model selects all eight per visit. Mixture weights use the original selected sigmoid scores, their normalization and the model's route scale. Fused GGUF gate/up weights use the raw gate in the sigmoid, with separate softcaps on the linear gate factor and up factor. Optional per-expert outer scales apply before the nonlinear activation or after the down projection **on every loop pass**. Final logits are softcapped and restricted to the unpadded vocabulary.

## GGUF NVFP4 and the actual published file

A bounded header read verified the pinned community conversion:

- Repository: `unsloth/Inkling-2-Mini-GGUF`, revision `8078d149286eec7193795413b9e0643da6d11fa1`.
- File: `Mainline_Support/Inkling-2-Mini-UD-Q4_K_M.gguf_file`.
- Advertised complete file: 16,610,544,608 bytes; parsed header: 11,979,744 bytes; 744 tensors.
- Storage formats actually present: F32, Q8_0, Q5_K, BF16 and **40 NVFP4 tensors**. The filename does not mean every tensor uses Q4_K.
- Token vocabulary: 200,058 entries; embedding/output storage: 201,024 rows. Inkling's GPT-4o regex boundaries, direct whole-piece lookup before merges, special tokens and absence of NFC normalization are implemented.

GGML NVFP4 type 40 stores 64 E2M1 values in 36 bytes, with one UE4M3 scale per 16 values. CPU decoding and scalar/selected SIMD dot products operate on those blocks without expanding complete expert tensors. Invalid unsigned scale encodings fail. Separate GGUF expert outer scales are also supported. **This is not a raw safetensors NVFP4 importer or a Vulkan NVFP4 kernel.** GPU type 40 remains explicitly unsupported.

Header validation establishes naming, dimensions, format parsing, tokenizer and template construction. It does not establish the numerical contents of the complete checkpoint. No full pretrained weights were downloaded for this change. The compact header evidence is in `validation/inkling-mainline-header-2026-12-03.json`.

## Memory, failure handling and practical limits

Local attention uses a bounded ring for each logical visit, sized to the trained window or requested context, whichever is smaller. Full attention retains all initialized tokens. The host planner includes all 48 visits, the convolution histories, pending writes, a complete prefill rollback snapshot and scratch. It classifies fused gate/up payloads as routed experts and keeps their cache within the configured RAM ceiling. Fused experts populate that cache on demand; startup reports that automatic expert warmup is skipped for this path.

One token writes provisional state until every visit and the output projection succeed. A failed token preserves committed state. Prefill uses one bounded snapshot so a failure after several successful prompt tokens also restores overwritten ring rows, convolution state and diagnostics. Independent sequences share immutable weights and the bounded expert cache, not attention or convolution state.

The 26.4B published model family still needs substantial storage and host RAM. A 16.61 GB file size is not a 16 GB GPU fit measurement. This baseline uses the CPU; it does not use the RX 9070 XT, ROCm or Vulkan offloading and makes no speed or concurrency improvement claim. Choose context and expert-cache size from actual RAM planning. The implementation provides a numerical foundation for future GPU work.

## Reproducible validation

```bash
python scripts/make_inkling_fixture.py --check
cargo test -p nextora-engine --features experimental-inkling2 inkling
cargo test -p nextora-engine nvfp4
cargo build -p nextora-engine --features experimental-inkling2 --profile test --bin nextora
python scripts/validate-inkling.py --binary target/debug/nextora \
  --output artifacts/inkling-cpu-cli.json
```

The standard-library Python oracle generates its own deterministic untrained weights and computes equations independently. Its full chronological KV histories differ from Rust's bounded local rings. The F32 fixture tests seven tokens, mixed head dimensions, GQA, all 16 logical visits of an eight-layer miniature, all eight selected experts, non-unit outer scales and learned messages. A wider NVFP4 fixture uses four physical layers: a prelude, a two-layer core repeated three times, and a coda, for eight logical visits. Its core contains both full and sliding attention, with eight experts selected from ten at every visit, independent per-expert outer scales and the same byte vocabulary. Its 64-wide expert matrices store actual NVFP4 blocks. Every visit, output, route and final per-visit KV/convolution history is compared with the independently decoded-weight oracle. The 547,136-byte fixture replaced the original 948,064-byte miniature to keep binary publication manageable; the F32 fixture is unchanged, and the validation record preserves the original run separately. Error tolerances reflect F32 versus Python-float accumulation; they are not pretrained parity thresholds.

Tests also cover cache hits, reset, interleaved sequences, transactional failures after ring wrap, unknown/missing tensors, metadata errors, header-only rejection of execution and disabled-feature behavior. CLI checks compare generated token IDs with the independent oracle using CPU with the cache off/on and automatic CPU selection; an additional CLI case executes the NVFP4 fixture, and explicit unsupported GPU requests must fail. CI reproduces fixtures and runs the CLI gate on both configured OS jobs. A separate ignored test accepts an explicitly supplied captured public header; it never downloads weights.

## Primary implementation references

- [Official release](https://thinkingmachines.ai/news/inkling-2-mini/) and [official pinned model config](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9/config.json).
- [Transformers equation implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py).
- [Pinned mainline Inkling graph](https://github.com/ggml-org/llama.cpp/blob/1715275/src/models/inkling2.cpp), [loop graph](https://github.com/ggml-org/llama.cpp/blob/1715275/src/models/inkling2-loop.cpp), [GGUF conversion](https://github.com/ggml-org/llama.cpp/blob/1715275/conversion/inkling2.py) and [tokenizer](https://github.com/ggml-org/llama.cpp/blob/1715275/src/llama-vocab.cpp).
- [NVFP4 block layout](https://github.com/ggml-org/llama.cpp/blob/1715275/ggml/src/ggml-common.h), [decode equations](https://github.com/ggml-org/llama.cpp/blob/1715275/ggml/src/ggml-quants.c) and [per-expert outer scaling](https://github.com/ggml-org/llama.cpp/blob/1715275/src/llama-graph.cpp).
- [Pinned community mainline conversion](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1/Mainline_Support). Its published benchmark claims are not Nextora measurements.
