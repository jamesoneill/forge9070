# Native Olmicro base-model inference

Nextora executes the released Ai2 Olmicro architecture on the **native CPU**
backend. It is a separate implementation with a separate `olmicro` GGUF schema.
It does not delegate inference to Python, Transformers, llama.cpp, ROCm or a
remote service. `--backend auto` chooses CPU before GPU discovery; explicit
Vulkan and hybrid requests are rejected. No Radeon performance claim is made.

The release comprises 275M, 450M, 810M, 1.4B and 2.7B base models. These weights
are not instruction tuned. Use raw text continuation; the HTTP chat renderer
rejects a fabricated ChatML wrapper and tool routing. Having special tokens
named `im_start` and `im_end` in the vocabulary does not establish chat training.

## Convert a local checkpoint

Place the publisher's `config.json`, `tokenizer.json`, `tokenizer_config.json`
and single-file `model.safetensors` in one local directory. The converter does
not fetch files or execute their Python model code. It validates the complete
tensor manifest and exact tokenizer behavior before publishing a new output.

```bash
python3 scripts/convert_olmicro.py \
  --model-dir /path/to/olmicro-275m-base \
  --source-model allenai/olmicro-275m-base \
  --source-revision 04437a6ce781aa9fbd3063f74d372cf7e1999c06 \
  --output /path/to/olmicro-275m-base.gguf

cargo run --release -p nextora-engine -- inspect \
  --model /path/to/olmicro-275m-base.gguf --ctx 8192
cargo run --release -p nextora-engine -- generate --backend cpu \
  --model /path/to/olmicro-275m-base.gguf --ctx 8192 \
  --prompt 'The capital of France is' --max-tokens 64
```

F32, F16 and BF16 tensor bytes are preserved. Short convolution singleton axes
are removed without changing their data order; no normalization offset, head
permutation, quantization or weight approximation is applied. The output uses
Nextora's `olmicro.schema_version=1`; support by another GGUF runtime is not
implied. Sharded safetensors and automatic weight downloads are not implemented
by this converter.

The published 275M safetensors file is 551,009,096 bytes. Weight size is not the
total RAM requirement. Native activations, attention history and recurrent state
use F32; each concurrent request has independent state. The memory planner
charges only full-attention layers for token-growing KV and separately reserves
three copies of GDN state for current/pending execution and transactional prompt
rollback. It also reserves context growth and working buffers. Start with a
modest context and inspect the reported memory plan.

## Architecture contract

The implementation follows the publisher's explicit `layer_types`, not an
assumed every-fifth-layer pattern. Its distinguishing operations are:

- No positional embeddings or RoPE; embedding scaling followed by learned RMS
  normalization.
- Direct RMS scales, with both pre- and post-normalization on the mixer and FFN
  branches before each residual addition.
- Full attention with per-head Q/K RMS normalization and an independent sigmoid
  output gate; grouped KV heads retain the publisher's order.
- Gated DeltaNet with separate Q, K and V projections and causal depthwise
  convolutions; separate decay, beta and output-gate projections. Beta spans
  `[0,2]` when negative eigenvalues are enabled. Expanded key/query heads use
  `repeat_interleave` grouping. The output gated RMSNorm uses epsilon `1e-5`.
- Untied input/output embeddings and dense SwiGLU FFNs.

Convolution and recurrent state commit only after the entire token succeeds.
Prompt failures restore the complete previous recurrent state and truncate
attention history; requests never share mutable state. Native CPU prefill is a
serial token path that omits intermediate vocabulary projections.

The tokenizer reconstructs the exact byte BPE and cl100k-style one-to-three
digit grouping. It applies no NFC normalization, no BOS/EOS insertion and no chat
template. The published tokenizer has 100,278 entries while the model has
100,352 output rows. Unused output rows remain addressable by the model and
decode to empty text, matching the publisher's tokenizer. Only the configured
EOS terminates base-model generation; ChatML-looking markers are not added as
extra stop conditions.

## Validation and limits

The test fixtures are synthetic and untrained. Five mixed layers exercise
grouped attention, unequal query/key/value dimensions, repeated GDN heads,
separate convolutions, both peri-norms, and stored F32/F16/BF16 weights. An
independent NumPy oracle evaluates the full sequence layer by layer; Rust uses
token-by-token execution. Tests compare every output logit, final hidden state,
initialized KV value and recurrent state over eight positions. They also cover
chunk continuation, reset, owner identity, injected failures, malformed model
metadata, memory planning and CPU-only selection.

The pinned Ai2 PyTorch implementation was separately executed on the same
synthetic tensors with Torch 2.11.0+cpu and Transformers 5.12.1, without FLA.
Full prefill, cached token decode and cached chunk continuation matched the
independent oracle. See
[reference results](validation/olmicro-reference-2026-12-03.json).

The actual 275M safetensors **header only** was inspected: all 192 tensor names,
shapes and BF16 dtypes match the converter. The exact official tokenizer is
tested across 103,607 cases, including all distinct decoded vocabulary spellings,
multilingual and boundary inputs, and deterministic fuzz cases. See
[tokenizer results](validation/olmicro-tokenizer-2026-12-03.json).

Full pretrained weights were not loaded for inference. These results establish
the tested architecture equations and tokenizer reconstruction; pretrained
quality, all released checkpoints, long-context quality, Radeon execution and
useful-model throughput remain unverified.

Reproduce the ordinary tests with (the converter test fixture helper requires
NumPy; the converter itself uses only the Python standard library):

```bash
python3 scripts/test-convert-olmicro.py
cargo test -p nextora-engine olmicro
```

Regenerating goldens requires NumPy:

```bash
python3 scripts/make_olmicro_fixture.py
```

`scripts/verify_olmicro_hf.py` accepts a local directory containing the publisher's
`configuration_olmicro.py` and `modeling_olmicro.py` at the revision below. It
verifies their SHA256 values before importing them, does not download anything,
and creates only synthetic weights. Run it in a separate CPU environment with
Torch 2.11.0, Transformers 5.12.1 and NumPy; omit flash-linear-attention:

```bash
python3 scripts/verify_olmicro_hf.py --reference-dir /path/to/pinned-reference \
  --report /path/to/reference-results.json
```

## Primary sources and attribution

- [Ai2 release announcement, 30 November 2026](https://huggingface.co/blog/allenai/olmicro)
- [Official 275M checkpoint, pinned revision](https://huggingface.co/allenai/olmicro-275m-base/tree/04437a6ce781aa9fbd3063f74d372cf7e1999c06)
- [Official source and runtime instructions](https://github.com/allenai/olmicro)
- [Technical report](https://allenai.org/papers/olmicro)
- [Reference notice](olmicro-reference-NOTICE.md)

The implementation and synthetic fixtures are Nextora MIT code. Ai2's model
release and reference implementation are Apache-2.0. Preserve their licence and
attribution when distributing converted pretrained weights.
