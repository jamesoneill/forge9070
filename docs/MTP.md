# Native Qwen35 multi-token prediction

`mtp-generate` executes a trained NextN/MTP block stored in a dense `qwen35`
GGUF. It is an opt-in native CPU and diagnostic hybrid correctness baseline,
behind `experimental-mtp`. Every emitted token is checked against ordinary
exact-greedy target decoding. Ordinary chat/server generation does not enable it.

The implementation runs the actual embedding/hidden fusion projection, gated
attention, dense feed-forward block and shared language-model head. Its proposals
are produced by model tensors. Prompt lookup (`speculate`) and the separately
trained DSpark drafter (`dspark-generate`) remain different experiments.

## Run it

```bash
cargo build --release --locked -p nextora-engine --features experimental-mtp
target/release/nextora mtp-generate \
  --model path/to/dense-qwen35-with-mtp.gguf --backend cpu \
  --ctx 4096 --prompt 'Write a small Rust parser.' --max-tokens 128 \
  --draft-tokens 3 --mtp-ram-mib 512 --verify-baseline
```

Windows uses `target\release\nextora.exe`. `--backend hybrid` uses the existing
bounded native Vulkan projection policy with CPU attention/recurrent state.
This feature adds no ROCm dependency. A resident Vulkan MTP graph and its physical
RX 9070 XT performance have not been implemented or measured by this change.

A checkpoint must have exactly one complete NextN block, with the same vocabulary
as its target. The block is stored after the main layers and declared by
`qwen35.nextn_predict_layers = 1`. Its required tensors include `attn_norm`,
attention/FFN weights, `nextn.eh_proj`, `nextn.enorm` and `nextn.hnorm`.
`nextn.embed_tokens`, `nextn.shared_head_head` and
`nextn.shared_head_norm` can be explicit; otherwise the corresponding target
embedding, output head and final norm are shared. An export that omits the draft
input norm can still run ordinary target inference but is rejected for MTP.

The method supports text-only dense `qwen35`, including compatible dense Qwen
variants using that GGUF architecture. It does not infer support from a filename
or model marketing name. MoE MTP, sidecar files, reduced draft vocabularies,
multiple distinct MTP blocks, stochastic sampling and HTTP integration are not
supported. Model licences and actual quantized weight sizes remain those of the
chosen checkpoint; this feature does not make large checkpoints fit in 16 GB.

## Hidden-state and position contract

The graph follows the current primary implementations, checked on 2026-12-03:

- [llama.cpp Qwen35 target and MTP graphs](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen35.cpp).
- [llama.cpp MTP sequence driver](https://github.com/ggml-org/llama.cpp/blob/master/common/speculative.cpp).
- [vLLM Qwen3.5 MTP layer](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5_mtp.py).
- [GGUF Qwen tensor conversion](https://github.com/ggml-org/llama.cpp/blob/master/conversion/qwen.py).

At position `p`, the MTP block combines token `x_p` with normalized `h_nextn`
from position `p-1`. Both target and recursive draft hidden rows have passed
their final RMS norm; the MTP fusion applies its own `hnorm`/`enorm` as specified
by those graphs. Position zero uses an all-zero previous hidden row. GGUF
normalization weights already contain the converter's zero-centred `+1`.

The block has an independent attention cache. Prompt catch-up consumes every
prompt token with the preceding target hidden row. A generation round starts
with a target-selected seed token, then produces up to 32 recursive MTP
proposals. The target evaluates the seed and proposals serially. Acceptance
requires the target's exact argmax, with the lowest token ID winning ties.

On a rejection, one recurrent checkpoint restores every DeltaNet matrix and
convolution buffer. Attention history is truncated to the checkpoint, and only
the accepted prefix is replayed. The rejected suffix cannot contaminate the
following target step. Draft KV is then rebuilt from the verified target hidden
rows, including after full acceptance: recursive draft hidden rows must not be
retained as if they were target rows. Verified EOS ends generation without
emitting EOS. Target and draft histories finish aligned.

## Memory and performance boundaries

`--draft-tokens` accepts 1–32, in addition to the single target-selected seed.
Verification outputs are capped at 128 MiB. `--mtp-ram-mib` bounds the additional
full-context draft KV, scratch arrays and output buffers; its default is 512 MiB.
The command checks these reserves alongside target and OS reserves before
allocating request states. A single target recurrent snapshot is already covered
by the ordinary target state planner, independent of draft length. No per-token
stack of recurrent snapshots is created.

The JSON report includes accepted/discarded proposals, verification work,
recurrent replay work, draft catch-up work and reserved bytes. `--verify-baseline`
runs a fresh ordinary target sequence and compares every token and finish
reason. A mismatch makes the command fail after printing the report.

Serial target verification still performs the full target computation for every
candidate. Drafting, rejected candidates and replay add work. This baseline
establishes native trained-head execution and rollback correctness; it does not
establish an inference speedup. A future accelerated verifier needs independent
logit/state parity tests before any throughput claim. Baseline timings are a
single follow-up run with warm caches, not a controlled benchmark.

## Reproduce the correctness checks

```bash
python scripts/make_qwen35_fixture.py tests/fixtures/tiny-qwen35.gguf --check
python scripts/make_qwen35_fixture.py tests/fixtures/tiny-qwen35-mtp.gguf --mtp --check
cargo test --locked -p nextora-engine --features experimental-mtp --lib mtp
cargo test --locked -p nextora-engine --features experimental-mtp --lib qwen35
cargo run --locked -p nextora-engine --features experimental-mtp --bin nextora -- \
  mtp-generate --model tests/fixtures/tiny-qwen35-mtp.gguf --backend cpu \
  --ctx 64 --prompt abc --max-tokens 12 --draft-tokens 3 \
  --mtp-ram-mib 8 --ram-margin-mib 0 --verify-baseline
```

The deterministic fixture is untrained and requires no downloaded model or
Python package. Its independent scalar interpreter checks full-vocabulary MTP
logits, hidden rows and KV contents through prompt catch-up and a recursive
chain. Rust tests additionally exercise every important rejection boundary,
continuation after restoration, mid-block errors, EOS, context/memory limits,
missing weights, shared-head fallbacks and state ownership. Existing target
scalar references must remain unchanged. These tests validate equations and
control flow; pretrained MTP parity, model quality and physical GPU performance
remain unverified.
