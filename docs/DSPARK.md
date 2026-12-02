# Native learned DSpark

Nextora implements the public vanilla `Qwen3DSparkModel` with a CPU reference
and a resident Vulkan drafter. The learned backbone, target-feature projection,
persistent draft K/V, Markov correction and confidence head run in the selected
native backend. Dense Qwen3 target verification supports serial execution or
bounded blocks with post-layer feature taps. Generation supports exact greedy
decoding and distribution-preserving speculative sampling.

Build with `experimental-dspark` and use `dspark-generate`. This remains an
explicit CLI experiment: ordinary generation and HTTP serving do not select it.
The separate [prompt-lookup experiment](SPECULATIVE-DECODING.md) uses
`speculate` and does not load DSpark weights.

## Supported source and conversion

The implementation follows the official
[DeepSpec repository](https://github.com/deepseek-ai/DeepSpec/tree/005e03b81cec38b7da6399833d609ee89a2587f2)
and [DSpark paper](https://arxiv.org/abs/2607.05147). The checked artifact is
[deepseek-ai/dspark_qwen3_4b_block7](https://huggingface.co/deepseek-ai/dspark_qwen3_4b_block7/tree/3457dff1417cb84927f6098a5fcb7cee85c934b7),
revision `3457dff1417cb84927f6098a5fcb7cee85c934b7`.

It has five draft layers, hidden width 2,560, 32 query heads, eight KV heads,
head dimension 128, a fixed seven-token block, vanilla Markov rank 256 and
target decoder-block taps `[1, 9, 17, 25, 33]`. All 64 BF16 tensors in the
2,786,273,970-byte source were downloaded, hash-verified and executed in the
[1 December pretrained drafter check](validation/dspark-pretrained-2026-12-01.json).
That check uses declared synthetic target features. The matching pretrained
Qwen3 target was not executed, so full-pair acceptance and language quality
remain unverified.

Convert a local artifact and bind it to the intended target GGUF:

```bash
python scripts/convert_dspark.py \
  --config path/to/config.json \
  --safetensors path/to/model.safetensors \
  --target-gguf path/to/qwen3-4b.gguf \
  --output path/to/dspark-qwen3-4b.gguf \
  --source-model deepseek-ai/dspark_qwen3_4b_block7 \
  --source-revision 3457dff1417cb84927f6098a5fcb7cee85c934b7
```

The standalone converter preserves F32, F16 and BF16 tensor bytes. It rejects
unsupported variants, malformed shapes, extra/missing tensors, overlapping or
truncated ranges, duplicate JSON keys, nonfinite weights, changed inputs and
an existing output. It does not execute remote model code.

The experimental GGUF architecture is `nextora_dspark`, schema one, with
original tensor names and source provenance. A canonical SHA-256 digest binds
all sorted `tokenizer.*` metadata of the selected target. Runtime checks also
require matching hidden width, layer count and vocabulary. This prevents
accidental tokenizer substitutions; it does not prove an arbitrary fine-tune
matches the draft's training base. Use the declared matching target revision.

## Build and run

```bash
cargo build --release --locked -p nextora-engine --features experimental-dspark

target/release/nextora dspark-generate \
  --model path/to/qwen3-4b.gguf --draft path/to/dspark-qwen3-4b.gguf \
  --backend vulkan --draft-backend vulkan --ctx 4096 \
  --prompt "Your raw prompt" --max-tokens 128 \
  --draft-ram-mib 4096 --confidence-policy fixed --verify-baseline
```

On Windows use `target\release\nextora.exe` and PowerShell continuation syntax.
The target still requires explicit backend selection. `--backend auto` may
select CPU during hardware admission and reports that selection; an explicit
Vulkan choice never falls back during execution.

| Option | Result |
|---|---|
| `--draft-backend auto` (default) | Resident Vulkan draft with a resident Vulkan target; CPU draft otherwise |
| `--draft-backend cpu` | Native CPU drafter with CPU, hybrid or resident Vulkan target |
| `--draft-backend vulkan` | Requires a resident Vulkan target; both share one device and allocation cap |
| `--verification auto` (default) | Blocks for resident Vulkan or adaptive confidence; serial otherwise |
| `--verification serial` | Execute only the anchor and accepted prefix; fixed confidence policy required |
| `--verification block` | Bounded block verification; CPU/hybrid are serial numerical references |
| `--confidence-policy fixed` (default) | Stop the proposal prefix at its first confidence below the threshold |
| `--confidence-policy adaptive` | Calibrate confidence and select prefixes from prior measured block costs |

The JSON identifies the actual backend, memory plan, target verification mode,
sampling parameters, proposal/acceptance/rejection counts, discarded target work,
timings and initialized cache position. `--verify-baseline` checks every emitted
greedy token and the finish reason against a fresh ordinary target sequence; a
mismatch returns failure. Its follow-up timing is not a controlled speed comparison.

### Sampling

```bash
target/release/nextora dspark-generate \
  --model path/to/qwen3-4b.gguf --draft path/to/dspark-qwen3-4b.gguf \
  --backend vulkan --ctx 4096 --prompt "Your raw prompt" --max-tokens 128 \
  --temperature 0.8 --top-k 40 --top-p 0.95 --seed 123 \
  --confidence-policy adaptive
```

Temperature zero is exact greedy decoding. Positive temperatures apply
temperature scaling, then optional top-k, then top-p to both target and proposal
logits. Top-k zero retains the full vocabulary. Ties use ascending token ID.

For a proposal token `y`, let `p` be the normalized target distribution and
`q` the distribution actually used to sample that proposal. Accept with
`min(1, p[y]/q[y])`. On rejection, draw the correction from normalized
`max(p-q, 0)` and carry that exact token into the next iteration. This is the
distribution-preserving rule in
[Leviathan et al., ICML 2023](https://proceedings.mlr.press/v202/leviathan23a.html).
It also handles different top-k/top-p supports. Invalid or nonfinite
distributions fail explicitly.

Separate SplitMix64 streams supply proposal and target/acceptance draws.
A seed is reproducible for the same fixed policy and numerical execution;
different backends or timing-driven adaptive decisions may change draw order.
`--verify-baseline` therefore requires temperature zero. Matching a conventional
sampler's token IDs at the same seed is not the definition of distributional
correctness.

### Confidence calibration and measured scheduling

The fixed policy retains the first prefix above `--confidence-threshold`.
Adaptive mode first explores bounded verification lengths, then compares
expected accepted-prefix reward with observed verification and draft costs.
It uses a ten-bin confidence calibration table with a small prior, and
exponentially smoothed wall-clock costs from completed blocks. Only actually
examined candidates become acceptance observations. Reports expose bin counts,
Brier score, calibration error, sampled lengths and cost estimates.

Prefix selection is a causal stopping rule. It uses earlier completed-block
measurements and confidences available before each candidate is sampled.
A future confidence or the current block's realized duration cannot resurrect
an earlier rejected prefix. This matters for preserving the proposal sampling
law.

This is per-request calibration and latency adaptation. Wall time includes
contention, but the implementation does not inspect a global request queue,
measure GPU utilization or implement the multi-request production scheduler
described in DeepInfer. No speedup follows from enabling it alone.

## Equations and state contract

1. Target tap `i` is the residual after decoder block `i`, before final RMS
   normalization. It corresponds to upstream `hidden_states[i+1]`. Tap rows
   are concatenated in strictly increasing layer order. The final decoder
   block is rejected because its upstream tuple entry is already normalized.
2. The concatenated row passes through draft `fc` and `hidden_norm`. Each
   draft layer projects K/V from that shared row; K receives per-head norm
   and target-position RoPE. Target features bypass the noise input norm.
3. A draft call sees the committed target prefix and a known, unexecuted anchor.
   Row zero embeds the anchor; remaining rows embed the mask token. Every layer
   applies Q/K norms, split-half RoPE, attention to the complete context and
   **all** trained noise rows, then residual SwiGLU. Causal one-token stepping
   cannot replace this bidirectional fixed-block computation.
4. After final norm and the LM head, the vanilla Markov head adds its low-rank
   correction from the preceding sampled proposal token; the first predecessor
   is the anchor. The confidence head sees that row and, when configured, the
   same predecessor's Markov embedding.
5. Every proposal computes the complete trained block. Output limits and
   confidence selection only shorten the returned prefix. Near the position
   limit, generation uses ordinary target steps instead of a partial noise block.

For N proposals, block verification executes
`[anchor, proposal[0], ..., proposal[N-2]]`. Thus a maximum 32-proposal block
uses 32 target inputs, not 33. Row i predicts proposal i. After rejection,
the target rewinds to the anchor plus the accepted prefix and the draft receives
only those committed tap rows. If every candidate is accepted, the final one
becomes the next known anchor. It is emitted exactly once. EOS is never emitted
or committed as an ordinary generated token.

CPU serial verification avoids executing a rejected suffix. Resident Vulkan
records the dense target graph, logits, hidden outputs and taps in one candidate
submission; token graphs are still sequential within it. KV-capacity growth
can require a separate preparatory copy submission. Temporary draft noise K/V
never becomes committed context. Model ownership, initialized lengths, context
bounds and nonfinite status checks apply to both backends.

Supported geometry is intentionally strict: ordinary dense Qwen3 target,
full-attention draft layers, default RoPE, SiLU, no attention/MLP bias, dropout
or tied embeddings, and vanilla Markov. Unsupported geometry fails with an error.

## GPU execution and memory

The resident draft retains native F32/F16/BF16 matrix weights; normalization
vectors are F32. Draft context and noise K/V are resident F32, independently
of the target's KV storage choice. One submission evaluates the full backbone,
then each Markov/confidence head row is computed on GPU and read for explicit
host sampling/control. Context projection and cache appends also run on GPU.
No CPU matrix fallback or external inference engine is used.

The drafter shares the target's Vulkan device and hard allocation budget.
Admission checks complete weight/cache/scratch payloads, storage-buffer limits
and dispatch bounds before uploading. The allocator enforces actual aligned
allocation sizes. Reports distinguish payload estimates and live allocations.

`--draft-ram-mib` is a separate conservative host peak cap for mapped draft
pages, projected-context/noise cache allowance, norm/features/head workspaces,
retained proposal distributions, sorting/residual scratch and bounded upload
staging. The upload allowance is the largest tensor staging chunk, capped at
16 MiB. A GPU drafter does not allocate a duplicate CPU KV cache, although its
host admission estimate conservatively retains that allowance.

The target's page/state/cache/OS reserves remain protected. Bounded target
verification rows are reserved separately, including a resident readback buffer
and returned host rows. Combined logits, hidden outputs, taps and finite-status
payloads are limited to 128 MiB per block. Admission estimates are not promises
about operating-system page residency or process RSS.

## Reproducible checks and evidence

```bash
python scripts/test-convert-dspark.py
python scripts/make_dspark_fixture.py --check
cargo test --locked -p nextora-engine --all-features --lib dspark
cargo test --locked -p nextora-engine --all-features --lib speculative_sampling
NEXTORA_VULKAN_TEST=1 cargo test --locked -p nextora-engine --all-features \
  --lib dspark_vulkan -- --ignored --test-threads=1
NEXTORA_VULKAN_TEST=1 cargo test --locked -p nextora-engine --all-features \
  --lib speculative -- --ignored --test-threads=1
```

The synthetic F32/F16/BF16 fixtures have independent float64 backbone,
logits/hidden/confidence, target-tap and cache references. A broad-distribution
target exercises nontrivial stochastic rejection, residual EOS correction,
accepted EOS, repeatability and serial/block equivalence. Controlled proposals
cover full32 blocks, partial acceptance, output limits and rollback. Analytic
mass identities and a 100,000-draw distribution test check the sampling rule.

The complete trained BF16 drafter was also checked against bounded NumPy
float64 equations over its exact original weights. Two seven-row blocks cover
2,127,104 logits, 35,840 hidden values and all associated KV/confidence outputs.
All values met the predeclared tolerance `5e-4 + 5e-5*abs(reference)`; maximum
logit error was `5.88315e-5`, and all 14 full-block argmax IDs matched.
The [record](validation/dspark-pretrained-2026-12-01.json) preserves source,
tensor, reference and converted hashes. Downloaded weights are not committed.

The reproduction tools are `scripts/fetch_dspark_validation.py`,
`scripts/reference_pretrained_dspark.py`, and the explicitly ignored
`dspark::pretrained_tests::pretrained_draft_matches_independent_reference`
test. The latter requires `NEXTORA_DSPARK_MODEL`, `NEXTORA_DSPARK_REFERENCE`
and `NEXTORA_DSPARK_REPORT`; inspect the scripts' help for bounded preparation.

Synthetic software-Vulkan agreement and pretrained CPU drafter agreement do
not establish full pretrained target/draft acceptance, long-context quality
or RX 9070 XT speed. Those remain separate measurements.

## Reference provenance

The implementation and fixture equations were authored independently; upstream
execution code was not copied. Reviewed public contracts include:

- [Qwen3 DSpark backbone](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark/qwen3/modeling.py),
  Git blob `24d44416f88e6215d7c7a9811f60ca65d883b62f`.
- [Draft operations](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/eval/dspark/draft_ops.py),
  Git blob `753a56d914a5c00c74dbf318adf66e6a2cb23ea6`.
- [Common operations](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark/common.py),
  Git blob `76d908a4b54e09f3384b6a78f2c18a4b36f59f98`.
- [Markov head](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark/markov_head.py)
  and [target forwarding](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/target_forward.py).
