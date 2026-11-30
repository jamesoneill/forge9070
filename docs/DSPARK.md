# Native learned DSpark experiment

Nextora implements a narrow native reference path for the public
`Qwen3DSparkModel` with a vanilla Markov head. It runs the learned draft backbone,
projects and caches target features, applies the Markov correction and confidence
head, and checks every emitted token against ordinary greedy Qwen3 target
decoding.

Build with `experimental-dspark` and use `dspark-generate`. The drafter executes
on the CPU using native GGUF tensor operations. The target must be an explicitly
selected CPU or hybrid dense Qwen3 model. This is a runnable numerical reference:
resident learned draft execution, stochastic acceptance, calibrated load-aware
scheduling, pretrained-model parity and a hardware speedup remain unverified or
unimplemented as identified below.

The separate [prompt-lookup experiment](SPECULATIVE-DECODING.md) uses
`speculate`; it does not load DSpark weights.

## Supported source and conversion

The implementation follows the official
[DeepSpec repository](https://github.com/deepseek-ai/DeepSpec) and
[DSpark paper](https://arxiv.org/abs/2607.05147). The checked source artifact is
[deepseek-ai/dspark_qwen3_4b_block7](https://huggingface.co/deepseek-ai/dspark_qwen3_4b_block7),
revision `3457dff1417cb84927f6098a5fcb7cee85c934b7`.

That artifact declares five draft layers, hidden width 2,560, 32 query heads,
eight KV heads, head dimension 128, a seven-token fixed block, vanilla Markov
rank 256, and target decoder-block taps `[1, 9, 17, 25, 33]`. Its 64 BF16 tensors
occupy a 2,786,273,970-byte safetensors file. The repository fixture records the
retrieved public config and header. The full pretrained weights and matching
4B target were not downloaded or executed for this validation.

Convert a locally downloaded artifact and bind it to the intended target GGUF:

```bash
python scripts/convert_dspark.py \
  --config path/to/config.json \
  --safetensors path/to/model.safetensors \
  --target-gguf path/to/qwen3-4b.gguf \
  --output path/to/dspark-qwen3-4b.gguf \
  --source-model deepseek-ai/dspark_qwen3_4b_block7 \
  --source-revision 3457dff1417cb84927f6098a5fcb7cee85c934b7
```

The converter is standalone Python and preserves the original F32, F16 or BF16
tensor bytes. It rejects unsupported model variants, malformed shapes, extra or
missing tensors, overlapping or truncated ranges, duplicate JSON keys,
non-finite source weights, changed source inputs and an existing output. It does
not download a checkpoint or infer compatibility from its filename.

The experimental GGUF architecture is `nextora_dspark`, schema version one.
Original Hugging Face tensor names are retained. Full source config and declared
provenance remain in metadata. This is a Nextora-specific draft schema, not a
claim of generic GGUF inference-engine support.

A canonical SHA-256 digest binds every sorted `tokenizer.*` metadata item of the
selected target, including types, lengths, array elements and scalar bytes. The
runtime also checks target hidden width, layer count and vocabulary. Tokenizer
binding prevents accidental tokenizer substitutions; it is not a cryptographic
proof that arbitrary target weights or a fine-tune match the draft's training
base. Use the declared matching target revision and validate the pair.

## Run the learned path

```bash
cargo build --release --locked -p nextora-engine --features experimental-dspark
target/release/nextora dspark-generate \
  --model path/to/qwen3-4b.gguf \
  --draft path/to/dspark-qwen3-4b.gguf \
  --backend cpu --ctx 4096 --prompt "Your raw prompt" --max-tokens 128 \
  --draft-ram-mib 4096 --confidence-threshold 0 --verify-baseline
```

Use `--backend hybrid` to select the existing diagnostic target projection
bridge. That does not put the learned draft backbone on the GPU. `auto` and
resident `vulkan` are rejected for this command because resident target hidden
taps are not implemented. The service and ordinary generate command are
unchanged. On Windows use `target\release\nextora.exe` with PowerShell syntax.

The command emits JSON with token IDs and text, finish reason, target/draft
timings, proposal/acceptance/rejection counts, confidence pruning, actual cache
capacity, the draft memory plan and backend report. `--verify-baseline` runs a
fresh ordinary greedy target sequence and compares all emitted IDs and finish
reason. A mismatch returns failure after the report is printed.

## Implemented equations and state contract

1. A configured target tap `i` is the residual after decoder block `i`.
   Official target forwarding selects Hugging Face `hidden_states[i + 1]`;
   tuple entry zero is the embedding output. The selected rows are concatenated
   in strictly increasing order. This path rejects the final decoder block,
   whose final tuple entry is normalized, rather than silently substituting a
   different tensor.
2. The concatenated target row passes through the draft `fc` projection and
   `hidden_norm`. Each draft layer derives target K/V directly from that shared
   row. K receives its per-head norm and the target token's RoPE position.
   Target features do not pass through the noise input layer norm.
3. A draft call sees the already executed target prefix and a newly chosen,
   not-yet-executed target anchor. It embeds that anchor in block row zero and
   the mask token in the remaining rows. Each draft layer applies Q/K head
   normalization, split-half RoPE, attention to the complete target prefix and
   **all** fixed-block noise rows, then its residual SwiGLU feed-forward path.
   Ordinary causal token stepping cannot replace that full-block attention.
4. After final norm and the language-model head, the vanilla Markov head adds
   a low-rank correction derived from the preceding predicted token. The first
   preceding token is the anchor. The confidence head sees the normalized
   hidden row and, when configured, the same preceding-token Markov embedding.
   Row zero predicts the token after the anchor.
5. Every call computes the complete trained block before a requested output
   count or confidence threshold truncates its proposed prefix. Confidence
   pruning stops at the first row below the threshold. Near the draft position
   limit, where a complete block cannot fit, generation continues with ordinary
   target steps.

Target rows are cached once per executed token. Temporary noise K/V is removed
on success and on error. State has loaded-model ownership, context bounds and
checked allocation limits. The target executes the anchor and accepted
candidates only; a rejected candidate is never executed in the learned
reference path. The next target argmax supplies the correction. This produces
the same greedy sequence independently of draft acceptance.

Supported geometry is deliberately strict: ordinary dense Qwen3 target,
full-attention Qwen3 draft layers, default RoPE, SiLU, no attention/MLP bias,
no dropout, no tied embedding, and vanilla Markov. Other head variants, sliding
attention and scaled RoPE fail with an error.

## Separate draft memory admission

The target host planner does not include the draft. `--draft-ram-mib` is a
separate checked total reserve containing all mapped draft weight pages,
per-layer projected target K/V plus a temporary full noise block, norm vectors,
target feature staging and bounded attention/head scratch.

Admission uses the validated config and mapped byte count **before** decoding
norm tensors or reserving context vectors. It also checks currently available
RAM after preserving the target's page allowance, sequence state, expert cache
and OS margin. It cannot silently borrow those reserves. Full target feature
history is not retained: each feature row is projected into cached K/V once.

The JSON reports planned bytes and actual allocated draft KV capacity. This is
a conservative admission estimate, not a promise about process RSS or operating
system page residency.

## Reproducible numerical checks

```bash
python scripts/test-convert-dspark.py
python scripts/make_dspark_fixture.py --check
cargo test --locked -p nextora-engine --features experimental-dspark \
  --lib dspark::tests
cargo build --locked -p nextora-engine --features experimental-dspark --bin nextora
target/debug/nextora dspark-generate \
  --model tests/fixtures/tiny-dspark-target.gguf \
  --draft tests/fixtures/tiny-dspark.gguf \
  --backend cpu --ctx 32 --prompt ABZA --max-tokens 11 \
  --draft-ram-mib 64 --ram-margin-mib 0 --verify-baseline
```

The original untrained fixture has independent float64 equations for target
post-block taps and final logits; projected target context K/V; every draft
hidden/logits row; sequential Markov predecessors; and confidence outputs.
A separate BF16 draft fixture evaluates the complete backbone after independently
rounding weights to BF16. Context append and repeated proposal calls must leave
initialized caches intact. Controlled proposals exercise full and partial
acceptance, rejection, short final blocks, confidence pruning and position-limit
fallback. Ordinary target output is compared across output budgets.

These tests establish synthetic equation and protocol agreement. The official
checkpoint manifest establishes format/geometry compatibility only. Neither
establishes pretrained full-model parity, acceptance rate or target hardware
performance. A complete pinned target/draft execution, representative prompts,
quality checks and repeated physical-hardware measurements remain required
before making those claims.

## Reference provenance

The implementation and fixture equations were authored independently; no
upstream execution code was copied. Public reference contracts are:

- [Qwen3 DSpark backbone](https://github.com/deepseek-ai/DeepSpec/blob/main/deepspec/modeling/dspark/qwen3/modeling.py),
  reviewed Git blob `24d44416f88e6215d7c7a9811f60ca65d883b62f`.
- [Draft operations](https://github.com/deepseek-ai/DeepSpec/blob/main/deepspec/eval/dspark/draft_ops.py),
  reviewed Git blob `753a56d914a5c00c74dbf318adf66e6a2cb23ea6`.
- [Common draft operations](https://github.com/deepseek-ai/DeepSpec/blob/main/deepspec/modeling/dspark/common.py),
  reviewed Git blob `76d908a4b54e09f3384b6a78f2c18a4b36f59f98`.
- [Markov head](https://github.com/deepseek-ai/DeepSpec/blob/main/deepspec/modeling/dspark/markov_head.py)
  and [target forwarding](https://github.com/deepseek-ai/DeepSpec/blob/main/deepspec/modeling/target_forward.py).
