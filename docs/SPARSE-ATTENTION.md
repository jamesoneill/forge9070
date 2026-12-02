# Experimental sparse online-softmax attention

The native Rust and Vulkan Qwen4Exp paths can evaluate attention over the
existing QSA-selected cells with tiled online softmax. The implementation is
opt-in. It has synthetic CPU and software-Vulkan correctness coverage; physical
GPU speed and pretrained-model quality are not established by those checks.

## Enable the implementation

Build with the experimental feature:

```bash
cargo build --release --locked -p nextora-engine --features experimental-sparse-attention
```

Set `NEXTORA_SPARSE_FLASH_ATTENTION=1` before loading a Qwen4Exp model. Unset
the variable or set it to `0` to retain the original attention path. Other
values are errors. The setting is captured at model load, so restart the
process after changing it. A request without the feature, without a QSA
indexer, or with a head width outside 1–256 fails explicitly. A requested
Vulkan path also fails if its experimental shader is unavailable.

In PowerShell, use `$env:NEXTORA_SPARSE_FLASH_ATTENTION = '1'`; use `'0'`
for the comparison run.

## Equations and storage

QSA pooling, ranking and selection are unchanged. Each selected four-token
pool and the incomplete trailing pool contribute the same cells as the
original implementation. Grouped-query head mapping, attention scaling,
output gating and the full KV history are preserved. The implementation does
not prune additional tokens or omit selected experts.

The CPU and hybrid paths process 16 selected cells at a time. Each tile
updates a running maximum, denominator and weighted-value vector, rescaling
the previous accumulators when the maximum changes. A stack array of 16
scores replaces the materialized selected-cell score vector.

The Vulkan path uses a separate shader module with two operations. Operation
135 assigns one 128-lane workgroup to each query head and 512-cell chunk.
It processes 16-cell tiles and writes each chunk's maximum, denominator and
unnormalized weighted-value vector. Operation 136 merges those partials with
the same stable rescaling rule. Empty trailing chunks contribute zero.
Shared memory and ordinary F32 arithmetic are sufficient; no HIP runtime,
CUDA dependency, subgroup extension or tensor-core operation is required.

For query heads `H`, selected-cell capacity `C` and head width `D`, scratch
storage in floats is:

```text
H * ceil(C / 512) * (D + 2) + 1
```

The final float is a dummy binding. The original score storage is `H * C`
floats. At small capacities the partial buffer can be larger. The existing
device allocation budget accounts for it; enabling the path does not
shorten KV history to make room. With the option disabled, no partial buffer
is allocated.

Both implementations reject invalid geometry and nonfinite selected
results. Selected cell IDs must be ordered, integral and in bounds. The
Vulkan module validates IDs before dereferencing KV. Cells omitted by QSA
are never read by the new attention kernel. Tests fill omitted KV rows with
NaNs to exercise that property.

Floating-point reduction order changes, so parity uses a stated tolerance
against independent F64 softmax and the existing full-model path. Universal
bit-for-bit equivalence is not claimed.

The algorithm follows the online softmax recurrence described by
[Milakov and Gimelshein](https://arxiv.org/abs/1805.02867) and tiled exact
attention described by [Dao et al.](https://arxiv.org/abs/2205.14135).
This is a native implementation of those principles over Nextora's existing
QSA cells, not an imported FlashAttention package.

## Diagnostics and comparisons

Adapter information reports `sparse_flash_attention_available`. Qwen4Exp
execution statistics report `sparse_flash_attention_enabled`, and
`sparse_flash_attention_dispatches` counts the two shader operations.
`sparse_flash_attention_performance_verified` remains false.

Compare the two paths with the same model revision, quantization, prompt,
context, output length, concurrency, device and driver. Use a prompt long
enough to exercise QSA selection; a tiny prefix does not measure the intended
workload. For example:

```bash
NEXTORA_SPARSE_FLASH_ATTENTION=0 ./target/release/nextora bench \
  --backend vulkan --model /path/to/qwen4exp.gguf --ctx 16384 \
  --prompt 'Explain a lock-free queue.' --decode-steps 256 \
  --requests 1 --warmup 1 --reps 5 --json-out reference.json
NEXTORA_SPARSE_FLASH_ATTENTION=1 ./target/release/nextora bench \
  --backend vulkan --model /path/to/qwen4exp.gguf --ctx 16384 \
  --prompt 'Explain a lock-free queue.' --decode-steps 256 \
  --requests 1 --warmup 1 --reps 5 --json-out sparse-flash.json
```

Replace the example prompt with the same representative long prompt in both
runs. Compare prefill, decode, latency, allocated bytes and output behavior;
the existence of a tiled kernel alone does not establish a speedup.

## Reproduction and correctness gates

The module is isolated so ordinary shader binaries retain their previous
hashes. The reviewed binary was produced by glslang 15.2 for Vulkan 1.1 and
validated with SPIR-V Tools. Reproduce it with:

```bash
python3 scripts/build-sparse-attention.py --check
cargo test --locked -p nextora-engine --lib sparse_attention
NEXTORA_VULKAN_TEST=1 cargo test --locked -p nextora-engine \
  --features experimental-sparse-attention --lib sparse_flash -- --ignored
```

The reproduction script accepts `--tool-dir` for a local shader toolchain.
It checks SHA-256
`cd83295b14a732640a3e4d0da1bd2d5252443a6c8958bf32074aa2499bb250a9`.
CI compiles and validates source and shipped SPIR-V without requiring byte
identity across compiler versions.

The numerical suites cover widths 1, 7, 64, 128 and 256; grouped-query
attention; counts spanning 16-cell tile and 512-cell chunk boundaries;
empty trailing chunks; extreme logits; nonfinite unselected KV; and invalid
cell lists. Full tiny-Qwen4Exp trajectories compare logits and hidden states
against the existing path over 20 tokens, then reset and repeat. The fixture
is synthetic and untrained. Software Vulkan validates execution and
numerical behavior, not RX 9070 XT throughput or full-model quality.
