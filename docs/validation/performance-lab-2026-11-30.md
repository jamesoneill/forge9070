# Performance lab validation — 30 November 2026

This record covers the experimental work on
`feat/minicpm5-and-performance-lab`, based on parent commit
`036428741899c45fc8d5369adb0a6d9dcff16407`.
All results below were executed again after the temporary execution environment
restarted and the recorded source changes were recovered. Earlier results are
not substituted for checks of the recovered source.

[Structured evidence](performance-lab-2026-11-30.json) includes the checked source
manifest, log fingerprints, release binary hashes, individual CLI/API checks and
explicit limits. The manifest hashes each changed code, CI, script and fixture
file; documentation is outside that source fingerprint.

## Environment and results

Linux x86_64, Debian 13; pinned Rust 1.100.0; glslang 15.2.0 and SPIR-V validation
for Vulkan 1.1. GPU correctness tests used Mesa software Vulkan. This host is
not the target Windows/RX 9070 XT machine.

| Executed check | Result |
|---|---|
| Default native library/bin suite | **224 passed, 0 failed, 42 explicitly gated ignored** |
| All-feature native library/bin suite | **227 passed, 0 failed, 44 explicitly gated ignored** |
| Legacy command alias | Test target passed; actual forwarding also covered by CLI validation |
| Release build, both executables, all features | **Passed** |
| Release CLI validation | **21 checks passed, none skipped** |
| Release HTTP/SSE, queues, cancellation and model switching | **30 checks passed** |
| Local-fixture Hub verification/download/load/error handling | **Passed** |
| Dense Qwen3, Qwen3.5 and Qwen3.5+MTP serving/setup/restoration | **Passed** |
| Native learned DSpark F32 and BF16 CLI, plus confidence pruning | **All emitted token IDs matched ordinary greedy baseline** |
| Prompt-lookup speculative CLI | **All emitted token IDs matched ordinary greedy baseline** |
| MiniCPM5 architecture-aware auto and explicit Vulkan rejection | **Passed** |
| Native CPU backend-runner smoke | **3 repetitions passed with identical greedy checksums** |
| Backend comparison evidence tests | **6 passed** |
| Existing concurrency benchmark evidence tests | **4 passed** |
| DSpark converter tests | **12 passed** |
| MiniCPM5 and DSpark deterministic fixture reproduction | **Passed** |
| Sparse shader source reproduction and SPIR-V validation | **Passed; byte exact** |
| Sparse software-Vulkan tests, explicitly enabled | **2 passed, 0 failed** |
| Speculative software-Vulkan tests, explicitly enabled | **2 passed, 0 failed** |

The ignored count in the ordinary unit runs includes tests requiring explicitly
selected GPU, external-template or hardware environments. The four new GPU
tests above were then run separately; this does not imply all ignored gates ran.

## Numerical coverage

MiniCPM5 tests exercise the published tokenizer behavior, dense leading layers,
gated attention, biased expert selection, selected-weight normalization, shared
experts, all output logits and KV state against independent float64 equations.

Nine DSpark tests cover the independent F32 and BF16 backbone, bidirectional
attention, Markov and confidence heads, persistent context K/V, target residual
taps, tokenizer binding, budget admission, failure handling, fixed-block
position limits and full/partial/empty proposal paths. The real release CLI
produced eleven identical target-greedy tokens with F32 weights, BF16 weights,
and confidence threshold one. The confidence case pruned all draft proposals
while retaining the same output.

Sparse Vulkan checks cover 40 independent head-width/history-count combinations,
noncontiguous selected cells, NaNs in unselected KV, extreme scores, invalid cell
metadata and a complete Qwen4Exp token trajectory followed by reset.

Speculative Vulkan checks compare every returned logit and hidden value with
serial execution. The maximum block test uses a 250-token prefix and 32-token
block, uploaded YaRN angles, Q4 GPU KV and F32 RAM KV, growth from 256 to 512
slots, rewind to 253 and a corrected block crossing that boundary again.
Dense block verification submits once; MoE retains serial verification and
every selected expert.

Sparse shader SHA256:

```text
cd83295b14a732640a3e4d0da1bd2d5252443a6c8958bf32074aa2499bb250a9
```

## Reproduction

```bash
cargo test --locked -p nextora-engine --lib --bins
cargo test --locked -p nextora-engine --all-features --lib --bins
cargo test --locked -p nextora-cli --bin nextora-cli
cargo build --release --locked --workspace --all-features
python scripts/validate-nextora.py --binary target/release/nextora --frontend target/release/nextora-cli --output artifacts/cli.json
python scripts/validate-native-api.py --binary target/release/nextora --output artifacts/api.json
python scripts/validate-native-hub.py --binary target/release/nextora
python scripts/validate-native-dense-serving.py --binary target/release/nextora
NEXTORA_VULKAN_TEST=1 cargo test --locked -p nextora-engine --all-features --lib sparse_flash -- --ignored --test-threads=1
NEXTORA_VULKAN_TEST=1 cargo test --locked -p nextora-engine --all-features --lib speculative -- --ignored --test-threads=1
```

Configure a working software Vulkan ICD for the last two commands. This run
executed the already-built all-feature test binary directly with the same
filters to permit the release build to run concurrently. Fixture, converter,
shader and experimental CLI commands are in
[the performance lab](../PERFORMANCE-LAB.md) and [DSpark guide](../DSPARK.md).

## What remains unverified

- Full pretrained MiniCPM5 inference and complete pretrained Qwen3/DSpark-pair
  numerical parity. The official DSpark config and 64 BF16 tensor descriptors
  were checked; its trained tensor payload was not executed.
- Windows execution, physical RX 9070 XT performance and measured ROCm/Vulkan
  comparisons. The native CPU runner smoke proves the harness executes; it
  supplies no physical GPU comparison.
- Learned DSpark acceleration: this implementation runs the drafter on CPU and
  verifies serially with CPU/hybrid dense Qwen3. Resident learned Vulkan
  execution, stochastic acceptance and calibrated load-aware scheduling are
  not implemented.
- A throughput benefit from prompt-lookup submission batching or sparse
  attention. Correctness results and test durations are not speedup evidence.

GitHub Actions results are recorded on the pull request separately. This record
describes executed local checks, not a claim that hosted CI has finished.
