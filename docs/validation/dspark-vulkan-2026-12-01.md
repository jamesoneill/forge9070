# DSpark GPU, sampling and calibration completion — 1 December 2026

The remaining native learned-draft implementation is complete for the documented
CLI scope: resident Vulkan drafter, resident target feature taps and bounded
verification, distribution-preserving stochastic acceptance, and per-request
confidence calibration with measured latency adaptation.

This extends the [30 November work](performance-lab-2026-11-30.md). MiniCPM5,
sparse attention, prompt-lookup speculation, converter and benchmark support
remain in the same explicitly enabled feature branch. Ordinary HTTP generation
does not automatically select these experiments.

## Executed checks

| Gate | Local result |
|---|---|
| Default Rust library and binaries | **240 passed**, 50 explicitly gated tests ignored |
| All-feature Rust library and binaries | **243 passed**, 52 explicitly gated tests ignored |
| F32/F16/BF16 resident drafter numerics, selector/state/failure gates | **3 software-Vulkan tests passed** |
| Resident target taps, output parity, rollback and late-layer nonfinite handling | **1 software-Vulkan test passed** |
| Existing target block regression including maximum32, YaRN, compact/RAM KV and 256→512 growth | **2 software-Vulkan tests passed** |
| Complete CPU/GPU-drafter plus resident-target generation, stochastic parity and full32 correction | **3 software-Vulkan tests passed** |
| Optimized engine and historical command alias | Both all-feature release executables built |
| Actual learned CLI, including CPU and GPU modes and invalid inputs | **20 checks passed** |
| Standard release CLI and command-alias regression | **21 checks passed** |
| HTTP/SSE, queues, cancellation and model-state regression | **30 checks passed** |
| Strict converter and bounded download regressions | **16 Python tests passed** |
| Backend evidence and concurrency evidence regressions | **6 + 4 Python tests passed** |
| Deterministic draft fixtures and sparse shader | Reproduced; shipped SPIR-V passed validation |

The nine explicitly executed GPU tests are separate from the default ignored
counts; ignored hardware/external-data gates are not presented as passes.
Software Vulkan establishes numerical and state behavior, not hardware speed.

[Structured evidence and source hashes](dspark-vulkan-2026-12-01.json) records
the suites and executable identities. The
[complete learned CLI report](dspark-cli-2026-12-01.json) preserves all 20
commands, expected successes/failures, backend and memory reports, generated
tokens and counters. Repository-root absolute paths were replaced by relative
paths; numerical outputs were not changed.

## What the new checks establish

The native GPU drafter evaluates complete fixed blocks with bidirectional noise
attention, full target context, per-head normalization, RoPE, residual SwiGLU,
and sequential Markov/confidence heads. F32, F16 and BF16 matrices match the
independent fixture equations. GPU state stays bound to its loaded model,
temporary proposal rows do not become committed history, and invalid memory
or nonfinite execution fails explicitly.

The target returns selected post-FFN residual taps before final RMS normalization.
A verification block records its dense token graphs and output copies in one
candidate submission; capacity growth may first submit a prefix copy. Invalid
tokens/layers/shapes are rejected before sequence advancement. A late-layer NaN
still fails an unprojected prompt step whose selected tap is from an earlier layer.

For N candidates, verification submits the anchor plus the first N−1 proposals.
That respects the 32-input bound at N=32. Rejection preserves the anchor and
accepted prefix; all-accepted execution carries the final candidate to the next
iteration. EOS and sampled residual corrections are neither emitted twice nor
resampled. Draft context receives only committed target taps.

Sampling applies temperature, top-k and top-p to the actual proposal and target
distributions. Analytic acceptance/residual mass checks and a deterministic
100,000-draw distribution test accompany end-to-end tests on a target with a
broad distribution. CPU serial, CPU block and repeated fixed-seed CLI runs
produce identical nontrivial 16-token sequences. The resident GPU seeded
repetition also agrees, and GPU unit tests compare serial versus block output.

Adaptive confidence records only examined candidates, maintains calibration
counts and observed block/draft costs, and chooses a causal prefix using prior
measurements. It does not inspect future proposed tokens or use the current
block's realized latency to select that block. This is one-request adaptation,
not a global serving scheduler.

Host admission now explicitly includes retained proposal probabilities,
sorting/residual scratch and bounded upload staging. Target block readback and
returned rows have a separate reserve. The GPU draft and target share one device
allocation cap; the CLI checks actual allocation high-water and execution counts.
Both execution reports are captured before an optional ordinary baseline.

## Pretrained evidence

The complete official 2,786,273,970-byte BF16 drafter was independently verified:
all 64 tensors retained their bytes and the full source hash matched. Two complete
seven-row blocks cover **2,127,104 logits**, all related hidden/KV/confidence
outputs and **14/14 matching argmax IDs**. Maximum logit absolute error was
**5.88315×10⁻⁵**, inside the preset absolute-plus-relative tolerance.

The native MiniCPM5 tokenizer rule also matched **133,682 encoding/decoding cases**
derived from **130,560 published vocabulary entries**, with zero mismatches.
This uses the accessible dense MiniCPM5-1B tokenizer and an explicitly recorded
validation-only rule override.

[Pretrained reproduction and limits](pretrained-parity-2026-12-01.md) explains
both checks. The drafter features were synthetic, the matching pretrained Qwen3
target was not executed, and this vocabulary does not prove the inaccessible
MoE checkpoint has identical metadata. Full MiniCPM5 MoE inference, target/draft
language quality and physical RX 9070 XT/ROCm measurements remain unverified.
Downloaded checkpoint weights are not committed.

## Reproduction and CI

Build the full feature executable and run the fixture CLI gates:

```bash
CARGO_INCREMENTAL=0 cargo build --release --locked \
  -p nextora-engine -p nextora-cli --all-features
cargo test --locked -p nextora-engine --lib --bins
cargo test --locked -p nextora-engine --all-features --lib --bins
python scripts/validate-dspark.py --binary target/release/nextora \
  --output artifacts/dspark-cli.json
NEXTORA_VULKAN_TEST=1 python scripts/validate-dspark.py \
  --binary target/release/nextora --gpu --output artifacts/dspark-cli-gpu.json
```

Select the intended Vulkan ICD before the GPU gate. The fixture validator
explicitly permits software Vulkan. On PowerShell, set
`$env:NEXTORA_VULKAN_TEST = '1'` and use the `.exe` path.

CI retains the source/shader, hosted Linux/Windows, release, API/UI and software
Vulkan gates, and adds the learned GPU and CLI checks. The previous branch head
passed [CI run130](https://github.com/jamesoneill/forge9070/actions/runs/46434561582)
on both hosted operating systems. The current revision's result must be read
from its own PR checks; an earlier green run is not evidence for a newer commit.
