# Experimental performance lab

This branch adds explicitly enabled model and execution experiments, plus a
repeatable comparison runner. The engine remains independent Rust and Vulkan.
External HIP/ROCm tools are invoked only when supplied to the benchmark script;
they never load or serve a Nextora model.

## Build and supported scope

```bash
cargo build --release --locked -p nextora-engine --all-features
cargo test --locked -p nextora-engine --lib --bins --all-features
```

| Experiment | Build feature | Runtime selection |
|---|---|---|
| MiniCPM5 MoE | `experimental-minicpm5` | Load a validated minicpm5_moe GGUF with CPU or hybrid execution |
| Sparse online attention | `experimental-sparse-attention` | Set NEXTORA_SPARSE_FLASH_ATTENTION=1 for Qwen4Exp QSA |
| Prompt-lookup speculative decoding | `experimental-speculative` | Use nextora speculate with ordinary Qwen3/Qwen3 MoE |
| Learned DSpark | `experimental-dspark` | Use nextora dspark-generate with a converted vanilla Qwen3DSparkModel draft; CPU or resident Vulkan draft and dense Qwen3 CPU/hybrid/Vulkan target |

Normal builds keep MiniCPM5 disabled. Build features alone do not select the
sparse kernel or speculative commands during ordinary generation. Capabilities,
Hub discovery and backend reporting share the same architecture policy.
For qwen35 and enabled minicpm5_moe, automatic selection chooses CPU before
probing an unavailable resident Vulkan graph. Explicit Vulkan options fail
rather than being discarded; explicit CPU and hybrid remain supported.

## MiniCPM5 MoE

The adapter implements gated grouped-query attention, initial dense FFN layers,
sigmoid expert probabilities, selection-only expert bias, normalized or
unnormalized selected weights, and shared SwiGLU experts. Single-group routing
metadata is accepted; unsupported grouped routing and custom scaling fail
validation. Every selected expert participates.

The minicpm5 byte-level tokenizer uses the published two-stage split and BPE
ignore_merges behavior. Digit triplets, contractions, Unicode, special tokens,
streaming and raw-prompt BOS/EOS policy have regression coverage.

The checked-in checkpoint is **untrained and synthetic**, with a leading dense
layer and two MoE layers. Independent Python float64 equations supply output
logits, hidden vectors and KV state. The fixture uses different embedding/query
and routed/shared widths. Omitting the gate, dense layer, expert bias or shared
expert materially changes its reference outputs.

```bash
python scripts/make_minicpm5_fixture.py tests/fixtures/tiny-minicpm5.gguf --check
cargo test --locked -p nextora-engine --lib --features experimental-minicpm5 minicpm5
./target/release/nextora generate --backend cpu \
  --model tests/fixtures/tiny-minicpm5.gguf --ctx 16 \
  --prompt 'Test' --max-tokens 4 --json
```

The 1 December validation additionally compared the native MiniCPM5 tokenizer
rule against the published dense MiniCPM5-1B vocabulary: 133,682 cases covering
130,560 entries matched encoding and decoding exactly. The source GGUF declares
`llama-bpe`; a recorded validation-only override selects the audited `minicpm5`
rule. This checks that rule with a real vocabulary, without claiming that the
unavailable MoE checkpoint has identical tokenizer metadata. The separate dense
Llama model is outside this MoE adapter. See the
[pretrained evidence and reproduction](validation/pretrained-parity-2026-12-01.md).
Full pretrained MoE numerics and quality remain unverified.

## Sparse attention

[SPARSE-ATTENTION.md](SPARSE-ATTENTION.md) describes the CPU online softmax and
isolated Vulkan shader, exact memory formula, source reproduction and on/off
commands. Both retain full KV history and the same QSA-selected cells,
including incomplete pooling blocks. They avoid materializing a full score
matrix. Floating-point reduction order changes and is checked with tolerances.

## Prompt-lookup speculative decoding

```bash
./target/release/nextora speculate --backend vulkan \
  --model /models/qwen3.gguf --ctx 4096 \
  --prompt 'A repeated coding prompt goes here.' --max-tokens 128 \
  --draft-tokens 8 --verify-baseline
```

The draft source searches observed token history for matching suffixes.
Every emitted token must match the target's greedy choice and tie-breaking.
Rejected suffixes rewind the ordinary KV prefix; EOS and final partial blocks
preserve the ordinary emitted sequence. The adaptive window is bounded to
32 tokens and output buffers to 128 MiB.

Dense Vulkan records a candidate block and its intermediate outputs in one
command submission. This reduces host submission/fence boundaries; the
existing matrix-vector graphs still execute sequentially. CPU, hybrid and
MoE Vulkan use serial verification. The report identifies the actual mode and
counts proposals, acceptance, rejection and target work. HTTP serving,
sampling and recurrent models do not use this experiment.

The baseline check compares all emitted token IDs and fails on mismatch.
Its timing ratio is one observation, with the baseline running second, so it
does not establish a speedup. See [the speculative guide](SPECULATIVE-DECODING.md).

## Learned DSpark

[The native DSpark guide](DSPARK.md) describes conversion, target feature taps,
the bidirectional draft backbone, persistent context K/V, vanilla Markov
correction, stochastic residual acceptance, calibrated confidence-prefix
selection and memory admission.

The converter preserves F32/F16/BF16 bytes and binds the artifact to the target's
tokenizer metadata. A pinned public manifest covers all 64 tensor descriptors
of the official Qwen3-4B block-7 drafter. Independent float64 fixtures check
draft logits, hidden states, confidence, cache updates and target taps.

The drafter runs on CPU or resident Vulkan. The GPU backbone, context projections,
Markov/confidence heads and F32 draft KV use native kernels, with explicit host
sampling/control. A resident dense target returns bounded block logits and
post-layer taps; rejection rewinds only the unaccepted target suffix. The last
accepted candidate is carried as the next anchor, keeping even a 32-proposal
block within the 32-input verification limit.

Temperature/top-k/top-p sampling uses the actual proposal distribution,
`min(1,p/q)` acceptance and positive-residual correction. Adaptive confidence
calibrates observed acceptance and profiles prior verification costs within one
request. Its causal stopping rule preserves sampling correctness; it does not
implement a global queue scheduler.

The complete official BF16 drafter passed CPU numerical comparison against
independent NumPy float64 equations, including all 2,127,104 logits across two
seven-row blocks and 14 identical argmax IDs. Target features were synthetic;
full pretrained target/draft quality and acceptance remain unverified. F32/F16/BF16
GPU equations and end-to-end protocol checks use synthetic software Vulkan.
Physical RX 9070 XT performance remains a separate measurement.

## ROCm and Vulkan comparison runner

`scripts/benchmark-backends.py` accepts a native Nextora executable and/or
separately built llama.cpp benchmark executables. Native-only CPU operation
provides a real smoke test. External ROCm/Vulkan comparison requires binaries
from the **same llama.cpp commit**, plus a physical adapter exposed to both.

Example in Windows PowerShell; use actual executable, checkpoint and prompt paths:

```powershell
python scripts/benchmark-backends.py `
  --model F:\Models\model.gguf `
  --nextora .\target\release\nextora.exe --nextora-backend vulkan `
  --prompt-file .\coding-prompt.txt `
  --llama-vulkan C:\llama-vulkan\bin\llama-bench.exe `
  --llama-vulkan-device Vulkan0 `
  --llama-rocm C:\llama-hip\bin\llama-bench.exe `
  --llama-rocm-device ROCm0 `
  --ctx 8192 --decode-steps 128 --threads 8 --reps 5 --rounds 2 `
  --model-revision YOUR_MODEL_REVISION --driver-note "Installed driver versions" `
  --output artifacts\backend-comparison.json
```

Use Unix paths and shell continuations on Linux. The runner does not install
drivers or infer OS support from a GPU name. List devices with each external
binary's --list-devices and supply its exact single-device name. Upstream:
[llama-bench](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench),
[backend builds](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md).

For external-only tests, omit --nextora and --prompt-file and use --prompt-tokens.
With Nextora, its actual prompt length sets external dimensions. Every run uses
F32 KV. External Flash Attention defaults to off; --external-flash-attention on
selects a separate matched experiment when both builds/models support it.
This is separate from the native sparse kernel. External prefill starts at
depth zero; decode starts with the requested prompt length already in KV.

### Evidence rules

- SHA256 fingerprints cover every model shard and executable. Standard split
  GGUF names must form a complete, non-aliasing set; actual native resolved
  shards must match. Inputs must remain unchanged throughout the run.
- Native loading, tokenization and warmup are excluded. The runner checks the
  actual backend, threads, context, lengths, samples and repeated greedy checksums.
- External device, offload, KV, batch and thread settings are explicit.
  Backend order rotates each round. Raw samples and durations are retained
  and checked for consistency.
- A ROCm/Vulkan ratio is emitted only if build, model, GPU description and
  all comparable workload/placement fields agree. Missing or different fields
  withhold the ratio and give reasons. Equal GPU names cannot prove a unique
  physical adapter; the report states that limitation.
- No native-versus-llama ratio is calculated. Native real-prompt greedy
  generation and llama-bench synthetic token work without sampling are
  different computations, particularly for MoE routing.
- Prompt text passes over stdin and is excluded from reports. Driver notes
  are user-provided context. Reports retain raw benchmark and adapter evidence.
  Nothing uploads; publication occurs only after every selected run passes,
  and existing output files are never replaced.

Throughput does not establish model quality. Retain revision, driver, workload,
samples and execution counters, and compare full-model logits or task outputs
separately before reporting an improvement.

## Reproduce source and evidence checks

```bash
python scripts/test-benchmark-backends.py
python scripts/test-benchmark-concurrency.py
python scripts/test-convert-dspark.py
python scripts/make_dspark_fixture.py --check
python scripts/make_minicpm5_fixture.py tests/fixtures/tiny-minicpm5.gguf --check
python scripts/build-sparse-attention.py --check
```

Mocked external tests check the harness contract, not GPU performance.
See [the validation record](../VALIDATION.md) for the exact executed gates.
