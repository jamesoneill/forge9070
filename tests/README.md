# Native inference tests and fixtures

Nextora has one Rust inference runtime. Run its core tests and numerical
regressions with:

```bash
cargo test --locked -p nextora-engine --lib --bins
cargo test --locked -p nextora-cli --bin nextora-cli
cargo build --release --locked -p nextora-engine -p nextora-cli
python scripts/validate-nextora.py --binary target/release/nextora --frontend target/release/nextora-cli --output artifacts/cli.json
python scripts/validate-native-api.py --binary target/release/nextora --output artifacts/api.json
```

The native library has tiny, original test models and reference outputs.
`tests/fixtures` contains small untrained GGUF checkpoints for HTTP, CLI
and numerical regression. These are not language-quality benchmarks.

Legacy Strata cross-implementation tests were removed with the retired
runtime. Future native graph additions need independent reference vectors,
full model-file validation, and hardware tests separately.

## Olmicro CPU checks

```bash
cargo test --locked -p nextora-engine olmicro
python scripts/test-convert-olmicro.py
```

The three tiny Olmicro fixtures preserve F32/F16/BF16 weights and compare native
CPU logits, hidden states, attention KV and Gated DeltaNet recurrence against
independent full-sequence NumPy equations. A separately executed, pinned Ai2
reference matches those synthetic goldens; the published tokenizer passes
103,607 cases. The real 275M checkpoint's header is checked without its weights.
See [scope and reproduction](../docs/olmicro.md); pretrained quality and Radeon
performance remain unverified. Regeneration and converter tests require NumPy.

## Experimental model and execution checks

```bash
cargo test --locked -p nextora-engine --all-features --lib --bins
python scripts/make_minicpm5_fixture.py tests/fixtures/tiny-minicpm5.gguf --check
python scripts/make_dspark_fixture.py --check
python scripts/test-convert-dspark.py
python scripts/test-benchmark-backends.py
```

Checked-in MiniCPM5 and DSpark models use original untrained weights and
independent float64 equations. F32/F16/BF16 draft fixtures and a broad-distribution
target cover GPU equations and stochastic generation. Feature-disabled tests
check that experimental models cannot be admitted accidentally.

Separately downloaded complete pretrained DSpark weights passed the optional
CPU-versus-NumPy comparison; the published MiniCPM5 vocabulary was checked with
an explicitly selected tokenizer rule. The
[reproduction and scope record](../docs/validation/pretrained-parity-2026-12-01.md)
distinguishes these from full pretrained-pair/model quality. No downloaded
weight payload or user prompt is committed.

With a configured software Vulkan ICD, explicitly run the ignored GPU tests:

```bash
NEXTORA_VULKAN_TEST=1 cargo test --locked -p nextora-engine --all-features --lib sparse_flash -- --ignored --test-threads=1
NEXTORA_VULKAN_TEST=1 cargo test --locked -p nextora-engine --all-features --lib speculative -- --ignored --test-threads=1
NEXTORA_VULKAN_TEST=1 cargo test --locked -p nextora-engine --all-features --lib dspark_vulkan -- --ignored --test-threads=1
```

These cover dispatch correctness, sparse masks/full Qwen4Exp trajectories,
speculative rollback, compact/RAM KV, YaRN and cache growth. Software Vulkan
does not establish physical GPU throughput. See [the lab](../docs/PERFORMANCE-LAB.md).

Exercise the actual experimental CLI on either supported host OS:

```bash
cargo build --locked -p nextora-engine --all-features --profile test --bin nextora
python scripts/validate-dspark.py --binary target/debug/nextora --output artifacts/dspark-cpu.json
NEXTORA_VULKAN_TEST=1 python scripts/validate-dspark.py --binary target/debug/nextora --gpu --output artifacts/dspark-gpu.json
```

The GPU command requires a configured Vulkan ICD; the fixture validator explicitly
permits software Vulkan. On Windows append `.exe` to the executable path.
