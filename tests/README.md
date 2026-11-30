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

## Experimental model and execution checks

```bash
cargo test --locked -p nextora-engine --all-features --lib --bins
python scripts/make_minicpm5_fixture.py tests/fixtures/tiny-minicpm5.gguf --check
python scripts/make_dspark_fixture.py --check
python scripts/test-convert-dspark.py
python scripts/test-benchmark-backends.py
```

MiniCPM5 and DSpark use original untrained weights and independent float64
equations. The DSpark manifest contains only pinned official configuration and
tensor descriptors, with no pretrained payload. Feature-disabled tests check
that experimental models cannot be admitted accidentally.

With a configured software Vulkan ICD, explicitly run the ignored GPU tests:

```bash
NEXTORA_VULKAN_TEST=1 cargo test --locked -p nextora-engine --all-features --lib sparse_flash -- --ignored --test-threads=1
NEXTORA_VULKAN_TEST=1 cargo test --locked -p nextora-engine --all-features --lib speculative -- --ignored --test-threads=1
```

These cover dispatch correctness, sparse masks/full Qwen4Exp trajectories,
speculative rollback, compact/RAM KV, YaRN and cache growth. Software Vulkan
does not establish physical GPU throughput. See [the lab](../docs/PERFORMANCE-LAB.md).
