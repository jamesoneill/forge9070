# Nextora licences and third-party notices

The Nextora native Rust engine and the legacy command alias are covered by the
[MIT project licence](LICENSE.md). The historic Strata-derived compatibility
runtime has been removed from the build and repository source tree; it is
**not** part of the current inference service or shipped binaries.

| Component | Licence and provenance |
|---|---|
| Native Nextora engine and alias | [MIT](LICENSE.md), plus [engine licence](crates/nextora-engine/LICENSE-MIT) |
| GGML quantization codebook values | MIT, see [GGML notice](crates/nextora-engine/GGML-NOTICE.md) |
| Referenced Avalon cache/memory policy | MIT, see [Avalon notice](vendor/avalon-policy-NOTICE.md) |
| Olmicro reference configuration and tensor manifest | Ai2/Hugging Face, Apache-2.0; [reference notice](docs/olmicro-reference-NOTICE.md). No pretrained weights or upstream runtime bundled. |
| RustingStrata (historical inspiration, no included runtime) | Vasyl Trefilov; [original licence preserved for history](LICENSE-RUSTINGSTRATA-HISTORICAL.md), [pinned upstream metadata](UPSTREAM.json) |

**Credit: RustingStrata by Vasyl Trefilov.** Retaining credit does not imply
the current engine contains or is endorsed by its original implementation.
The earlier restrictive RustingStrata licence still governs copies of
RustingStrata, but it does **not** replace Nextora's MIT licence.

The dependency graph is pinned by `Cargo.lock`. Native release packaging
includes resolved dependency notices and Rust standard-library licences;
preserve every applicable third-party licence when distributing copies.
Bundled tiny GGUF fixtures are synthetic, untrained test data, not pretrained
model weights. Model publishers retain their own licences.

See [source references](SOURCES.md) and [model tests](tests/README.md).

### T-Decision New256 reference data

`tests/fixtures/tdecision-new256-profile.json` is an unmodified reference label
profile published by T-Tech in the Apache-2.0 licensed
[T-Decision-1-2B-GGUF repository](https://huggingface.co/t-tech/T-Decision-1-2B-GGUF)
at revision `32a5279d05b1c43f386f70775e4535496464712a`.
It retains the publisher's checkpoint identity. The full licence is preserved in
`vendor/T-Decision-LICENSE-2.0.txt`. Generated numerical fixtures contain only
synthetic weights; no pretrained T-Decision weights are bundled.
