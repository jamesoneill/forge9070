# Olmicro reference attribution

Olmicro is a release of the Allen Institute for AI (Ai2). Its model weights,
configuration and reference implementation are published under Apache-2.0:

https://huggingface.co/allenai/olmicro-275m-base/tree/04437a6ce781aa9fbd3063f74d372cf7e1999c06

The reference `modeling_olmicro.py` credits “Copyright 2026 the HuggingFace Team.
All rights reserved.” The model release and source repository identify Ai2 as
the publisher. The Apache-2.0 licence text is available at:

https://www.apache.org/licenses/LICENSE-2.0

A local copy is included in [Apache-2.0.txt](licenses/Apache-2.0.txt).

The following small reference metadata files are retained to check conversion
without downloading model weights:

- `tests/fixtures/olmicro-275m.config.json`: unmodified publisher configuration.
- `tests/fixtures/olmicro-275m.safetensors-header.json`: the JSON tensor manifest
  extracted from the publisher's safetensors header; no weight payload.

The native Rust forward implementation and the independent NumPy oracle were
written for Nextora from the published architecture equations. They are not a
copy of the publisher's runtime and do not depend on it at inference time.
The optional `verify_olmicro_hf.py` validation harness executes user-supplied
SHA256-pinned copies of the publisher's reference modules only on synthetic
tensors. Those modules are not bundled with Nextora.

No endorsement by Ai2, Hugging Face or another model/runtime publisher is implied.
