# Native decision routing

Nextora can run a small, separately trained decision model on the CPU, score
administrator-defined specialist choices, then load and run the selected model.
The classifier and specialists share the router's bounded residency manager.
There is no remote classifier, Python service or keyword classifier in this path.

The currently implemented decision graph is **noncausal Qwen3.5 / T-Decision-1**.
Full-attention layers see the entire question; Gated DeltaNet layers remain
causal. Every question is evaluated independently, with no prefix reuse, context
shift or splitting into causal microbatches. Normal chat generation rejects a
noncausal checkpoint. Ordinary Qwen3.5, DR-Tulu2 and Olmicro base models are not
substitutes for a trained T-Decision classifier.

## Configure a CPU classifier and specialists

Put downloaded GGUFs in a local models directory, along with the **matching
checkpoint's** `tokenizer/new256-profile.json`. Downloading models is a separate,
explicit user operation; the router never downloads a path named by a request.
The publisher's [2B GGUF repository](https://huggingface.co/t-tech/T-Decision-1-2B-GGUF)
contains quantized files and the tokenizer profile. Model weights use Apache-2.0.

Example `router.json` (replace the two specialist IDs with real local files):

```json
{
  "version": 1,
  "ram_budget_mib": 16384,
  "vram_budget_mib": 12288,
  "max_resident_models": 3,
  "models": [
    {
      "id": "T-Decision-1-2B-Q4_K_M.gguf",
      "backend": "cpu",
      "ctx": 2048,
      "max_tokens": 1,
      "parallel": 1,
      "pinned": true
    },
    {"id": "general.gguf", "backend": "vulkan", "ctx": 8192, "parallel": 1},
    {"id": "research.gguf", "backend": "cpu", "ctx": 8192, "parallel": 1}
  ],
  "decision": {
    "alias": "auto",
    "model": "T-Decision-1-2B-Q4_K_M.gguf",
    "label_profile": "tokenizer/new256-profile.json",
    "instruction": "Select the specialist whose described capabilities best match the user's current request and conversation.",
    "routes": [
      {"model": "general.gguf", "description": "General conversation, programming and editing."},
      {"model": "research.gguf", "description": "Research that requires the supplied search and page-reading tools."}
    ],
    "fallback": "general.gguf",
    "max_input_tokens": 2048,
    "min_probability": 0.8,
    "min_margin": 0.1
  }
}
```

```sh
nextora serve --models-dir ./models --router-config ./router.json \
  --backend auto --parallel 2 --ram-margin-mib 4096
```

These memory budgets are **ceilings, not a recommended or measured configuration
for every 16GB card**. Check current free RAM/VRAM and the runtime's plans. Weights,
KV state, recurrent state, classifier workspace, tokenizer and load peaks all
consume memory. A CPU model entry clears per-model GPU selection and VRAM flags;
the same process can keep a CPU classifier alongside a Vulkan specialist.
Qwen3.5 managed specialists currently execute on CPU; their hybrid projection
path remains available in single-model mode. The managed resident Vulkan path
currently requires a supported dense Qwen3 model.

## Preview, then send an automatically routed chat

Both endpoints use the normal strict chat request schema and the same configured
API authentication. The preview runs the classifier but does not load the chosen
specialist. It does not imply the specialist will fit or generate successfully.

```sh
curl http://127.0.0.1:9070/api/router/decide \
  -H 'Content-Type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"Explain this compiler error."}],"max_tokens":256}'
```

Send the same body to `/v1/chat/completions` for generation. `model` in the response
is the concrete selected ID; `routing.decision` reports the classifier, label
probabilities, margin, reason, token count and elapsed time. Exact model IDs
bypass classification. To keep a conversation on the same model, use the concrete
ID returned by an earlier response.

## Policy and bounds

The configuration accepts 2–256 distinct registered generation targets, plus an
explicit fallback. The alias must not collide with an exact model or static
alias. The publisher's label profile is read once from inside `models_dir`; it
must contain 256 unique label IDs and the verified New256 contract. At evaluation
time, each used label must extend the exact rendered assistant prefix by one
token with precisely that ID. A wrong tokenizer, template or label profile is
an error, not an apparently successful decision.

Only allowed-label logits are normalized. Their probabilities are **relative
scores over the configured choices, not measured probabilities of task success**.
The example thresholds are starting policies; evaluate them with your actual
requests and specialists. A low winning score or narrow/tied margin uses the
fallback. A question over the classifier limit also uses the fallback, without
truncating the original chat request. An unavailable/failed classifier records
that reason and uses the fallback. Invalid protocol or label contract is rejected.
Disconnects and deadlines stop further work instead of triggering a new request.

Classification uses the existing global admission permit and one promised model
slot. Its transient full-question workspace is included in the shared host memory
reservation. Both permits are released before loading the specialist. Active
leases prevent eviction; idle unpinned models can be evicted normally. Cancellation
is checked between projections/token operations; one in-flight native matrix call
cannot be interrupted. Concurrency remains bounded independent requests, not
continuous batching.

## Evidence and limits

- `scripts/make_tdecision_fixture.py` creates an eight-layer synthetic checkpoint
  and independent F64 full-question golden. Two full-attention layers make a
  causal-mask substitution detectable at the final answer logits.
- Unit tests compare the full native logits to that oracle, prove causal parity
  for the separate ordinary model, exercise cancellation and reject incremental
  generation on the noncausal checkpoint.
- `scripts/validate-native-decision.py` exercises real synthetic native inference:
  preview, automatic routing, concrete response IDs, explicit-ID bypass,
  low-confidence fallback, overlong input, authentication, invalid protocol,
  mismatched labels, and released request leases.

```sh
cargo test --locked -p nextora-engine --lib qwen35::decision
cargo test --locked -p nextora-engine --lib routing::tests
python scripts/validate-native-decision.py --binary target/release/nextora \
  --output artifacts/decision-cpu.json
```

The implementation and fixture validation do **not** establish pretrained
classification accuracy, RX 9070 XT throughput, Windows/WSL driver compatibility,
or a quality improvement over explicit routing. The publisher's H100 benchmark
is not a Radeon measurement. Full pretrained-weight validation remains pending.

### Published 2B header verification — 3 December 2026

The pinned `T-Decision-1-2B-Q4_K_M.gguf` at revision
`32a5279d05b1c43f386f70775e4535496464712a` passes the native header validator.
The bounded fetch read the exact **10,959,488-byte aligned header** and stopped
before tensor data. All 285 tensor descriptors and their F32/BF16/Q4_K/Q6_K
formats are accepted, including the concatenated recurrent projections. Native
preparation confirms 24 blocks, six noncausal full-attention layers, 18 causal
recurrent layers, and a 248,320-token vocabulary. The configured test context was
2,048 tokens; the metadata's 262,144-token training context is not a tested runtime
capacity or performance claim.

The checkpoint's pinned `new256-profile.json` exactly matches the bundled reference.
Every one of its 256 labels encodes and decodes to the published single token.
All 256 also extend each of three exact rendered assistant prefixes by precisely
one token, preserving the whole preceding prompt: **768 boundary checks** across
English, Unicode/tool state, and all 256 options. Those prompts used 85, 125 and
2,004 tokens. The final case uses short placeholder descriptions; real routing
descriptions and conversation state must still fit the configured limit.

Reproduce explicitly from the repository root:

```sh
python scripts/fetch-tdecision-header.py --output artifacts/tdecision-header
NEXTORA_TDECISION_HEADER_MANIFEST="$PWD/artifacts/tdecision-header/manifest.json" \
NEXTORA_TDECISION_HEADER_REPORT="$PWD/artifacts/tdecision-header/native-report.json" \
  cargo test --locked -p nextora-engine --lib tdecision_header_tests \
  -- --include-ignored --nocapture
```

The fetch shares the strict bounded GGUF reader with the DR-Tulu2 check, requires
HTTP partial-content support, and verifies the pinned header length and SHA256.
The ordinary unit suite checks the small profile fixture without downloading any
model data; the real-header test is ignored unless explicitly selected. The
[verification record](validation/tdecision-header-2026-12-03.json) records inputs,
results and limits. It does not validate the 2,171,213,696-byte full file's integrity,
read pretrained weights, compute classifier logits, or establish device support.

### Primary contracts

- [T-Decision-1 announcement and noncausal attention requirement](https://huggingface.co/blog/t-tech/t-decision-1), released 1 December 2026.
- [Official adapter at pinned 2B GGUF revision](https://huggingface.co/t-tech/T-Decision-1-2B-GGUF/blob/32a5279d05b1c43f386f70775e4535496464712a/src/tdecision_adapter.py).
- [Pinned New256 profile](https://huggingface.co/t-tech/T-Decision-1-2B-GGUF/blob/32a5279d05b1c43f386f70775e4535496464712a/tokenizer/new256-profile.json).

The bundled profile is reference data for tests and attribution. Production must
use the profile supplied with its chosen checkpoint; Nextora validates it again
against the loaded tokenizer.
