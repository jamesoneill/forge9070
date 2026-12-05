# DR-Tulu2 as a native research specialist

This integration checks the actual DR-Tulu2 text/tool contract, preserves its
published chat template, and supplies an explicit research profile. It does not
bundle the checkpoint or search services. Pretrained DR-Tulu2 generation,
research quality and physical RX 9070 XT performance remain unverified.

## Pinned sources and runtime scope

The model is Ai2's Apache 2.0 [DR-Tulu2-4B](https://huggingface.co/allenai/DR-Tulu2-4B/tree/bde87918a2252548660c1ed7cdb46bc87fc341d9),
based on Qwen3.5-4B. The pinned [official model card](https://huggingface.co/allenai/DR-Tulu2-4B/blob/bde87918a2252548660c1ed7cdb46bc87fc341d9/README.md)
describes a research agent trained with a 128K-token context and up to 150 tool
calls. Those training settings are not Nextora configuration recommendations.
The [official client](https://github.com/allenai/dr-tulu2/blob/b2ab734c3dc6c3a3925002249b392cd0c769aedc/drtulu2-client/README.md)
uses separate search/page-reading services and a vLLM GPU image. Its CUDA image
is not evidence of a working Radeon/WSL deployment.

The checked conversion is
[bartowski/allenai_DR-Tulu2-4B-GGUF, Q6_K](https://huggingface.co/bartowski/allenai_DR-Tulu2-4B-GGUF/blob/71847f39f71b2c9efa2eb76676c599f008e8fd22/allenai_DR-Tulu2-4B-Q6_K.gguf).
Its published file length is 3,689,876,672 bytes. That is a weight-file size, not
total RAM/VRAM consumption. The bounded header read retrieved 10,966,208 bytes
through tensor descriptors and alignment; no tensor payload or complete weight
file was downloaded. Full-file integrity and numerical pretrained-model parity
are separate checks.

| Observed property | Native consequence |
|---|---|
| GGUF architecture `qwen35`, 32 main layers, 2,560 hidden width, 248,320 vocabulary entries | Use the existing checked Qwen3.5 text adapter and actual embedded tokenizer. |
| Recurrent-layer boolean metadata and fused `attn_qkv_gate` / `ssm_beta_alpha` tensors | The conversion requires strict recurrent-pattern validation and the fused-input adapter. Older builds reject it; a filename alone is insufficient. |
| Embedded template SHA-256 `a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715` | Exactly matches the pinned official template; no template replacement is applied. |
| No `qwen35.nextn_predict_layers` or MTP head in this conversion | The original Transformers config's MTP declaration does not make this GGUF usable for native MTP. |
| Native `qwen35` execution is CPU or hybrid | Native resident-Vulkan execution and ROCm/HIP support are not added by this model profile. Managed residency uses its explicit CPU backend. |

The original model configuration includes vision metadata, but this profile and
the native adapter are text-only. Image inputs, vision projectors and upstream
benchmark performance are outside this validation.

## Start conservatively

The example uses 8,192 context tokens, a 1,024-token output cap and one active
sequence. These are bounded starting settings for evaluation, not measured
hardware limits. Both model state and latency grow with the work submitted;
leave RAM for the operating system and other applications.

For a checkpoint already present on Windows:

```powershell
.\target\release\nextora.exe serve `
  --backend cpu `
  --model F:\Models\allenai_DR-Tulu2-4B-Q6_K.gguf `
  --models-dir F:\Models `
  --ctx 8192 --max-tokens 1024 --parallel 1 `
  --ram-margin-mib 4096 --expert-ram-mib 0 --port 9070
```

In Linux/WSL, use that environment's actual model path, for example
`/mnt/f/Models/allenai_DR-Tulu2-4B-Q6_K.gguf` if the Windows volume is mounted
there. Native hybrid execution is an explicit experiment with `--backend hybrid`;
it keeps recurrent/attention work on the CPU while eligible projections use
Vulkan. Its benefit and WSL/driver behavior require measurement on the real
machine. The native package does not initialize ROCm/HIP.

For on-demand routing, the [research router profile](../examples/dr-tulu2/router.json)
registers the same model with `"backend":"cpu"` and a `research` alias:

```bash
./target/release/nextora serve --backend cpu \
  --models-dir /path/to/models \
  --router-config examples/dr-tulu2/router.json \
  --parallel 1 --ram-margin-mib 4096 --port 9070
```

The profile's 8 GiB host budget is illustrative. Shared memory admission still
checks weights, request-state reservations and other resident models. Use
`/api/router/status` and `/v1/status` to inspect actual planning/residency. An
alias does not bypass compatibility or memory limits. Keep the returned concrete
model ID when continuing the same research session.

## Tool contract and reasoning continuity

The [example request](../examples/dr-tulu2/request.json) adapts the upstream
query-only `search(query: string)` interface and
`webterminal(command: string)`. Upstream also has a search variant with an
optional integer `num_results`; match the schema to the tools the client
actually implements. The example prompt changes the source's 150-call budget
to 8 calls. That text alone does not enforce a limit: the client must count calls
and stop when its budget is exhausted.

The published template asks for this nested format:

```text
<tool_call>
<function=search>
<parameter=query>
observatory archive
</parameter>
</function>
</tool_call>
```

Nextora already parses that format into an OpenAI function-call object. Function
arguments are returned as a JSON string. The string schema matters: query text
such as `true` or `1` remains a string. Tool names must match an enabled function.
No additional speculative parser or permissive fallback is needed for the
source-verified DR format.

For a tool step, retain the complete returned assistant message, including
`reasoning_content` and `tool_calls`. The client executes the named tool in its
configured tool service and appends a `tool` message with the exact returned
`tool_call_id` and observed text result. Then submit the full messages array,
the same schemas and concrete model again. The server proposes calls; it does
not run `webterminal` commands on the host.

The official template preserves reasoning for assistant steps **after the latest
real user query**, including earlier steps in that query's search/read loop. It
does not retain reasoning from older, separate user queries. This is the actual
pinned template behavior, even though the model card broadly describes
preserving earlier thinking. The tests cover both cases. Keep
`chat_template_kwargs.enable_thinking: true` for the research profile;
`preserve_thinking: false` is rejected by the native API. Content-only clients
that drop reasoning or tool metadata cannot preserve this loop.

The native SSE path provides separate reasoning deltas and indexed function-call
deltas. It does not stream raw XML as if it were an executed tool result. Pending
or orphaned tool results are rejected before generation.

## Context and service limits

Use `/api/context` with the real tools and history to count the model template
and tokenizer. A configured context includes the prompt **and** reserved output;
`max_tokens` is not extra capacity. A long search result can consume much of an
8K window. Select relevant source excerpts and enforce client limits on total
calls, tool output and elapsed work.

[Explicit context compaction](CONTEXT-COMPACTION.md) is available when the client
chooses it. Preserve recent complete research turns and review lossy summaries;
there is no silent automatic compaction of the DR tool loop. A caller summary
can repair an already oversized history. A locally generated summary itself
needs room for its input and bounded output.

The official model card recommends a 24 GB BF16-capable GPU and 32 GB system RAM
for its BF16/128K research configuration. That is the publisher's configuration,
not a verified fit on a 16 GB RX 9070 XT. Quantization and a shorter context
change memory use, but neither the GGUF file size nor a header pass proves speed,
model quality or usable concurrency.

## Reproduce the checks

The committed [source fixtures](../tests/fixtures/dr-tulu2/README.md) contain the
unaltered template, small metadata, original prompt/descriptions, upstream
license and pinned hashes. Ten original conversations have independent Python
Jinja2 reference renderings. Default Rust tests check those hashes/renderings,
the active research reasoning boundary and source-rendered XML round trips.

```bash
cargo test --locked -p nextora-engine --lib dr_tulu2
cargo build --locked -p nextora-engine --bin nextora
python scripts/validate-dr-tulu2.py --binary target/debug/nextora \
  --output artifacts/dr-http.json
```

The HTTP harness uses synthetic Qwen3.5 weights and the actual official template.
It verifies native execution, separated reasoning/tool output, tool-result
continuation and SSE. It executes no real web searches or terminal commands and
provides no research-quality score.

To reproduce the optional real-header check, the helper reads exactly through
GGUF metadata/descriptors under a 16 MiB range cap, then closes the response
before tensor payload:

```bash
python scripts/fetch-dr-tulu2-header.py --output artifacts/dr-header
NEXTORA_DR_TULU2_HEADER_MANIFEST="$PWD/artifacts/dr-header/manifest.json" \
  cargo test --locked -p nextora-engine --lib dr_tulu2_real_header \
  -- --ignored --nocapture
```

Use a build containing the fused `qwen35` adapter and recurrent-pattern checks.
The test validates all header geometry/formats and native template/tokenizer
construction, then plans one 8K CPU state. It never loads weight values. This
distinction is recorded in the [validation evidence](validation/dr-tulu2-protocol-2026-12-03.json).
