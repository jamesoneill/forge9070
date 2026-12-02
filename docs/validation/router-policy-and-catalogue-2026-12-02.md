# Router policy, CPU model families and catalogue validation — 2 December 2026

This extension builds on the on-demand router at
`11975bed142e6d1e3175fa7cd5e896218c8f6aa7`
([PR #32](https://github.com/jamesoneill/forge9070/pull/32)). It adds
availability/output-aware alias selection, a read-only route preview,
independent waiting-body budgets, managed CPU MoE families, and navigation for
larger model registries. The new review branch is
`feat/router-policy-and-catalogue`; it remains stacked on PR #32.

The [structured evidence](router-policy-and-catalogue-2026-12-02.json) records
compiled-source and executable hashes, exact local command history, complete
new-policy and mixed-family reports, the initial corrected Vulkan fixture
failure, and the unavailable local browser. These are local execution records.
Read the pull request's checks for the exact published revision's hosted result.

## Executed local checks

| Gate | Result |
|---|---|
| Default Rust library and binaries | **264 passed**, 0 failed; 51 explicitly gated tests ignored |
| All-feature Rust library and binaries | **269 passed**, 0 failed; 53 explicitly gated tests ignored |
| Dedicated managed shared-device Vulkan gate | **1 passed**, including numerical parity, ownership, overcommit and complete release |
| Optimized all-feature engine and command alias | Both executables built; no compiler warnings |
| New route-policy HTTP suite | **13 CPU and 13 software-Vulkan checks passed** |
| Mixed managed CPU families, default build | **13 checks passed**, including rejection of disabled MiniCPM5 |
| Mixed managed CPU families, all-feature build | **14 checks passed**, including actual MiniCPM5 HTTP execution |
| Existing router HTTP/SSE suite | **25 CPU and 25 software-Vulkan checks passed** |
| Existing single-model API suite | **30 checks passed** |
| Existing CLI/frontend suite | **21 checks passed** |
| Local browser attempt | Chromium executable missing; **0 page checks and 0 screenshots** |

Ignored hardware/external-data tests are not included in pass totals. The
dedicated managed Vulkan check was executed separately. Local GPU checks used
Mesa 25.0.7 llvmpipe with `LP_NUM_THREADS=2`; elapsed times are validation
runtimes, not physical-hardware performance measurements.

## Behavior exercised

The policy harness runs the real HTTP server over distinguishable synthetic
Qwen3 checkpoints. It verifies both output-limit spellings, explicit-ID
precedence over a colliding alias, selected-model defaults when limits are
omitted, exclusion of incompatible/cooling-down destinations, and alias
completion through an available model while another model remains active with
an earlier waiter. Exact IDs never silently redirect.

Route preview checks cover strict fields and token-limit validation, Bearer
authentication, Origin and JSON enforcement, ranked/excluded candidates,
unroutable explanations, and unchanged load/reservation/waiter counters. A
preview is a snapshot: it neither tokenizes a prompt nor promises future
admission.

Separate waiting-budget cases exhaust buffered body bytes with count capacity
remaining, and count capacity with byte capacity remaining. Both require an
HTTP 429 rejection and verify that cancellation returns credits while existing
generation remains active. Configuration boundaries are checked independently.

The mixed-family harness executes dense Qwen3, Qwen3 MoE and enabled MiniCPM5
through the real managed server. It checks aliases and concrete response
identity, JSON/SSE agreement, separate output/context limits, same-model prefix
reuse with cross-model cache isolation, co-residency, capacity eviction,
consistent reload, and complete reservation release. Managed `auto` selects
CPU for the CPU-only families before driver discovery. Unsupported explicit
Vulkan/Auto GPU settings and a positive owned-expert-cache budget fail with
policy diagnostics. Default builds reject MiniCPM5 explicitly.

Rust tests compare managed CPU execution with the ordinary CPU numerical path.
Memory-planning tests cover routed/shared FFN scratch and MiniCPM5 attention
scratch. A review found that a two-times final-KV allowance could omit the old
allocation while a vector moves during growth. The corrected CPU reserve
includes that overlap for each promised state slot; the regression traces
actual small vector capacity changes and scales the bound analytically rather
than allocating gigabytes. GPU reservation arithmetic is unchanged.

## Browser scope and source identity

The updated browser harness retains the existing real-chat, conversation
affinity, preload/unload, API-key, speed-runner, desktop/mobile and page-error
checks. It adds a 35-model registry, model/alias search, state filtering, paging,
polling focus preservation, output limits, active/waiting unload protection and
Use in chat. A mixed-output-cap alias regression covers the final chat-form
correction: an unresolved alias accepts the largest candidate ceiling, then
retains the concrete model's own ceiling after selection. Empty or unknown
destinations disable submission; the server remains responsible for availability
and full context admission. Resolving a narrower model through Count context
preserves the successful preview, and Clear chat can release that affinity
before any message has been sent.

The local `/usr/bin/chromium` wrapper exited with code 127 because
`/usr/lib/chromium/chromium` was missing. No page was opened; an empty page-error
list therefore establishes no browser success. Hosted Linux CI installs the
pinned browser and executes the complete final harness.

The final chat-form alias-cap and context-affinity corrections were made after
the local binaries were built. They change only embedded `ui/chat.js`; the Rust inference, router,
protocol and admission sources match the recorded compiled hashes. The evidence
explicitly records both versions. Hosted CI builds and tests the published
source, including this correction. No local browser pass is claimed for either
version.

## Corrected Vulkan validation setup

The first new Vulkan policy run passed eight checks, then rejected its busy
fixture's 131,072-position context through the existing attention-dispatch
capacity guard. The production engine was behaving as intended. The fixture
now uses a 32,768-token Vulkan context and 16,384-token output ceiling, matching
the already established router harness; CPU retains a 131,072-token context and
65,536-token output ceiling.

Both policy suites were rerun successfully with the same final validator hash.
The assertions proving active work, an existing waiter, independent alias
completion and cancellation cleanup are unchanged. The initial failure is
retained in the structured evidence instead of being counted as a pass.

## Reproduction and limits

See [MODEL-ROUTER.md](../MODEL-ROUTER.md) for configuration and the complete
validation commands. The added gates are:

```bash
python3 scripts/validate-native-router-policy.py \
  --binary target/release/nextora --backend cpu \
  --output artifacts/router-policy-cpu.json
python3 scripts/validate-native-router-policy.py \
  --binary target/release/nextora --backend vulkan \
  --output artifacts/router-policy-vulkan.json
python3 scripts/validate-managed-router-models.py \
  --binary target/release/nextora --require-minicpm5 \
  --output artifacts/router-models-minicpm5.json
```

Build with `--all-features` for the required-MiniCPM5 command; run the same
family validator without `--require-minicpm5` against a default build to verify
disabled-feature rejection. Select the intended Vulkan ICD for GPU checks.
CI executes default/all-feature and HTTP family checks on Linux and Windows,
with browser and software-Vulkan gates on Linux.

The fixtures are committed, untrained synthetic models. They establish the
tested control flow, numerical relationships and ownership behavior, not
pretrained language quality. Managed shared-device Vulkan remains limited to
dense Qwen3 with standard arithmetic and F32 GPU KV. Managed Qwen3 MoE and
feature-enabled MiniCPM5 use CPU. Qwen35/Qwen4exp and MoE Vulkan are outside this
managed scope. Routing remains deterministic; a learned semantic classifier and
benchmark-quality-based selection remain future work.

Host reservations are planning allowances, not a bound on all process RSS.
Waiting-body credits cover buffered HTTP body bytes rather than parsed objects.
Registry configuration remains immutable until restart, and no pretrained
models are downloaded by these checks.
