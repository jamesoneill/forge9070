# Native model routing and on-demand loading

Nextora's optional router mode serves a registered set of local models through
one HTTP endpoint. A request can select an exact model ID or a configured task
alias. Models load when first requested and remain resident while useful, within
the configured memory and residency limits. A registry can contain up to 1,024
models; `max_resident_models` and memory admission independently limit how many
stay loaded. The registry limit is a configuration bound, not a claim that
1,024 models fit in memory or have been benchmarked together.

This first implementation uses deterministic routing. It does not infer task
quality from a model's self-reported confidence, train a router, or download
models in response to chat requests. Routing selects a whole model for a
request; it is separate from expert selection inside a mixture-of-experts model
and from the target/drafter relationship in speculative decoding.

## Compatibility

Managed multi-model residency supports these checked architecture/backend pairs:

| GGUF architecture | Managed CPU | Managed Vulkan |
|---|---|---|
| Dense `qwen3` | Supported | Supported |
| `qwen3moe` | Supported | Not supported by the shared-device managed path |
| `minicpm5_moe` | Requires an `experimental-minicpm5` build | Not supported by the shared-device managed path |

The normal single-model mode retains its existing architecture support.
A filename containing “Qwen” or the `.gguf`
extension does not establish compatibility: Nextora still checks the complete
checkpoint, tensor geometry, tokenizer and template.

Each resident model has its own immutable runtime, tokenizer, template and
request-state pool. Compatible GPU models share a Vulkan device and aggregate
allocation accounting. Residency is distinct from execution concurrency: the
global one-to-four active-request limit remains in force, together with each
model's configured limit. Multi-model residency does not add continuous GPU
batching.

The managed path currently requires standard arithmetic and F32 KV storage on
the GPU for Vulkan models. Fast math, direct-expert overrides, compact KV, RAM
KV and the diagnostic hybrid backend remain single-model options. This keeps
the initial shared-device policy consistent across resident models.

Managed CPU MoE execution reads every selected expert from the mapped checkpoint
and uses **no owned expert cache**. Omit `--expert-ram-mib` or set it to `0`;
a positive value is rejected because that cache is not part of this managed
reservation policy. CPU scratch planning includes routed and shared FFN widths,
routing vectors, MiniCPM5's attention gate, and allocation-growth peaks.
Managed `auto` selects CPU for the CPU-only families before hardware discovery
or shared-adapter reuse. Explicit GPU options remain binding, so an incompatible
`--device`, `--vram-mib` or `--allow-software-vulkan` request returns an error.

## Start the router

Store complete, compatible GGUF checkpoints under a local model directory. The
IDs below are illustrative filenames; replace them with the exact IDs present
in that directory.

Create `router.json`:

```json
{
  "version": 1,
  "ram_budget_mib": 8192,
  "vram_budget_mib": 4096,
  "max_resident_models": 3,
  "max_loading": 1,
  "max_waiters": 32,
  "max_waiting_body_mib": 64,
  "idle_timeout_secs": 300,
  "default_model": "general-small.gguf",
  "models": [
    {
      "id": "general-small.gguf",
      "ctx": 4096,
      "max_tokens": 512,
      "parallel": 2,
      "pinned": false
    },
    {
      "id": "code-small.gguf",
      "ctx": 8192,
      "max_tokens": 1024,
      "parallel": 1,
      "pinned": false
    }
  ],
  "aliases": {
    "summarize": ["general-small.gguf"],
    "code": ["code-small.gguf"],
    "auto": ["general-small.gguf", "code-small.gguf"]
  }
}
```

Linux or WSL:

```bash
./target/release/nextora serve \
  --models-dir /path/to/models \
  --router-config /path/to/router.json \
  --backend vulkan \
  --parallel 2 \
  --open-ui
```

Windows PowerShell:

```powershell
.\target\release\nextora.exe serve `
  --models-dir F:\Models `
  --router-config .\router.json `
  --backend vulkan `
  --parallel 2 `
  --open-ui
```

For CPU execution use `--backend cpu` and set `vram_budget_mib` to `0`.
Choose RAM/VRAM limits appropriate to the machine and the required contexts;
the example numbers are configuration examples, not fit or performance claims.

The router configuration is immutable for the life of the server. Change it
and restart to register models, modify aliases or alter budgets. `--model`
cannot be combined with `--router-config`. A saved service profile can supply
the directory and shared runtime settings, but its selected single model is
not automatically restored in router mode, and startup does not rewrite that
profile.

The browser console shows registered models, residency and memory reservations,
with **Preload**, **Unload** and **Use in chat** controls. Search by model ID or
task alias, filter by residency state, and navigate pages of at most 25 models.
Each model displays its architecture, context/output limits, request slots,
active/waiting requests, reservations, and available load/error information.
Polling preserves filters, the current page, and keyboard focus on retained
rows. Active leases and waiting requests disable idle unload.

The **Model or task** selector can start
a chat while the chosen model is cold. After an alias resolves, subsequent turns
use the concrete model displayed beside that alias. Changing the selection or
using **Clear chat** clears conversation history and allows the alias to resolve
again. Before resolution, the chat output control accepts up to the largest
candidate ceiling so the router can choose a compatible destination. After
resolution, the concrete model's own ceiling applies; server-side selection and
context admission remain authoritative.

### Configuration fields

| Field | Meaning |
|---|---|
| `version` | Required schema version; currently `1`. |
| `ram_budget_mib` | Required positive aggregate host reservation limit. |
| `vram_budget_mib` | Aggregate Vulkan allocation/reservation limit; `0` requests the conservative device default. |
| `max_resident_models` | Maximum simultaneously resident models; default `2`. |
| `max_loading` | Maximum concurrent loads; this version requires `1`. |
| `max_waiters` | Bound on requests waiting for model availability; default `32`. |
| `max_waiting_body_mib` | Optional independent buffered waiting-body limit, from `1` to `32768` MiB. Omission derives `max_waiters × 8 MiB`. This is not total parsed-object or process memory. |
| `idle_timeout_secs` | Idle eviction policy; default `300` seconds, with `0` disabling time-based expiry. |
| `models` | Registered exact catalogue IDs and optional per-model configuration. |
| `models[].ctx` | Context capacity, inherited from service settings if omitted. |
| `models[].max_tokens` | Per-request output ceiling. Omitted request limits use the smaller of this ceiling and `1024`. If absent from model configuration, inherit the service limit clamped below that model's context capacity. |
| `models[].parallel` | Per-model request-state/admission limit, inherited if omitted. |
| `models[].pinned` | Keep a loaded model resident during automatic eviction; default `false`. |
| `aliases` | Names mapped to ordered lists of registered exact model IDs. |
| `default_model` | Destination for an explicit `"model":"auto"` request when no `auto` alias is defined. |

Model paths remain confined to the configured directory. The registry uses
catalogue IDs, not arbitrary request-supplied filesystem paths or URLs. Alias
targets must be registered models. Missing and unsupported models are errors.
If a CLI argument or saved service profile also specifies a nonzero Vulkan
allocation cap, it must agree with the router's explicit GPU budget. All
resident models use the selected shared backend policy. Compatible Vulkan
models share the chosen GPU adapter; supported CPU-only families can use CPU
under a compatible `auto` policy.

## Request selection

An exact registered ID always refers to that model. Exact IDs take precedence
over aliases, including an ID named `auto`. The client must still provide a
nonempty `model` field. `auto` is an explicit alias/default selection mechanism,
not a semantic prompt classifier.

An alias excludes destinations whose configured output ceiling cannot satisfy
an **explicit** `max_tokens` or `max_completion_tokens`, and destinations in an
active failed-load retry cooldown. Among eligible destinations it prefers:

1. Ready models with a free request slot and no earlier model waiters.
2. Ready models whose slots are full or whose earlier waiters take precedence.
3. Models already loading or waiting for residency/memory capacity.
4. Unloaded models, or failed models whose retry cooldown has expired.
5. Models completing eviction.

Configuration order breaks ties within each group. Omitted output limits do not
filter candidates using a fabricated global default: the selected model's own
default applies. Exact/default destinations never redirect; an incompatible
explicit output limit returns `400`, and an active retry cooldown returns `503`.

Selection does not infer task meaning or compare generated-answer quality.
Request syntax is validated before routing; template, tokenizer and complete
prompt-plus-output context checks run against the selected model afterward.
Those checks can still return an error. There is no token-count guess based on
prompt bytes, and no silent model switch after request preparation begins.

```json
{
  "model": "code",
  "messages": [
    {"role": "user", "content": "Explain the following Rust function."}
  ],
  "max_tokens": 256,
  "temperature": 0,
  "stream": true
}
```

Send this body to `POST /v1/chat/completions`. The response's `model` field is
the concrete model that executed the request, including on every SSE chunk.
There is no mid-stream model switching. An explicit model request is not
silently redirected when loading or execution fails.

Nextora selects and leases the model before applying its template or tokenizer.
`POST /api/context` therefore uses the selected model too and can trigger a cold
load. KV state and exact-prefix caches stay within the owning model instance;
identical prompts or identical `cache_salt` values do not permit reuse across
models. Clients should retain the chosen concrete model for conversation
affinity when consistency across turns is required.

### Explain a route without loading

`POST /api/router/resolve` accepts a registered ID or alias and optional explicit
output limits:

```json
{"model":"code","max_completion_tokens":256}
```

The authenticated JSON endpoint returns a `nextora.router.route.v1` snapshot
with the selected model, decision reason, and ranked candidate details. These
include slot availability, existing waiters, context/output limits, retry timing,
and exclusion reasons. It does not load models, acquire slots, update counters,
reserve memory, or tokenize a prompt. Its `snapshot_only`,
`reservation_performed` and `prompt_fit_checked` fields state those boundaries.

A known selection with no eligible candidate returns HTTP `200` with
`routable:false`, `selected_model:null`, and a `selection_error` describing the
error a request would receive. Malformed fields return `400`; an unknown model
or alias returns `404`. Only `model`, `max_tokens` and `max_completion_tokens`
are accepted; both limit spellings must agree if present. Availability can
change after the preview, so the actual request repeats selection and admission.

## Loading, eviction and cancellation

Concurrent requests for the same cold model join one loading operation. The
loader runs outside the active-generation slots. Requests waiting for a model
have independent count and buffered-body-byte limits, separate from the existing
FIFO generation queue. Either exhausted limit returns `429` before a new wait
or load is admitted. Cancellation and deadlines return that waiter's credits.
A single waiting deadline covers model availability and execution admission.

A request lease protects its model during prompt preparation, waiting for
generation capacity and streaming. Automatic eviction chooses eligible idle
models; it cannot remove a model with an active lease. Request-state caches
must be released as part of eviction so KV and scratch allocations are
reclaimed with the weights. A pinned model remains eligible for an explicit
idle unload, but automatic eviction retains it.

Cancelling a waiting client releases that client's waiting credits. Other
clients can continue waiting for the shared load. A load already in progress
can finish and enter the resident cache even after its final waiter disconnects;
this version does not interrupt arbitrary GPU uploads midway through a command.
The registry retains the associated reservation until resources are released.
If a load is still waiting for capacity and its final waiter leaves, it can
discard its pending plan without allocating the model.

Load errors are recorded per model, so one failed checkpoint does not change
another model's destination or corrupt its state. Requests receive ordinary
JSON errors before SSE headers are sent. Busy models cannot be forcibly
unloaded through the administrative endpoint.

## Memory policy

The registry accounts for model weights, promised request-state capacity,
scratch space and loading peaks against one host budget and one GPU budget.
This includes retained idle request state and future context capacity, rather
than only the checkpoint's file size. A Vulkan device additionally enforces
the aggregate live-allocation ceiling.

Admission also checks current available physical host memory. It requires that
the sum of **all already admitted host reservations, the incoming model's host
plan and the largest applicable OS margin** fits the current available-memory
sample. This condition is checked while waiting and again when committing a
load. Already resident allocations are deliberately counted conservatively
again: the manager does not assume that it can precisely attribute resident
pages, operating-system caches or another process's memory. This can queue or
evict more aggressively than a less conservative fit estimate.

For integrated, software, virtual and unclassified GPU adapters, device-local
storage can consume system RAM. Its planned device reservation therefore also
contributes to the host plan. Only a recognised discrete, non-software GPU
avoids this additional host planning charge. The physical-memory policy does
not merge allocation counters: the shared Vulkan device continues to report
its actual host/device buffer allocations separately from these conservative
plans.

Host reservations are conservative planning bounds. Memory mapped file size is
not a measurement of physical resident RAM, and other processes can change
available memory after admission. The configured OS reserve and runtime
allocation checks remain relevant. A preflight or driver-allocation failure is
reported as a load failure; it does not trigger an unrequested backend switch.
Managed-model reservations do not include every byte of process or driver
overhead. Waiting HTTP bodies have a separate bounded byte ledger, reported
alongside the waiter count rather than charged as model memory.

Many registered models need not be resident at once. Cold loads add storage,
initialisation and upload latency. Keeping every model resident can also waste
memory on idle context state. Measure cold and warm request latency, actual
allocation totals and eviction frequency on the target machine when choosing
the budgets and residency limit.

## Administrative API

All API routes use the existing Bearer-key and same-origin checks.

| Route | Behaviour |
|---|---|
| `GET /health` | Reports a healthy router even when all registered models are cold. |
| `GET /v1/models` | Lists registered model IDs and residency states. |
| `GET /v1/status` | Includes the router snapshot alongside global admission information. |
| `GET /api/router/status` | Router totals and per-model states, load attempts/results, waiting clients, active leases and errors. |
| `POST /api/router/resolve` | Read-only selection diagnostics for a model/alias and optional explicit output limit; no model load or memory admission. |
| `POST /api/router/preload` | Load a registered model with body `{"model":"general-small.gguf"}`. |
| `POST /api/router/unload` | Unload an idle registered model using the same body shape. |
| `POST /api/models/load` | Alias of router preload while router mode is enabled. |
| `POST /api/models/unload` | Alias of router unload while router mode is enabled. |

Global configuration, tuning and Hub mutations are rejected with HTTP `409`
while router mode is active. These older operations assume one global selected
model and would otherwise conflict with live model leases. Perform setup and
tuning separately, then use the resulting compatible files/settings in the
router registry.

## Validation

The dedicated harness creates multiple distinguishable, untrained dense Qwen3
fixtures and exercises the actual HTTP and inference paths:

```bash
python3 scripts/validate-native-router.py \
  --binary target/release/nextora \
  --backend cpu \
  --output artifacts/native-router-cpu.json
```

With a configured software Vulkan ICD, run the same harness with
`--backend vulkan`. Its server explicitly permits software Vulkan for these
checks and defaults llvmpipe's worker pool to two threads unless
`LP_NUM_THREADS` was explicitly set. The GPU control-flow cases use a one-layer
fixture and short prompts to keep software-driver work bounded; the CPU
admission cases use four layers to retain observable active requests. A
software-driver pass establishes the exercised control and numerical
behaviour, not RX 9070 XT throughput or production hardware readiness.

The CPU deadline case covers cold capacity waiting, loading and global
generation admission. The software-Vulkan deadline case first warms both
models, then moves a request from its per-model slot wait to the global queue
by cancelling a different, globally queued request. It checks the same original
deadline without assuming a maximum cold-upload or in-flight GPU cancellation
latency. Separate Vulkan cases still exercise cold loading, coalescing and
cancellation.

The report records the binary and fixture hashes, completed checks, backend
and elapsed time. Relevant cases include exact/alias selection, one load for
concurrent cold requests, isolated prefix caches, capacity and eviction,
unload refusal for busy models, load failure isolation, cancellation and
deadline accounting, stream identity and authentication. Read the produced
report for checks that actually ran; this document does not claim a test run.

The additional policy harness exercises read-only previews, shared token-limit
validation, busy-model avoidance, failure cooldowns, and independent waiting
count/body budgets against the actual service:

```bash
python3 scripts/validate-native-router-policy.py \
  --binary target/release/nextora --backend cpu \
  --output artifacts/native-router-policy.json
```

Run it with `--backend vulkan` under the same explicit software-Vulkan setup for
GPU control-path evidence. Mixed CPU architecture serving has a separate gate:

```bash
python3 scripts/validate-managed-router-models.py \
  --binary target/release/nextora \
  --output artifacts/managed-router-models.json
```

The default build must demonstrate MiniCPM5 rejection. An all-feature binary
executes the MiniCPM5 cases; adding `--require-minicpm5` fails if that feature
was not compiled. Managed-runtime Rust tests compare ordinary and managed CPU
numerics, sequence ownership, slot limits, and reservation lifetimes. The HTTP
harness covers aliases, context/cache isolation, eviction/reload, and complete
resource release. None of these untrained fixtures establishes pretrained
language quality or physical-device throughput.

The browser harness separately exercises the embedded router panel, task
selector, streamed chat, conversation affinity, preload/unload controls and
desktop/mobile layout against an actual local CPU service. It registers 35
synthetic models to exercise search, alias membership, state filters, paging,
focus preservation, later-page operations, and active/waiting unload protection:

```bash
python3 scripts/validate-native-router-ui.py \
  --binary target/release/nextora \
  --chromium /usr/bin/chromium \
  --output artifacts/native-router-ui.json \
  --screenshots-dir artifacts/native-router-ui
```

It requires Python Playwright and Chromium. The screenshot directory is
optional. The harness blocks browser requests outside its isolated local
service and verifies that the API key is not persisted in browser storage.
