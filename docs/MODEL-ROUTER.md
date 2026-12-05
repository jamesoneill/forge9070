# Native model routing and on-demand loading

Nextora's optional router mode serves a registered set of local models through
one HTTP endpoint. A request can select an exact model ID or a configured task
alias. Models load when first requested and remain resident while useful, within
the configured memory and residency limits.

Static aliases use deterministic routing. An optional trained CPU decision
model can select among configured specialists; see [native decision routing](NATIVE-DECISION-ROUTING.md)
for its label contract, fallback policy and evidence. Neither path downloads
models in response to chat requests. Routing selects a whole model for a
request; it is separate from expert selection inside a mixture-of-experts model
and from the target/drafter relationship in speculative decoding.

## Compatibility

Managed multi-model residency supports **dense `qwen3` checkpoints on
the CPU or native Vulkan backend, and `qwen35` specialists on CPU**. Each model
entry can set `backend` to `cpu` or `vulkan`; omitted values inherit the service
setting. CPU specialists can coexist with a Vulkan model. The normal single-model mode retains its
existing architecture support. A filename containing “Qwen” or the `.gguf`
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
with **Preload** and **Unload** controls. Its **Model or task** selector can start
a chat while the chosen model is cold. After an alias resolves, subsequent turns
use the concrete model displayed beside that alias. Changing the selection or
using **Clear chat** clears conversation history and allows the alias to resolve
again.

### Configuration fields

| Field | Meaning |
|---|---|
| `version` | Required schema version; currently `1`. |
| `ram_budget_mib` | Required positive aggregate host reservation limit. |
| `vram_budget_mib` | Aggregate Vulkan allocation/reservation limit; `0` requests the conservative device default. |
| `max_resident_models` | Maximum simultaneously resident models; default `2`. |
| `max_loading` | Maximum concurrent loads; this version requires `1`. |
| `max_waiters` | Bound on requests waiting for model availability; default `32`. |
| `idle_timeout_secs` | Idle eviction policy; default `300` seconds, with `0` disabling time-based expiry. |
| `models` | Registered exact catalogue IDs and optional per-model configuration. |
| `models[].ctx` | Context capacity, inherited from service settings if omitted. |
| `models[].backend` | Optional `cpu` or `vulkan` override; permits CPU specialists alongside a Vulkan model. |
| `models[].max_tokens` | Default output limit; when omitted, inherit the service limit clamped below that model's context capacity. |
| `models[].parallel` | Per-model request-state/admission limit, inherited if omitted. |
| `models[].pinned` | Keep a loaded model resident during automatic eviction; default `false`. |
| `aliases` | Names mapped to ordered lists of registered exact model IDs. |
| `default_model` | Destination for an explicit `"model":"auto"` request when no `auto` alias is defined. |
| `decision` | Optional native CPU decision classifier, allowed specialists, label profile and fallback policy; see [decision routing](NATIVE-DECISION-ROUTING.md). |

Model paths remain confined to the configured directory. The registry uses
catalogue IDs, not arbitrary request-supplied filesystem paths or URLs. Alias
targets must be registered models. Missing and unsupported models are errors.
If a CLI argument or saved service profile also specifies a nonzero Vulkan
allocation cap, it must agree with the router's explicit GPU budget. All
resident Vulkan models use the selected shared GPU adapter; CPU entries reserve
host memory under the same manager.

## Request selection

An exact registered ID always selects that model. An alias prefers a ready
model among its configured destinations; otherwise it uses the configured
order. Exact IDs take precedence over aliases. The client must still provide a
nonempty `model` field. Without a `decision` configuration, `auto` is an explicit
alias/default selection mechanism. With that configuration, its dedicated alias
invokes the native full-question decision classifier before selecting a specialist.

The static alias policy uses readiness and configuration order. It does not
inspect task meaning, tool support or tokenised context when choosing an alias
destination. Request syntax is validated before routing; template, tokenizer
and context checks run against the selected model afterward. If those checks
fail, the request returns an error instead of silently trying another model.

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

## Loading, eviction and cancellation

Concurrent requests for the same cold model join one loading operation. The
loader runs outside the active-generation slots. Requests waiting for a model
are bounded separately from the existing FIFO generation queue, and a single
waiting deadline covers model availability and execution admission.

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

The browser harness separately exercises the embedded router panel, task
selector, streamed chat, conversation affinity, preload/unload controls and
desktop/mobile layout against an actual local CPU service:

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
