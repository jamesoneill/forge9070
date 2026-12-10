# Nextora workstreams

The [integration branch](https://github.com/jamesoneill/forge9070/tree/nextora/integration) collects 22 branches for testing. Review each branch against its parent to isolate the change. A branch records a development checkpoint. Inclusion here does not enable experimental features by default.

## Engine and API changes

The first six branches start at main. The reconciliation also includes the original head of [PR #36](https://github.com/jamesoneill/forge9070/pull/36). The remaining branches build on the parents listed below. Use the [cache and replay guide](HOST-CACHE-AND-REPLAY.md) for limits and opt-in flags.

| Branch | Parent or inputs | Scope |
| --- | --- | --- |
| [expert-cache-io](https://github.com/jamesoneill/forge9070/tree/nextora/expert-cache-io) | main | Reserve memory under lock, then read expert batches outside it |
| [grouped-attention](https://github.com/jamesoneill/forge9070/tree/nextora/grouped-attention) | main | Reuse CPU keys and values across grouped query heads |
| [conversation-bench](https://github.com/jamesoneill/forge9070/tree/nextora/conversation-bench) | main | Exercise concurrent coding sessions, edits and isolation |
| [bench-occupancy](https://github.com/jamesoneill/forge9070/tree/nextora/bench-occupancy) | main | Control occupied prompt length independently of context capacity |
| [hidden-embeddings](https://github.com/jamesoneill/forge9070/tree/nextora/hidden-embeddings) | main | Opt-in Qwen3 last-token vectors for one string per request |
| [reconcile-pr36](https://github.com/jamesoneill/forge9070/tree/nextora/reconcile-pr36) | main and PR #36 | Reconcile the existing Messages API and Qwen4 harness with current routing |
| [messages-streaming](https://github.com/jamesoneill/forge9070/tree/nextora/messages-streaming) | reconcile-pr36 | Stream [Messages](ANTHROPIC-MESSAGES.md) text, tool events and terminal errors |
| [qwen4-validation](https://github.com/jamesoneill/forge9070/tree/nextora/qwen4-validation) | reconcile-pr36 and bench-occupancy | Validate [text benchmark](QWEN4-VALIDATION.md) shards, context and device |
| [host-kv](https://github.com/jamesoneill/forge9070/tree/nextora/host-kv) | grouped-attention and bench-occupancy | Bound CPU cache memory with optional Q8, Q4 and Q3 storage |
| [host-kv-bench](https://github.com/jamesoneill/forge9070/tree/nextora/host-kv-bench) | host-kv | Compare cache sizes, speed and greedy drift at matched occupancy |
| [recurrent-replay](https://github.com/jamesoneill/forge9070/tree/nextora/recurrent-replay) | host-kv | Reuse Qwen3.5 recurrent checkpoints after edits within a fixed budget |
| [prompt-lookup](https://github.com/jamesoneill/forge9070/tree/nextora/prompt-lookup) | host-kv | Verify greedy proposals while a single request has the server to itself |

## Experiments and clients

Each of these branches starts at the [initial integration commit](https://github.com/jamesoneill/forge9070/commit/d1e8eb96b1e6d2fcf6f4d3acd5dd96ab025221a0). Compare the branch against that commit to see just its files. The combined branch also includes follow-up error handling in prompt lookup and embeddings.

| Branch | Available for testing | Evidence still needed |
| --- | --- | --- |
| [rdna4-q3-kv](https://github.com/jamesoneill/forge9070/tree/nextora/rdna4-q3-kv) | GLSL block packing, attention scores and weighted values | Dispatch with host validation, softmax and numerical comparison on RDNA4 |
| [vulkan-iq4-nl](https://github.com/jamesoneill/forge9070/tree/nextora/vulkan-iq4-nl) | Dense paired-byte IQ4_NL shader | Device parity across shapes and measured throughput |
| [persistent-fusion](https://github.com/jamesoneill/forge9070/tree/nextora/persistent-fusion) | Fused residual update and RMS normalisation across rows | Dispatch integration and profiling against unfused operations |
| [async-staging](https://github.com/jamesoneill/forge9070/tree/nextora/async-staging) | Test-only two-slot mapped upload and Vulkan readback check | Driver memory behaviour, page locking and transfer timings on hardware |
| [dflash2](https://github.com/jamesoneill/forge9070/tree/nextora/dflash2) | [Draft metadata and greedy trace checks](DFLASH2-PREFLIGHT.md) | Trained draft execution, token agreement and acceptance rates |
| [qwen4-fp8-mtp-vision](https://github.com/jamesoneill/forge9070/tree/nextora/qwen4-fp8-mtp-vision) | [Scalar FP8 reference and geometry checks](QWEN4-GEOMETRY.md) | Trained prediction heads, image encoder, native inference and parity |
| [embedding-quality](https://github.com/jamesoneill/forge9070/tree/nextora/embedding-quality) | [Masked pooling and retrieval evaluation](EMBEDDING-EVALUATION.md) | Dedicated checkpoints, labelled retrieval and native pooling support |
| [auto-summary](https://github.com/jamesoneill/forge9070/tree/nextora/auto-summary) | [Client-side context thresholds](AUTO-SUMMARY.md) | Fidelity on long transcripts and live tool histories |
| [session-recovery](https://github.com/jamesoneill/forge9070/tree/nextora/session-recovery) | [Local plaintext journal](SESSION-RECOVERY.md) with crash recovery | End-to-end restart testing in a client. Live inference state is transient |
| [windows-wsl-radeon](https://github.com/jamesoneill/forge9070/tree/nextora/windows-wsl-radeon) | [Matched Windows and WSL2 comparison](RADEON-HOSTS.md) with separate llama.cpp ROCm evidence | Measurements from the same RX 9070 XT under matching workloads |

## Verification

The source job runs the offline script tests and compiles the experimental GLSL to SPIR-V. Software Vulkan exercises the staged transfer in the native Linux job. Experimental shaders are isolated from production dispatch. Hardware performance, real-weight behaviour and summary fidelity require separate measurements. Keep prompts, chat journals, model weights and local paths out of public test reports.
