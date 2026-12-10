# CPU cache, conversation replay and validation

The new storage formats, replay, prompt lookup and hidden-vector endpoint are opt-in. Start with the existing default configuration for reference. Compare outputs and performance with the same checkpoint, seed and backend before enabling any option more widely.

## Choose an experiment

| Option | Scope | Behaviour |
| --- | --- | --- |
| `--host-kv q8`, `q4` or `q3` | Qwen3 and Qwen3 MoE on an explicit CPU backend, in generate, bench or single-model serve | Quantises keys and values in blocks of 32 as the model appends tokens. The default remains F32. |
| `--recurrent-cache-mib 256` | Single-model Qwen3.5 serve with CPU state | Reserves a total of 256 MiB across all sequence slots. Divide this value by the active slot limit to obtain each slot's allowance. |
| `--prompt-lookup` | Single-model Qwen3 and Qwen3 MoE serve | Checks prompt repeats against target logits for plain greedy requests. Only one active request with no waiting requests can start a new speculative block. |
| `--hidden-embeddings` | Qwen3 and Qwen3 MoE, including managed models | Enables a single raw text input on `POST /v1/embeddings`. Returns the L2-normalised final hidden vector for the last input token. |

These flags belong to the running process. Supply them on each launch. The router uses its existing reservation policy and rejects the three standalone cache and speculation options. A model change must still satisfy the launch flags.

The CPU packed cache uses 36 bytes per full row block for Q8, 24 for Q4 and 20 for Q3, including scale and offset metadata. The corresponding F32 block is 128 bytes. Short final blocks store only their encoded coordinates and metadata. The planner sums each K and V projection separately before allowing for vector growth, working memory and concurrent slots. These block sizes do not predict total process memory. Q8 uses a signed byte and scale. Q4 and Q3 use minimum-offset affine quantisation. Quality and speed can regress. This code leaves Vulkan Q4_64 and GGUF weights unchanged.

The normal CPU attention path shares KV reads across groups of two or four sibling query heads where possible. The grouped score array is capped at 1 MiB. Large inputs use the existing scalar path. Expert reads reserve their unpublished payload, let go of the cache mutex for disk I/O and recheck the available budget before publishing. Existing immutable leases remain valid. Optional background reads still require `NEXTORA_MOE_PREFETCH=1`.

## Replay behaviour

Qwen3.5 keeps up to eight recurrent snapshots per slot at completed prefill chunk boundaries. Snapshots include recurrent arrays and reference the same sequence's attention prefix. No snapshot is taken if the allowance is too small. The service requires a matching cache salt and equal input tokens up to the replay boundary. It truncates later snapshots after an edit and replays at least one token to rebuild logits. Exact executed prefixes retain the existing fast path. Reclaiming a slot, resetting a sequence or restarting the service can remove the snapshots. The cache lives only in memory.

Inspect `timings.recurrent_restored_tokens` and `timings.recurrent_checkpoints` in Chat Completions. A restore count of zero can mean ordinary full-prefix reuse. Check `usage.prompt_tokens_details.cached_tokens` for total reused tokens. Assign separate unpredictable cache salts to independent conversations.

Prompt lookup reads only the current sequence's recent history and verifies at most four rows at a time. It reserves 8 MiB per slot and limits each verification row set to 4 MiB. Rejections, stop sequences and EOS trim speculative suffixes. `timings.prompt_lookup` reports the candidate width, verification blocks, extra rows, reused rows and skips under contention. CPU and some MoE paths use serial verification, so speculation may add overhead. No learned draft model is involved.

## Run the measurements

The following examples use a local checkout with a built Nextora executable and user-supplied models. Use the executable under `target/release` or a copy on the command path. With Windows PowerShell use `target/release/nextora.exe`.

```bash
python scripts/benchmark-host-kv.py --binary target/release/nextora --model /models/qwen3.gguf --output artifacts/kv.json
```

The default sweep covers 4,096, 16,384 and 32,768 occupied tokens at 1, 2 and 4 requests, in F32, Q8, Q4 and Q3. The seed is repeated or shortened as tokens using the bench-only `--bench-prompt-tokens` flag. Reports compare planned state, measured rates, p95 completion and greedy checksum drift at matching occupancy. Use `--contexts 4096` for a shorter run. Checksum differences need separate quality evaluation.

For a coding-session replay benchmark, start a dedicated local server and run the client in a second terminal. Replace the model ID with the exact ID from `GET /v1/models`.

```bash
target/release/nextora serve --backend cpu --model /models/qwen35.gguf --parallel 4 --ctx 8192 --recurrent-cache-mib 256
python scripts/benchmark-conversations.py --model qwen35.gguf --output artifacts/conversations.json
```

The client sends synthetic code, edits it midway, and checks the answer against a cold greedy replay. Repeat without the recurrent allowance to establish a baseline. With authentication, set `NEXTORA_API_KEY` and use `--auth`. Use a dedicated instance because these tests exercise eviction and fill the queue.

For raw vectors start a Qwen3 server with `--hidden-embeddings`. Use an exact model ID or configured alias. Supply the bearer header if configured.

```bash
curl -sS http://127.0.0.1:9070/v1/embeddings -H 'Content-Type: application/json' -d '{"model":"qwen3.gguf","input":"How does the cache handle a reset?"}'
```

The server does no template rendering, special instruction formatting or additional EOS insertion for this endpoint. Input batches, custom dimensions and base64 are unsupported. Validate the checkpoint's intended pooling and retrieval performance before indexing data. Untrained or generic chat models may give poor retrieval results. The raw input sequence is reset before returning it to the pool.

See [Messages streaming](ANTHROPIC-MESSAGES.md) and [Qwen4 candidate text validation](QWEN4-VALIDATION.md) for the other changes.
