# Qwen3 GPU memory planner

Use a complete local Qwen3 or Qwen3 MoE GGUF with the unbanked, packed Vulkan graph and default math. Clear any GPU and RAM expert-bank overrides before collecting the grid. The optional grid validates the checkpoint using the CPU loader, then uses the native Vulkan memory planner without creating a logical device or submitting compute work.

```bash
./target/release/nextora model-fit --model model.gguf --resident-grid --json-out fit.json
python scripts/plan-model-fit.py --report fit.json
```

On Windows use `target\release\nextora.exe`. Use `--target-vram-mib 16384` on the first command to model a hypothetical 16 GiB adapter. This deliberately ignores any local GPU budget snapshot. The host estimate still uses the machine running the first command. The second command accepts `--requests 1 2 3 4` and `--extra-gpu-mib 256` for an additional per-model allowance. It reads one local report and writes JSON to standard output.

## Reading the results

The default matrix compares one and four concurrent slots at 4,096, 8,192, 16,384, 32,768 and 65,536 tokens, plus a distinct requested context. Rows above the checkpoint's declared context appear under `skipped_contexts`. The two storage formats are F32 and Q4_64 GPU KV. The runtime supports only one compact KV slot. Multi-slot Q4_64 rows carry `status=unsupported` and omit memory estimates. Compact storage can affect outputs. Check quality separately. For the tiny test fixtures, add `--ctx 128` to the first command to include a supported length.

| Field | Meaning |
| --- | --- |
| `gpu_owned_budget_bytes` | The smallest of the runtime default of 70% of nominal capacity, the user's headroom ceiling and the detected adapter's fit budget when available. The fit budget already accounts for its snapshot margin. |
| `gpu_base_peak_bytes` | Dense weights once, any extra allowance once, then each slot's KV, growth overlap, attention, working buffers and packed route. Dense F32 allocates full history up front. |
| `gpu_balance_bytes`, `host_balance_bytes` | Remaining estimated bytes before optional expert caching. Negative means a shortfall. Null means the corresponding budget was unavailable. |
| `gpu_expert_ceiling_bytes`, `host_expert_ceiling_bytes` | Independent ceilings limited by the routed payload. The same expert may exist in both tiers, so summing them overstates unique coverage. |

The host estimate reserves dense file pages, OS margin and the native per-slot host working allowance. GPU geometry uses the current encoded tensors, including vector expansion and the largest selected gate, up and down projections at their actual mixed quantisation sizes. The planner estimates a per-slot peak even if slots reach different points in their requests.

A positive balance is a candidate for measurement. Driver overhead, buffer alignment, allocation counts, device dispatch limits, concurrent loads and runtime transient transfers can still prevent execution. Shared-memory GPUs can draw from one physical pool. Check the reported adapter index on multi-GPU hosts because the model-fit command chooses the largest eligible heap. Benchmark and check allocator high-water marks on the intended device before changing defaults.

## Live prompt admission

The resident MoE engine tracks each live GPU sequence's next KV growth increment plus one old buffer during migration. It updates that estimate after successful growth and releases it on sequence drop. RAM KV contributes zero to this GPU allowance. Current KV, compute scratch, weights and in-flight buffers already count against live device allocations.

Both immediate and deferred prompt uploads use a soft ceiling that leaves the larger of 10% of the owned budget or the sum of imminent KV growth estimates. Above that ceiling, prompt weights can still execute transiently or replace eligible same-sized cold entries. Decode admission, hard allocator checks, active leases and the set of routed experts are unchanged. The estimate covers the next growth step. A large jump can skip steps and still requires the normal allocation and eviction checks.

The expert-cache statistics expose `next_gpu_kv_growth_bytes`, `prefill_live_allocation_ceiling_bytes` and `prefill_cache_growth_room_bytes`. Use these alongside cache hits, evictions and fallback counters.

## Verification

```bash
python scripts/test-plan-model-fit.py
cargo test -p nextora-engine resident_grid
cargo test -p nextora-engine next_kv_growth
cargo test -p nextora-engine prompt_headroom
```

The Python tests use synthetic accounting inputs. Native tests cover generation of the grid from the two tiny GGUF fixtures, checked reservation updates, release and clipped growth. Performance and full-context parity still require device measurements.
