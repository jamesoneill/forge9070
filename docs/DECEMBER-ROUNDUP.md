# Nextora engineering roundup for 11–12 December 2026

The base is [PR #38](https://github.com/jamesoneill/forge9070/pull/38) at `3a51237c4418357d1e41d8493fdd64648dcb1546`. It already combines [22 development branches](WORKSTREAMS.md) and the reconciled content of #36. The changes here build on that integration. Applying #36 again would duplicate the Messages implementation. The separate #36 branch still has its own merge conflict.

## What changed

| Area | Change | How to check |
| --- | --- | --- |
| CI failure | The streamed tool input no longer overwrites the command-line options that hold the report path. | Run `python scripts/test-anthropic-report.py` and the hosted native validator. The offline test uses simulated HTTP responses. |
| Model unloading | A waiting caller can drain a busy model. Existing requests finish and cancellation restores admission. | [Test the three router endpoints](UNLOAD.md). |
| GPU and host memory | The planner counts per-slot memory and headroom. Prompt uploads account for the next KV growth of all live sequences. | [Run the Qwen3 planner](MODEL-FIT-PLANNER.md). |
| Shader fusion | The ordinary Qwen3 graph derives its descriptor pool size from routed, banked and dense layers. The allocator and encoder use the same decision for fused head normalisation and rotation. | Run the Rust descriptor test and software Vulkan tests. The existing fused pipeline's driver and geometry restrictions still apply. |
| Q3 KV cache | The experimental shader performs stable softmax. A host probe checks packed K/V, scores, probabilities, weighted values and failures. | [Run the Vulkan parity probe](Q3-VALIDATION.md). Production cache formats are unchanged. |
| Disk prefetch | A bounded opt-in worker reads predicted GGUF expert triplets into host memory. Its history now ages and its thread joins at shutdown. | Compare disabled, standard and higher frequency modes under the same workload. |
| Idle sessions | An optional controller can release one idle sequence after sustained host memory pressure. | Watch `idle_pressure_evictions` and `idle_sequences` at `GET /v1/status`. |
| Hardware validation | The new collector checks the chosen driver and synthetic output before running ten occupied-context tests on each host. | Use the commands below. No physical timing data is included. |

## Cache controls

For a Qwen3.8 Vulkan model, start with both prefetch settings unset. The existing `NEXTORA_MOE_PREFETCH=1` schedules at most one hint every 32 decode positions. The experimental `NEXTORA_MOE_NVME_STREAM=1` takes precedence and shortens that interval to four. Restart between trials. After 16 layer observations, experts with at least 25% selection frequency are eligible. Counts halve after 128 observations. The faster mode rotates away from the last accepted hint if another frequent expert qualifies. Demand reads still decide which experts run.

The worker can have one active and one queued hint. It uses existing bounded cache reservations, positional reads and buffered fallback. A full queue skips a hint. It cannot identify the storage medium or transfer weights directly to VRAM. Watch `runtime.execution.memory.predictive_host_prefetch` for bytes loaded, queue skips, budget skips and failures. Use `runtime.expert_cache` to distinguish direct reads from buffered fallback. Higher read frequency can increase contention. A full host cache may leave no room for prefetch.

For a single-model server, `NEXTORA_TRIM_IDLE_SESSIONS=1` enables selective removal under host memory pressure. Each one-second sample adds back reclaimable expert bytes before comparing available memory with the configured OS margin, subject to a 512 MiB floor. After three consecutive low samples the server tries to release one reset state or the oldest completed sequence. This can increase the next prompt's computation. Active leases remain outside the idle pool. Router mode keeps its existing model eviction policy.

## Windows and WSL2 on one Radeon

Use a release build of the same revision on each host. Use one RX 9070 XT and identical GGUF shards, UTF-8 prompt and power settings. Inspect `nextora doctor` for the Vulkan adapter index on each OS. Replace the device index and driver note in these examples. The report contains local paths, so inspect it before sharing.

The collector verifies the bundled fixture hash, four expected token IDs and the output `AAAA` on the selected GPU. It records the driver's raw Vulkan version field separately from the API version. The preflight tests synthetic inference. Use a real checkpoint supporting 65,536 tokens for the actual grid. The five capacities are 4,096, 8,192, 16,384, 32,768 and 65,536, each with one and four concurrent sequences. The tokenised prompt is cycled or truncated to fill the context minus the 128 decode steps. A full run can be expensive. Use the planner first.

On Windows, from the repository root, run

```powershell
python scripts/benchmark-radeon-grid.py capture --binary target/release/nextora.exe --model model.gguf --prompt-file seed.txt --device 0 --driver-note "Windows driver build" --output windows-grid.json
```

On WSL2, run

```bash
python3 scripts/benchmark-radeon-grid.py capture --binary target/release/nextora --model model.gguf --prompt-file seed.txt --device 0 --driver-note "WSL2 driver build" --output wsl2-grid.json
```

Where a working HIP build of llama-bench is installed, append `--llama-rocm /path/to/llama-bench --llama-rocm-device ROCm0` to that host's capture. This records one synthetic prefill and decode baseline per context at one stream. The comparator keeps these measurements separate. There is no native ROCm backend or four-stream ROCm result in this change.

Copy the two reports to one directory and run

```bash
python3 scripts/benchmark-radeon-grid.py compare --windows windows-grid.json --wsl2 wsl2-grid.json --output comparison.json
```

A mismatched device, changed answer, missing cell or unexpected occupancy invalidates the comparison. Capture and comparison both refuse to replace existing outputs. A complete result measures rates for a specified workload. It cannot prove physical board identity, source identity or trained model quality.
