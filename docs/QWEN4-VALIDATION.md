# Qwen4 candidate checkpoints and Radeon validation

Use this procedure for a **local text GGUF with the `qwen4exp` architecture**. Nextora originally implemented this path for Qwen3.8. A model name or shared architecture label alone cannot establish support for a new checkpoint. The harness checks the loader, memory planner and fixed-step generation on the supplied files. Pretrained quality, vision, trained Qwen4 multi-token prediction and FP8 Vulkan execution have separate validation requirements.

## Run the text benchmark

Build the [native engine](NATIVE-ENGINE.md) from the same revision as the benchmark. Supply the first file of a complete GGUF set and a nonempty UTF-8 coding prompt of up to 128 KiB. Use a dedicated JSON report path. A completed attempt, including a failed benchmark, replaces any previous report at that path.

```powershell
python scripts/benchmark-qwen4.py `
  --binary .\target\release\nextora.exe `
  --model 'F:\Models\Qwen4\YOUR_FIRST_SHARD.gguf' `
  --prompt-file .\code-prompt.txt `
  --backend vulkan `
  --contexts 4096 32768 `
  --requests 1 2 4 `
  --decode-steps 128 --reps 3 --warmup 1 `
  --target-vram-mib 16384 `
  --output .\artifacts\qwen4-vulkan.json
```

The script runs locally and never downloads a checkpoint. Use `--timeout-seconds` to change the one-hour timeout per native command. Each context must exceed the decode count and fit within the training context. At least one warm-up is required. Use `--backend cpu` for a separate CPU run. The diagnostic `hybrid` path uses CPU state with GPU projections and reports no adapter identity. Use native Windows Vulkan when WSL exposes only software adapters. This procedure provides no ROCm or HIP measurements.

## What a passing report means

The `nextora.qwen4-benchmark.v2` report records the executable hash, SHA-256 for each shard in order and the prompt hash. Keep the original prompt and checkpoint revision privately for reproduction. The report omits prompt text, file paths and raw process output. A hash can reveal whether two runs used the same prompt.

1. Native inspection must recognise the text architecture and agree with the ordered shard names and total bytes. The harness checks input identity, size and modification time again after the run.
2. Every context and request count gets its own `model-fit` call. The script checks the selected backend's state reservation and records the advisory GPU ceiling. The VRAM target represents nominal capacity. It does not impose a live allocation cap or establish free memory.
3. The benchmark repeats or truncates the tokenised seed to `context − decode steps`. At 4096 with 128 steps, each request prefills 3968 tokens and ends with 4096 occupied positions. This synthetic workload continues through EOS. Repeated text can produce different cache behaviour from a natural coding conversation.
4. Each run must use the requested backend, agree on occupancy and reproduce the same greedy checksum across repetitions, request slots and concurrency levels at that context. The script verifies median aggregate rates and p95 decode completion time from the samples. Vulkan results require a hardware adapter. Hybrid results require reported hardware projections.

A failed native command or invalid measurement stops the sweep, records `passed: false` and the failed phase, and returns exit code 1. Check the corresponding native command locally for details. Argument errors stop before measurements. Run `python scripts/test-benchmark-qwen4.py` to exercise the harness with simulated responses.

## Evidence needed before release

- Compare tokenisation, templates, logits, state updates and generated text against a trusted reference using identical files and prompts. Greedy repeatability alone cannot establish accuracy.
- Record driver and firmware versions, available memory, clock conditions, allocation peaks and recovery after failures on the intended device. A Vulkan run on a different adapter cannot verify RX 9070 XT performance.
- Measure cache pressure separately. The existing `qwen4exp` path accesses selected `per_layer_token_embd.weight` rows through the GGUF reader. OS file caching can affect those reads. An asynchronous NVMe improvement needs measured evidence.
- Verify FP8 scale layouts and shader parity, Qwen4 trained-head decoding, recurrent and sparse attention history sharing, and any vision projector independently. The [Anthropic Messages adapter](ANTHROPIC-MESSAGES.md) documents its own protocol scope.
