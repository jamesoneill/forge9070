# Qwen4 (qwen4exp) text checkpoint and Radeon validation

This procedure **does not claim that every Qwen4 GGUF is already compatible** with Nextora. The existing native `qwen4exp` path was originally developed for the Qwen3.8 family. Qwen4 may introduce metadata, tensors, attention patterns, optional vision projection and trained multi-token-prediction heads that differ from tested checkpoints. A shared architecture label alone is not sufficient to claim compatibility.

Primary checkpoint sources:
- [Qwen4-35B-A3B model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- [GGUF publication](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF)
- [Nextora native architecture](NATIVE-ENGINE.md)

## No silent feature downgrades

1. Use **a complete set** of all GGUF shards and independently record each shard's SHA-256.
2. Run `nextora inspect --model FIRST_SHARD --ctx 4096` before trying inference. The loader must reject unsupported tensor types, attention geometry or auxiliary heads. It must not silently ignore functional weights or pretend a vision-enabled checkpoint is text-only unless its text path is explicitly validated.
3. Use `nextora model-fit` to plan file and memory sizes. Model size, host RAM, VRAM and context memory are distinct. A 30+ GB Q4 checkpoint cannot reside wholly inside 16 GB VRAM.
4. Use **Windows Vulkan** if WSL exposes only software Vulkan. WSL2 ROCm/HIP is not currently a Nextora backend, so do not call the Windows-Vulkan tests WSL2-ROCm results.
5. Before measuring speeds, establish actual pretrained-text parity against a trusted implementation on the exact same weights and prompt. Capture tokenizer/template, sequence states, logits and decoded text across 4K/32K context. Test 1, 2 and 4 requests with measured memory headroom.

## Existing storage-backed PLE mechanism

The `qwen4exp` implementation reads selected `per_layer_token_embd.weight` rows through the GGUF reader instead of blindly materializing the entire table in VRAM. That is storage-backed access, **not** a validated NVMe asynchronous-prefetch speedup, and it does not mean the OS never caches file pages. It must be benchmarked under real memory pressure.

## Repeatable benchmark

Create a representative UTF-8 coding prompt and invoke:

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
  --output .\artifacts\qwen4-rx9070xt.json
```

The harness records first-shard/executable hashes, explicit backend, fit estimates, inspection and per-request benchmark results and errors. Model files are never downloaded, modified or automatically retried on CPU. Validate **all shard hashes separately**. Before comparing runs, capture Windows driver, Vulkan device, firmware, clock and actual available VRAM in separate evidence, as the report alone does not fingerprint those.

## Future feature gates

- **FP8 Vulkan:** require scale-layout verification, shader numerical parity and device support tests. An FP8 advertisement in another runtime does not establish Nextora support.
- **MTP:** the existing experimental learned Qwen3.5 MTP is architecture-specific. Qwen4 MTP requires its own checkpoint-layout and exact target-verification parity checks.
- **Shared KV:** Nextora has selective Qwen3 KV compaction and sequence-prefix reuse. Qwen4 sliding/pooled/QSA histories require separate correctness tests before sharing.
- **Vision:** do not accept a projector without a native image pipeline, correct tokenizer mapping and multimodal benchmark. Text-only serving is not vision support.
- **Anthropic Messages:** see [the separately scoped adapter](ANTHROPIC-MESSAGES.md). It is a restricted text/tool subset, not full Claude Code or streaming compatibility.

**Release gate:** No RX 9070 XT or WSL2 performance claim until full checkpoint generation, numerical parity, 1/2/4 concurrent requests, memory and failure-recovery tests pass.