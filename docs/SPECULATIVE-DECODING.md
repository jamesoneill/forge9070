# Experimental greedy speculative decoding

Nextora's `speculate` command uses previously observed prompt/output ngrams as
draft proposals, verifies every proposal with the target, and emits exactly the
ordinary target's greedy token sequence. It is an explicit CLI experiment, gated
by `experimental-speculative`. The default service and sampling paths do not use
it.

```bash
cargo build --release --locked -p nextora-engine --features experimental-speculative
target/release/nextora speculate \
  --model path/to/qwen3.gguf --backend vulkan \
  --ctx 4096 --prompt "Your raw prompt" --max-tokens 128 \
  --draft-tokens 8 --ngram-min 2 --ngram-max 8 --verify-baseline
```

On Windows, use `target\release\nextora.exe` and PowerShell continuation syntax.

## Verification and rollback

| Target | Actual verification |
| --- | --- |
| Dense ordinary Qwen3, resident Vulkan | Records every candidate's token graph and output projection into one bounded Vulkan submission; reads every logits and hidden row |
| Ordinary Qwen3 or Qwen3 MoE, CPU/hybrid | Serial target reference execution |
| Qwen3 MoE, resident Vulkan | Serial target execution, retaining every routed expert |
| Recurrent Qwen3.5/Qwen3.8 and MiniCPM5 | Rejected by this experiment; their state needs a separate rollback contract |

The recorded dense Vulkan path is submission batching. It is not a
matrix-batched attention kernel, and its existence does not establish a speedup.

The target output before the block scores candidate zero; the target output
after candidate zero scores candidate one, and so on. Acceptance requires the
exact target argmax, with the lowest token ID winning a tie. On mismatch, the
sequence rewinds to the accepted KV prefix, emits the target correction, and
continues from that correction. If every candidate matches, the final target row
can supply a bonus token.

EOS is verified like any other target decision but is never emitted as generated
text. Context limits and all candidate token IDs are checked before a block
starts. State from another loaded model is rejected. An execution failure
poisons a Vulkan sequence because partially submitted device writes cannot be
assumed reversible. Reset and normal ownership checks remain mandatory.
Initialized KV prefixes hide stale rows after rewind; subsequent decoding
overwrites those rows.

## Proposal and memory bounds

`--draft-tokens` accepts 1–32 tokens. Lookup chooses the longest matching ngram
and then the most recent historical match. It uses only tokens already observed
in the prompt or accepted output; it cannot predict unseen continuation text.

`--ngram-min` and `--ngram-max` must satisfy
`1 <= minimum <= maximum <= 16`. `--lookup-tokens` bounds the inspected history
and is at most 65,536. The default history window is 32,768.

By default, a rejection reduces the next proposal window to at most the accepted
prefix plus one token. Two complete accepted windows can increase it by one,
up to the requested maximum. Short historical matches do not grow the window.
`--fixed-draft-window` disables this adaptation. This is a simple prompt-lookup
policy, not a learned DSpark controller.

A block's output arrays are bounded to 128 MiB using checked arithmetic. Dense
Vulkan creates its additional readback buffer lazily, under the existing
allocation ceiling. Ordinary generation does not allocate that buffer. The
report states the maximum host output size and actual verification mode.

## Reports and correctness checks

The command returns JSON containing generated token IDs, text, finish reason,
prefill/decode timings and the runtime backend report. It counts proposal
attempts, verified blocks, proposed/accepted/discarded tokens, rejections,
fallback and bonus tokens, serial target steps and candidate verification steps.

An accepted EOS can appear in the acceptance counter without appearing in
generated token IDs. Work on subsequently discarded candidate suffixes is
included in the target verification counters.

`--verify-baseline` creates a fresh ordinary greedy sequence and compares every
emitted token and finish reason. A mismatch makes the command fail after printing
the report. Its timing ratio is a single follow-up measurement with warm model
caches, not a controlled performance benchmark. Use a fixed checkpoint,
quantization, context, prompts, output length, hardware and repeated measurements
before drawing throughput conclusions.

## Learned DSpark is a separate experiment

Native trained-head Qwen35 MTP is available separately through
`mtp-generate` in builds with `experimental-mtp`, with its own
recurrent rollback and hidden-state contract. See [MTP.md](MTP.md). The
prompt-lookup command's architecture table above describes only `speculate`.

The `dspark-generate` command loads the native learned Qwen3 DSpark backbone,
Markov head and confidence head described in [DSPARK.md](DSPARK.md). It has a
separate checkpoint converter, target-feature contract and draft memory reserve.
Its first supported target path is CPU or hybrid with serial greedy verification.

Prompt lookup does not load those weights and reports
`dspark_checkpoint_support: false`. Neither command claims the paper's
performance or general stochastic decoding support.

## Reproduce the checks

```bash
cargo test --locked -p nextora-engine --features experimental-speculative \
  --lib speculative::tests
NEXTORA_VULKAN_TEST=1 cargo test --locked -p nextora-engine \
  --features experimental-speculative --lib speculative_gpu_tests -- --ignored
```

The CPU tests cover exact greedy output after full and partial acceptance,
rejection, EOS, limits, wrong ownership, reset and rollback. The explicitly gated
Vulkan tests compare full logits and hidden rows to serial execution, count
submissions and inspect restored KV. The maximum-block test crosses a KV capacity
growth boundary with YaRN tables and both compact GPU and F32 RAM placement.

These are synthetic numerical fixtures. Software Vulkan is a correctness gate;
pretrained-model acceptance and physical GPU performance require separate
validation.
