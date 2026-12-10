# RX 9070 XT host comparison

Use the same machine, GPU, Nextora source commit and build profile, GGUF shards,
prompt, power settings and workload for both captures. Record driver versions
with each run. Copy the reports to one directory. The comparator runs offline.

Run the following from the repository root in each environment, substituting
the local executable, first shard, prompt path, driver note and output name.
Use a prompt you can share by digest. The collector normalizes UTF-8 text
line endings to LF, hashes the bytes supplied to stdin and omits the text.
A prompt digest can still identify a known prompt. Raw reports include paths.

```text
python scripts/benchmark-backends.py --nextora target/release/nextora.exe --nextora-backend vulkan --model model.gguf --prompt-file prompt.txt --ctx 4096 --decode-steps 128 --threads 4 --reps 5 --driver-note "Windows driver version" --output windows.json
python3 scripts/benchmark-backends.py --nextora target/release/nextora --nextora-backend vulkan --model model.gguf --prompt-file prompt.txt --ctx 4096 --decode-steps 128 --threads 4 --reps 5 --driver-note "WSL2 driver version" --output wsl2.json
python3 scripts/compare-radeon-hosts.py --windows windows.json --wsl2 wsl2.json --output comparison.json
```

Only use a WSL2 kernel reporting WSL2 in its release and a hardware Vulkan
adapter exposing AMD vendor ID, matching device IDs and RX 9070 XT names.
If the host exposes only a software or incompatible adapter, leave that
measurement unavailable. Existing reports without a prompt digest need a
fresh capture. The comparator refuses to overwrite output.

The comparison checks ordered shard hashes and sizes, engine version, workload,
FP32 KV settings, model configuration, sample durations, rates and greedy
checksums within and across hosts. Each reported ratio divides the WSL2 median
by the Windows median. The data cannot establish physical board identity,
source revision, output quality or the cause of any difference.

Where HIP/ROCm hardware execution is available, optionally add
`--llama-rocm PATH --llama-rocm-device ROCm0` with the actual llama-bench
executable and device to that host's capture. A complete set of validated
synthetic prefill and decode samples appears separately. An omitted run
appears as null. No native versus llama.cpp ratio is calculated.

Run the offline fixture suites with `python3 scripts/test-compare-radeon-hosts.py`
and `python3 scripts/test-benchmark-backends.py`.
