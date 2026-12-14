# Q3 attention on Vulkan

The experimental kernel now covers a single decode step from packed keys and
values through grouped scores, stable softmax and weighted output. The test
driver submits one operation at a time, reads the results on the host and
passes the actual GPU outputs to the next stage. Production inference keeps
its existing cache formats and dispatch policy.

## Run the check

Use a little-endian 64-bit Linux or Windows host with Python 3.10+, a Vulkan
loader and a compute device supporting host-visible coherent storage. Build
the shader from a trusted checkout. The probe checks the five-word SPIR-V
header and accepts versions 1.0 through 1.3 for its Vulkan 1.1 target. Run
SPIR-V Tools for complete module validation. On Linux with glslang and
SPIR-V Tools, run

```sh
mkdir -p artifacts
glslangValidator -V --target-env vulkan1.1 \
  crates/nextora-engine/shaders/experimental/q3_kv.comp -o artifacts/q3_kv.spv
spirv-val --target-env vulkan1.1 artifacts/q3_kv.spv
python scripts/test-q3-kv.py
python scripts/test-q3-probe.py
python scripts/validate-q3-vulkan.py artifacts/q3_kv.spv --device 0
```

The probe prints the selected Vulkan device. On the target Radeon, include
`--expected-device "RX 9070 XT"` to reject software fallback or a different
adapter. Select other adapters with `--device`. A missing device or a mismatch
fails the run.

## What the probe checks

- The host rejects invalid grouped heads, undersized strides and oversized
  buffers or dispatches before binding descriptors.
- Op 3 packs 128 coordinates into 52 bytes. The probe checks both caches
  byte for byte against the independent CPU oracle, including short blocks,
  zero rows and multiple token positions. Non-finite inputs and scale overflow
  must set the documented status bits.
- Op 4 produces scaled grouped scores. Op 6 uses one 128-lane workgroup per
  head, subtracts the maximum visible score and normalises only the occupied
  prefix. The input and output buffers are distinct. Op 5 applies these
  probabilities to the packed values.
- The test checks five shapes, including dimension 129 and a 131-token prefix.
  It also checks uniform large scores and rejection of non-finite occupied
  inputs. NaN values in unused padding must remain unread. Output length and
  padding are checked. Absolute and relative tolerances are both
  0.00002 against attention computed over CPU-decoded Q3 values. This comparison
  measures arithmetic parity. It does not measure quality loss against FP32.

## Evidence and limits

The 12 December 2026 run used shaderc and SwiftShader Device (Subzero). All
five cases matched the packed reference. The largest absolute output error
was 0.000000217. A deliberate one-unit change to the weighted result failed
the probe, as did requiring a Radeon on the software driver.

Readbacks and queue waits are deliberate correctness checks. A production
path still needs resident buffers, scheduling, model quality checks and
physical device tests. This run establishes no speedup or RDNA4 result.

The offline probe tests can run on Windows and Linux without a Vulkan driver.
They check the native struct layouts on 64-bit hosts and rejection of invalid
headers, oversized geometry and missing output. The Vulkan command above
remains the device execution test and must pass on each intended adapter.
