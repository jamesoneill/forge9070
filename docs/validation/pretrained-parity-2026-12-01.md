# Pretrained numerical and tokenizer validation — 2026-12-01

The complete published DSpark drafter passes an independent numerical comparison
on controlled feature inputs. The native MiniCPM5 tokenizer rule also agrees with
the accessible published MiniCPM5-1B tokenizer on a corpus derived from its full
vocabulary. These are separate checks with different limits.

| Check | Result and scope |
|---|---|
| Complete pretrained DSpark BF16 drafter | Passed two fixed seven-row blocks against bounded NumPy float64 equations, including context append, hidden rows, all vocabulary logits, confidence and cached K/V. |
| Native MiniCPM5 tokenizer rule with published vocabulary | Passed 133,682 encoding and decoding cases derived from 130,560 vocabulary entries, plus Unicode, whitespace, numeric, special-token, code and deterministic random inputs. |
| Matching pretrained Qwen3-4B target and DSpark pair | Not executed. Only the target GGUF header was downloaded to bind tokenizer metadata and geometry. Acceptance, target quality and quantization effects are untested. |
| Full pretrained MiniCPM5 MoE | Not executed. The advertised MoE repositories were inaccessible in this session; the documented approximately 6.8 GB quantized file also exceeded the available workspace budget. |

The structured evidence is in [DSpark results](dspark-pretrained-2026-12-01.json)
and [tokenizer results](minicpm5-tokenizer-2026-12-01.json). These checks used the
in-progress feature branch based on `fe0ccbfd993271acbb4343b92cc604d18876f43c`,
Linux x86-64 and Rust 1.100.0. No physical-GPU performance measurement was made.

## Complete pretrained drafter

The source is
[deepseek-ai/dspark_qwen3_4b_block7](https://huggingface.co/deepseek-ai/dspark_qwen3_4b_block7/tree/3457dff1417cb84927f6098a5fcb7cee85c934b7),
revision `3457dff1417cb84927f6098a5fcb7cee85c934b7`. Its complete
2,786,273,970-byte safetensors artifact contains 64 BF16 tensors. The full source
SHA-256 was checked against the publisher's LFS object identity:

```text
f9e31587608441f235d46410e7201f8cb1647be5cd077065c89cc02c37ae86a7
```

The streaming validation importer retained the original BF16 tensor bytes in a
2,786,273,280-byte GGUF. Its SHA-256 is:

```text
b6ab2176059eedba808c380499409d4097ebbb1cbdf162d4bc6f61581958310c
```

The reference implements the
[pinned DeepSpec equations](https://github.com/deepseek-ai/DeepSpec/tree/005e03b81cec38b7da6399833d609ee89a2587f2)
independently in NumPy 2.3.5. It decodes stored BF16 exactly and accumulates in
float64, converting at most 16 MiB of weight rows at a time. It does not execute
the upstream PyTorch model. The native implementation accumulates in F32.

Inputs are three deterministic, F32-rounded **synthetic target-feature rows** of
width 12,800. The first call uses two cached rows, anchor ID 9707 and a seven-token
requested prefix. The second appends one row, uses controlled anchor ID 382 and
requests five tokens. Both calls evaluate all seven trained draft rows. The test
checks that proposals leave cached context K/V unchanged.

All 2,127,104 corrected vocabulary logits, 35,840 hidden values, 14 confidence
logits and the initialized K/V values satisfy the tolerance fixed before the
native run: `absolute_error <= 0.0005 + 0.00005 * abs(reference)`. All 14
full-block argmax IDs agree, including the two rows outside the second call's
requested prefix.

| Output | Largest absolute error across both calls |
|---|---:|
| Corrected logits | 0.000058832 |
| Normalized hidden rows | 0.000051232 |
| Context keys | 0.000005708 |
| Context values | 0.000015357 |
| Confidence logits | 0.000005287 |

This establishes numerical agreement for the complete pretrained **drafter** on
these inputs. It does not establish acceptance or language quality with its
trained target, long-context behavior, or a speedup. The Qwen3-4B target weights
were not executed. The complete temporary drafter payload was removed after
recording its hashes and comparison; no pretrained weights are committed.

## Published vocabulary and native MiniCPM5 rule

The original tokenizer JSON comes from
[openbmb/MiniCPM5-1B](https://huggingface.co/openbmb/MiniCPM5-1B/tree/ac83f813ba7da263c51a9f3ec37c2072597e54af).
Its SHA-256 is
`3e065a558a034185fe299917b398685c1facd0169a9eea1e629eb30c171fed81`.
The GGUF tokenizer metadata comes from the pinned
[official MiniCPM5-1B GGUF](https://huggingface.co/openbmb/MiniCPM5-1B-GGUF/tree/5385560dd3e232bcc3577fd9442c332cad2facbd).
Only its first 8 MiB were retrieved. Preparation copies every `tokenizer.*`
metadata item into a valid **zero-tensor** GGUF and checks the tokenizer
fingerprint round trip.

The original GGUF declares a dense `llama` model and `llama-bpe` pre-tokenizer.
The validation command explicitly selects the native `minicpm5` rule and records
both names. The published dense model's original JSON is the reference; it is
not modified to match the engine. In particular, its source BPE declares
`ignore_merges=false`, whereas the native MiniCPM5 path uses `true`. The tested
corpus nevertheless has identical token IDs and decoded text. This comparison
tests outputs, not byte-identical tokenizer configuration.

Hugging Face `tokenizers==0.23.1` generates reference cases with automatic
BOS/EOS disabled. Every vocabulary ID contributes its decoded spelling to the
deduplicated input corpus; targeted edge cases and 4,096 seeded random strings
are added. Native encoding and decoding show **zero mismatches in 133,682
cases**. The corpus SHA-256 is
`bc33dc2fdefdf09be77e96920378ae705616ce946557c93a1812ee19d7c3b444`.

This does not establish that the inaccessible MoE checkpoint has identical
tokenizer metadata. It also does not add native inference support for the dense
MiniCPM5-1B `llama` architecture. The exact source options and validation override
remain explicit in the JSON report.

The official [OpenBMB app documentation](https://github.com/OpenBMB/MiniCPM-V-Apps#27-minicpm5-15b-a25b-gguf-files-text-only-moe-ios)
advertises `openbmb/MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF` at approximately 6.8 GB.
Anonymous Hugging Face API reads for that repository and
`openbmb/MiniCPM5-15B-A2.5B` returned HTTP 401 in this session. That observation
does not distinguish a private, gated or absent repository. Public dense 1B/2B
checkpoints are not substitutes for a pretrained MoE execution test.

## Reproduce the checks

The optional reference tools need Python with `numpy==2.3.5` and
`tokenizers==0.23.1`. Ordinary fixture/converter CI remains standard-library-only.
Use a dedicated directory with room for a 2.79 GB converted drafter, small
reference arrays and the Rust build cache. The download helper reserves at least
256 MiB beyond the source size and never keeps a second full safetensors copy.

Fetch the two immutable GGUF header prefixes and the published tokenizer JSON:

```bash
mkdir -p artifacts/pretrained-parity
python - <<'PY'
from pathlib import Path
import urllib.request

out = Path('artifacts/pretrained-parity')
sources = [
    ('qwen3-4b-header.gguf', 2497280256,
     'https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/'
     'bc640142c66e1fdd12af0bd68f40445458f3869b/Qwen3-4B-Q4_K_M.gguf'),
    ('minicpm5-1b-header.gguf', 688065920,
     'https://huggingface.co/openbmb/MiniCPM5-1B-GGUF/resolve/'
     '5385560dd3e232bcc3577fd9442c332cad2facbd/MiniCPM5-1B-Q4_K_M.gguf'),
]
for name, size, url in sources:
    request = urllib.request.Request(url + '?validation-header=1',
        headers={'Range': 'bytes=0-8388607', 'Accept-Encoding': 'identity'})
    with urllib.request.urlopen(request, timeout=60) as response:
        assert response.status == 206
        assert response.headers['Content-Range'] == f'bytes 0-8388607/{size}'
        payload = response.read(8388609)
        assert len(payload) == 8388608
    with (out/name).open('xb') as stream:
        stream.write(payload)
url = ('https://huggingface.co/openbmb/MiniCPM5-1B/resolve/'
       'ac83f813ba7da263c51a9f3ec37c2072597e54af/tokenizer.json')
with urllib.request.urlopen(url, timeout=60) as response:
    payload = response.read(16*1024*1024 + 1)
    assert len(payload) <= 16*1024*1024
with (out/'tokenizer.json').open('xb') as stream:
    stream.write(payload)
PY
```

Import and independently evaluate the drafter, then run the ignored native test:

```bash
python scripts/fetch_dspark_validation.py \
  --manifest tests/fixtures/dspark-qwen3-4b.manifest.json \
  --target-gguf artifacts/pretrained-parity/qwen3-4b-header.gguf \
  --output artifacts/pretrained-parity/dspark-qwen3-4b.gguf \
  --sha256 f9e31587608441f235d46410e7201f8cb1647be5cd077065c89cc02c37ae86a7
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
python scripts/reference_pretrained_dspark.py \
  --model artifacts/pretrained-parity/dspark-qwen3-4b.gguf \
  --output artifacts/pretrained-parity/dspark-reference
NEXTORA_DSPARK_MODEL="$PWD/artifacts/pretrained-parity/dspark-qwen3-4b.gguf" \
NEXTORA_DSPARK_REFERENCE="$PWD/artifacts/pretrained-parity/dspark-reference/reference.json" \
NEXTORA_DSPARK_REPORT="$PWD/artifacts/pretrained-parity/dspark-native.json" \
CARGO_INCREMENTAL=0 RAYON_NUM_THREADS=2 \
cargo test --locked -p nextora-engine --all-features --lib \
  pretrained_draft_matches_independent_reference -- --ignored --nocapture
```

Prepare and compare the published tokenizer:

```bash
python scripts/prepare_tokenizer_parity.py \
  --tokenizer-json artifacts/pretrained-parity/tokenizer.json \
  --gguf-header artifacts/pretrained-parity/minicpm5-1b-header.gguf \
  --output artifacts/pretrained-parity/tokenizer \
  --source-model openbmb/MiniCPM5-1B \
  --source-revision ac83f813ba7da263c51a9f3ec37c2072597e54af
CARGO_INCREMENTAL=0 cargo run --locked -p nextora-engine \
  --all-features --profile test --example tokenizer_parity -- \
  --model artifacts/pretrained-parity/tokenizer/tokenizer-only.gguf \
  --pre-tokenizer-override minicpm5 \
  --cases artifacts/pretrained-parity/tokenizer/tokenizer-cases.jsonl \
  --report artifacts/pretrained-parity/tokenizer/native-report.json
```

The download helper permits only pinned Hugging Face repositories and HTTPS
Hugging Face redirect hosts, enforces size and disk bounds, validates every
tensor's shape/dtype/finite payload, and verifies the whole source SHA-256 before
exclusive output publication. Model and provenance outputs cannot overwrite an
existing file or symlink. Offline regressions include truncated downloads, a
wrong full-source hash, prohibited redirect destinations and preserved existing
outputs. Run them with `python scripts/test-convert-dspark.py`.
