#!/usr/bin/env python3
"""Convert a local, checked Qwen3DSparkModel vanilla checkpoint to Nextora GGUF.

This is the experimental nextora_dspark schema, not a generic llama.cpp draft.
Weights retain F32/F16/BF16 bytes and original HF tensor names. No downloaded
model code is executed. Inputs are read-only; output publication never replaces
an existing path. A target GGUF binds exact tokenizer metadata and dimensions.

Reference: https://github.com/deepseek-ai/DeepSpec/tree/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import tempfile

DTYPES = {'F32': (0, 4), 'F16': (1, 2), 'BF16': (30, 2)}
FORMATS = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f',
           7: '?', 10: 'Q', 11: 'q', 12: 'd'}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        check(key not in result, 'duplicate JSON key: ' + key)
        result[key] = value
    return result


def json_loads(data):
    def invalid(value):
        raise ValueError('non-finite JSON number: ' + value)
    return json.loads(data, object_pairs_hook=no_duplicates, parse_constant=invalid)


def string(value):
    raw = value.encode('utf-8')
    return struct.pack('<Q', len(raw)) + raw


def positive_int(config, key, limit):
    value = config.get(key)
    check(type(value) is int and 1 <= value <= limit, 'invalid config.' + key)
    return value


def positive_f32(value):
    if type(value) not in (float, int):
        return False
    try:
        rounded = struct.unpack('<f', struct.pack('<f', value))[0]
    except (OverflowError, struct.error):
        return False
    return math.isfinite(rounded) and rounded > 0


def validate_config(config):
    check(isinstance(config, dict), 'config must be an object')
    check(config.get('architectures') == ['Qwen3DSparkModel'], 'only Qwen3DSparkModel is supported')
    check(config.get('model_type') == 'qwen3', 'DSpark backbone must be qwen3')
    check(config.get('markov_head_type') == 'vanilla', 'only vanilla Markov heads are supported')
    check(config.get('hidden_act') == 'silu', 'only SwiGLU/silu is supported')
    for key in ['attention_bias', 'mlp_bias', 'use_sliding_window', 'tie_word_embeddings']:
        check(config.get(key, False) is False, 'unsupported config.' + key)
    dropout = config.get('attention_dropout', 0.0)
    check(type(dropout) in (float, int) and dropout == 0, 'nonzero draft attention dropout is unsupported')
    window = config.get('sliding_window')
    check(window is None or (type(window) is int and window == 0), 'sliding-window draft is unsupported')
    check(config.get('rope_scaling') is None, 'scaled draft RoPE is unsupported')
    for key, limit in [('hidden_size', 65536), ('vocab_size', 2000000),
                       ('intermediate_size', 1048576), ('num_hidden_layers', 512),
                       ('num_target_layers', 512), ('head_dim', 65536),
                       ('num_attention_heads', 65536), ('num_key_value_heads', 65536),
                       ('markov_rank', 65536), ('block_size', 32),
                       ('max_position_embeddings', 1048576)]:
        positive_int(config, key, limit)
    heads, kv, dim = (config[k] for k in ['num_attention_heads', 'num_key_value_heads', 'head_dim'])
    check(heads % kv == 0 and dim % 2 == 0 and heads * dim <= 1048576, 'invalid draft GQA/RoPE geometry')
    check((config['vocab_size'] + config['hidden_size']) * config['block_size'] * 4 + 4 <= 128 * 1024 * 1024,
          'draft block exceeds the 128 MiB output limit')
    check(config.get('layer_types') == ['full_attention'] * config['num_hidden_layers'], 'draft layers must all use full attention')
    mask = config.get('mask_token_id')
    check(type(mask) is int and 0 <= mask < config['vocab_size'], 'invalid mask token')
    taps = config.get('target_layer_ids')
    # The final HF hidden state is after RMSNorm, unlike intermediate residual taps.
    check(isinstance(taps, list) and 1 <= len(taps) <= 16
          and all(type(i) is int and 0 <= i < config['num_target_layers'] - 1 for i in taps)
          and all(a < b for a, b in zip(taps, taps[1:])),
          'target layer IDs must be increasing intermediate post-layer taps (maximum 16)')
    check(positive_f32(config.get('rms_norm_eps')), 'invalid RMS epsilon')
    rope = config.get('rope_parameters')
    if rope is not None:
        check(isinstance(rope, dict) and set(rope) <= {'rope_type', 'rope_theta'}
              and rope.get('rope_type') == 'default', 'only default full RoPE is supported')
        theta = rope.get('rope_theta')
    else:
        theta = config.get('rope_theta')
    check(positive_f32(theta), 'invalid RoPE theta')
    check(type(config.get('enable_confidence_head')) is bool, 'enable_confidence_head must be boolean')
    check(not config['enable_confidence_head'] or 'confidence_head_with_markov' in config,
          'enabled confidence head requires explicit confidence_head_with_markov')
    check(type(config.get('confidence_head_with_markov', False)) is bool, 'confidence_head_with_markov must be boolean')
    return config


def expected_tensors(config):
    c = validate_config(config)
    h, v, r, d = (c[k] for k in ['hidden_size', 'vocab_size', 'markov_rank', 'head_dim'])
    q, kv, ff = c['num_attention_heads'] * d, c['num_key_value_heads'] * d, c['intermediate_size']
    shapes = {
        'embed_tokens.weight': [v, h], 'lm_head.weight': [v, h],
        'fc.weight': [h, len(c['target_layer_ids']) * h], 'hidden_norm.weight': [h], 'norm.weight': [h],
        'markov_head.markov_w1.weight': [v, r], 'markov_head.markov_w2.weight': [v, r],
    }
    if c['enable_confidence_head']:
        shapes['confidence_head.proj.weight'] = [1, h + (r if c.get('confidence_head_with_markov', False) else 0)]
        shapes['confidence_head.proj.bias'] = [1]
    for layer in range(c['num_hidden_layers']):
        for suffix, shape in {
            'input_layernorm.weight': [h], 'post_attention_layernorm.weight': [h],
            'self_attn.q_norm.weight': [d], 'self_attn.k_norm.weight': [d],
            'self_attn.q_proj.weight': [q, h], 'self_attn.k_proj.weight': [kv, h],
            'self_attn.v_proj.weight': [kv, h], 'self_attn.o_proj.weight': [h, q],
            'mlp.gate_proj.weight': [ff, h], 'mlp.up_proj.weight': [ff, h], 'mlp.down_proj.weight': [h, ff],
        }.items():
            shapes[f'layers.{layer}.{suffix}'] = shape
    return shapes


class GgufReader:
    def __init__(self, stream):
        self.stream = stream
        self.consumed = 0

    def read(self, count):
        check(0 <= count <= 64 * 1024 * 1024 and self.consumed + count <= 128 * 1024 * 1024, 'GGUF metadata read limit exceeded')
        data = self.stream.read(count)
        check(len(data) == count, 'truncated GGUF metadata')
        self.consumed += count
        return data

    def integer(self, fmt):
        return struct.unpack('<' + fmt, self.read(struct.calcsize(fmt)))[0]

    def text(self):
        return self.read(self.integer('Q')).decode('utf-8')

    def value(self, kind, depth=0):
        check(depth <= 4, 'nested GGUF metadata too deep')
        if kind == 8:
            return self.text()
        if kind == 9:
            child, count = self.integer('I'), self.integer('Q')
            check(count <= 2000000, 'GGUF metadata array too large')
            return [(child, self.value(child, depth + 1)) for _ in range(count)]
        check(kind in FORMATS, 'unsupported GGUF metadata type')
        return self.integer(FORMATS[kind])


def target_metadata(path):
    with Path(path).open('rb') as stream:
        reader = GgufReader(stream)
        check(reader.read(4) == b'GGUF' and reader.integer('I') == 3, 'target must be GGUF v3')
        reader.integer('Q')
        count = reader.integer('Q')
        check(count <= 100000, 'too many GGUF metadata keys')
        metadata = {}
        for _ in range(count):
            key, kind = reader.text(), reader.integer('I')
            check(key not in metadata, 'duplicate GGUF metadata key')
            metadata[key] = (kind, reader.value(kind))
        return metadata


def canonical_value(kind, value):
    result = struct.pack('<I', kind)
    if kind == 8:
        return result + string(value)
    if kind == 9:
        return result + struct.pack('<Q', len(value)) + b''.join(canonical_value(k, v) for k, v in value)
    return result + struct.pack('<' + FORMATS[kind], value)


def tokenizer_digest(metadata):
    digest = hashlib.sha256(b'nextora-dspark-tokenizer-v1\0')
    for key in sorted(k for k in metadata if k.startswith('tokenizer.')):
        digest.update(string(key))
        digest.update(canonical_value(*metadata[key]))
    check('tokenizer.ggml.tokens' in metadata, 'target lacks tokenizer vocabulary')
    return digest.hexdigest()


def check_target(config, metadata):
    def get(key):
        check(key in metadata, 'missing target metadata ' + key)
        return metadata[key][1]
    arch = get('general.architecture')
    check(arch == 'qwen3', 'target must be native ordinary dense Qwen3')
    check(get(arch + '.embedding_length') == config['hidden_size'], 'target/draft hidden widths differ')
    check(get(arch + '.block_count') == config['num_target_layers'], 'target/draft layer counts differ')
    tokens = get('tokenizer.ggml.tokens')
    check(isinstance(tokens, list) and len(tokens) == config['vocab_size']
          and all(kind == 8 and isinstance(text, str) for kind, text in tokens),
          'target/draft vocabulary sizes or token types differ')
    return tokenizer_digest(metadata)


def read_safetensors(path, expected):
    size = Path(path).stat().st_size
    with Path(path).open('rb') as stream:
        raw = stream.read(8)
        check(len(raw) == 8, 'truncated safetensors length')
        length, = struct.unpack('<Q', raw)
        check(2 <= length <= 16 * 1024 * 1024 and 8 + length <= size, 'invalid safetensors header length')
        manifest = json_loads(stream.read(length))
    return 8 + length, validate_manifest(manifest, size - 8 - length, expected)


def validate_manifest(manifest, payload_bytes, expected):
    """Validate descriptors separately so pinned upstream headers are testable."""
    check(isinstance(manifest, dict), 'safetensors header must be an object')
    tensors = {k: v for k, v in manifest.items() if k != '__metadata__'}
    check(tensors.keys() == expected.keys(),
          'unexpected tensor set; missing=' + repr(sorted(expected.keys() - tensors.keys()))
          + ', extra=' + repr(sorted(tensors.keys() - expected.keys())))
    intervals = []
    for name, record in tensors.items():
        check(isinstance(record, dict) and set(record) == {'dtype', 'shape', 'data_offsets'}, 'invalid tensor descriptor: ' + name)
        check(isinstance(record['dtype'], str) and record['dtype'] in DTYPES, 'unsupported tensor dtype: ' + name)
        check(record['shape'] == expected[name] and all(type(d) is int for d in record['shape']), 'incorrect tensor shape: ' + name)
        offsets = record['data_offsets']
        check(isinstance(offsets, list) and len(offsets) == 2 and all(type(i) is int for i in offsets), 'invalid offsets: ' + name)
        start, end = offsets
        check(0 <= start < end <= payload_bytes and end - start == math.prod(record['shape']) * DTYPES[record['dtype']][1], 'invalid tensor payload: ' + name)
        intervals.append((start, end, name))
    intervals.sort()
    previous = 0
    for start, end, name in intervals:
        check(start == previous, 'overlapping or non-contiguous safetensors payload: ' + name)
        previous = end
    check(previous == payload_bytes, 'unexpected trailing safetensors bytes')
    return tensors


def finite_payload(block, dtype):
    """Check exponent fields without converting stored weights."""
    width = DTYPES[dtype][1]
    check(len(block) % width == 0, 'unaligned floating-point tensor payload')
    pattern = rb'[\x7c-\x7f\xfc-\xff]' if dtype == 'F16' else rb'[\x7f\xff]'
    for match in re.finditer(pattern, block):
        index = match.start()
        if index % width == width - 1:
            check(dtype != 'F16' and not (block[index - 1] & 0x80),
                  'non-finite tensor weight is unsupported')


def gguf_header(config, tensors, target_hash, provenance=None):
    metadata = {
        'general.architecture': (8, 'nextora_dspark'), 'general.type': (8, 'model'),
        'general.name': (8, 'Experimental Nextora Qwen3 DSpark draft'),
        'nextora_dspark.schema_version': (4, 1),
        'nextora_dspark.config_json': (8, json.dumps(config, sort_keys=True, separators=(',', ':'), allow_nan=False)),
        'nextora_dspark.target_tokenizer_sha256': (8, target_hash),
    }
    for key, value in (provenance or {}).items():
        metadata['nextora_dspark.source.' + key] = (8, value)
    entries = b''.join(string(k) + canonical_value(t, v) for k, (t, v) in sorted(metadata.items()))
    descriptions = bytearray()
    offset = 0
    for name, record in tensors.items():
        dims = list(reversed(record['shape']))
        descriptions.extend(string(name) + struct.pack('<I', len(dims))
                            + b''.join(struct.pack('<Q', d) for d in dims)
                            + struct.pack('<IQ', DTYPES[record['dtype']][0], offset))
        size = math.prod(dims) * DTYPES[record['dtype']][1]
        offset += (size + 31) // 32 * 32
    header = b'GGUF' + struct.pack('<IQQ', 3, len(tensors), len(metadata)) + entries + descriptions
    return header + bytes((-len(header)) % 32)


def convert(config_path, weights_path, target_path, output, source_model='', source_revision=''):
    paths = [Path(p).resolve(strict=True) for p in (config_path, weights_path, target_path)]
    output = Path(output)
    check(not output.exists() and not output.is_symlink(), 'output already exists')
    check(output.resolve() not in paths, 'output aliases an input')
    snapshots = [p.stat() for p in paths]
    with paths[0].open('rb') as source:
        config_bytes = source.read(1024 * 1024 + 1)
    check(len(config_bytes) <= 1024 * 1024, 'source config exceeds 1 MiB limit')
    config = validate_config(json_loads(config_bytes))
    target_hash = check_target(config, target_metadata(paths[2]))
    data_start, tensors = read_safetensors(paths[1], expected_tensors(config))
    tensors = dict(sorted(tensors.items(), key=lambda item: item[1]['data_offsets'][0]))
    provenance = {'model': source_model, 'revision': source_revision,
                  'config_sha256': hashlib.sha256(config_bytes).hexdigest()}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, prefix='.dspark-', delete=False) as dest:
            temporary = Path(dest.name)
            dest.write(gguf_header(config, tensors, target_hash, provenance))
            with paths[1].open('rb') as source:
                for record in tensors.values():
                    start, end = record['data_offsets']
                    source.seek(data_start + start)
                    remaining = end - start
                    while remaining:
                        block = source.read(min(remaining, 8 * 1024 * 1024))
                        check(block, 'safetensors changed during conversion')
                        finite_payload(block, record['dtype'])
                        dest.write(block)
                        remaining -= len(block)
                    dest.write(bytes((-(end - start)) % 32))
            dest.flush()
            os.fsync(dest.fileno())
        for path, before in zip(paths, snapshots):
            after = path.stat()
            check((before.st_size, before.st_mtime_ns, before.st_ino) == (after.st_size, after.st_mtime_ns, after.st_ino), 'input changed during conversion')
        os.link(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {'output': str(output), 'bytes': output.stat().st_size, 'tensor_count': len(tensors),
            'target_tokenizer_sha256': target_hash, 'weights_preserved': True,
            'schema': 'nextora_dspark.v1', 'pretrained_quality_verified': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--safetensors', type=Path, required=True)
    parser.add_argument('--target-gguf', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source-model', default='')
    parser.add_argument('--source-revision', default='')
    args = parser.parse_args()
    print(json.dumps(convert(args.config, args.safetensors, args.target_gguf, args.output,
                             args.source_model, args.source_revision), indent=2))


if __name__ == '__main__':
    main()
