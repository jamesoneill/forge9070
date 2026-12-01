#!/usr/bin/env python3
"""Create untrained DSpark and target GGUFs with independent float64 references.

Scalar Python float64 over F32-rounded weights/inputs. No inference engine or
numerical package runs. Tests equations, append-cache semantics, target taps,
Markov/confidence heads and tensor layout, not pretrained quality or speed.
Primary source: deepseek-ai/DeepSpec@005e03b81cec38b7da6399833d609ee89a2587f2.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import struct
from convert_dspark import GgufReader, expected_tensors, gguf_header, tokenizer_digest
from make_tiny_fixture import aligned, build_fixture, string, u32, u64

CONFIG = {
    'architectures': ['Qwen3DSparkModel'], 'model_type': 'qwen3',
    'attention_bias': False, 'attention_dropout': 0.0,
    'block_size': 4, 'bos_token_id': 256, 'eos_token_id': 256,
    'confidence_head_with_markov': True, 'dtype': 'float32',
    'enable_confidence_head': True, 'head_dim': 8, 'hidden_act': 'silu',
    'hidden_size': 32, 'initializer_range': 0.02, 'intermediate_size': 64,
    'layer_types': ['full_attention'] * 2, 'markov_head_type': 'vanilla',
    'markov_rank': 4, 'mask_token_id': 260, 'max_position_embeddings': 64,
    'max_window_layers': 2, 'num_anchors': 16, 'num_attention_heads': 2,
    'num_hidden_layers': 2, 'num_key_value_heads': 1, 'num_target_layers': 2,
    'pad_token_id': None, 'rms_norm_eps': 1e-6,
    'rope_parameters': {'rope_theta': 10000.0, 'rope_type': 'default'},
    'sliding_window': None, 'target_layer_ids': [0], 'tie_word_embeddings': False,
    'transformers_version': '5.10.2', 'use_cache': True,
    'use_sliding_window': False, 'vocab_size': 261,
}


def f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


def random_values(name, count, amplitude):
    state = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], 'little')
    values = []
    for _ in range(count):
        state = (1664525 * state + 1013904223) & 0xffffffff
        values.append(f32(amplitude * (((state >> 16) % 127) - 63) / 63))
    return values


def decode_gguf(raw):
    stream = io.BytesIO(raw)
    reader = GgufReader(stream)
    assert reader.read(4) == b'GGUF' and reader.integer('I') == 3
    tensor_count, count = reader.integer('Q'), reader.integer('Q')
    metadata = {}
    for _ in range(count):
        key, kind = reader.text(), reader.integer('I')
        metadata[key] = (kind, reader.value(kind))
    descriptors = []
    for _ in range(tensor_count):
        name, ndims = reader.text(), reader.integer('I')
        dims = [reader.integer('Q') for _ in range(ndims)]
        kind, offset = reader.integer('I'), reader.integer('Q')
        assert kind == 0
        descriptors.append((name, dims, offset))
    data_start = (stream.tell() + 31) // 32 * 32
    tensors = {}
    for name, dims, offset in descriptors:
        count = math.prod(dims)
        tensors[name] = (dims, list(struct.unpack_from('<' + 'f' * count, raw, data_start + offset)))
    return metadata, tensors


def encode_metadata(kind, value):
    from convert_dspark import FORMATS
    if kind == 8:
        return string(value)
    if kind == 9:
        child = value[0][0] if value else 8
        assert all(k == child for k, _ in value)
        return u32(child) + u64(len(value)) + b''.join(encode_metadata(k, v) for k, v in value)
    return struct.pack('<' + FORMATS[kind], value)


def make_target(output_scale=1.0):
    metadata, tensors = decode_gguf(build_fixture())
    metadata['qwen3.block_count'] = (4, 2)
    metadata['general.name'] = (8, 'Nextora synthetic two-layer DSpark target (untrained)')
    for name, values in list(tensors.items()):
        if name.startswith('blk.0.'):
            tensors[name.replace('blk.0.', 'blk.1.')] = values
    if output_scale != 1.0:
        metadata['general.name'] = (8, 'Nextora broad-distribution DSpark sampling target (untrained)')
        dims, weights = tensors['output.weight']
        tensors['output.weight'] = (dims, [float(v * output_scale) for v in weights])
    data, descriptors = bytearray(), bytearray()
    for name, (dims, values) in tensors.items():
        descriptors.extend(string(name) + u32(len(dims)) + b''.join(u64(i) for i in dims)
                           + u32(0) + u64(len(data)))
        data.extend(aligned(struct.pack('<' + 'f' * len(values), *values)))
    entries = b''.join(string(key) + u32(kind) + encode_metadata(kind, value)
                       for key, (kind, value) in metadata.items())
    target = aligned(b'GGUF' + struct.pack('<IQQ', 3, len(tensors), len(metadata)) + entries + descriptors) + data
    return bytes(target), metadata, tensors


def make_tensors():
    tensors = {}
    for name, shape in expected_tensors(CONFIG).items():
        if name.endswith('norm.weight') or name.endswith('layernorm.weight'):
            values = [f32(0.9 + (i % 9) * 0.025) for i in range(math.prod(shape))]
        elif name == 'confidence_head.proj.bias':
            values = [f32(0.15)]
        else:
            if name == 'embed_tokens.weight':
                amplitude = 0.55
            elif name.startswith('markov_head.'):
                amplitude = 0.5
            elif name == 'lm_head.weight':
                amplitude = 0.25
            elif name == 'fc.weight':
                amplitude = 0.3
            elif name == 'confidence_head.proj.weight':
                amplitude = -0.18
            else:
                amplitude = 0.18
            values = random_values(name, math.prod(shape), amplitude)
        tensors[name] = (shape, values)
    return tensors


def bf16_variant(tensors, target_hash):
    """Round storage to BF16, then decode those exact words for the reference."""
    decoded, manifest, payloads = {}, {}, []
    for name, (shape, values) in tensors.items():
        words = []
        for value in values:
            bits = struct.unpack('<I', struct.pack('<f', value))[0]
            words.append(((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) & 0xffff)
        raw = b''.join(struct.pack('<H', word) for word in words)
        decoded[name] = (shape, [struct.unpack('<f', struct.pack('<I', word << 16))[0] for word in words])
        manifest[name] = {'shape': shape, 'dtype': 'BF16'}
        payloads.append(aligned(raw))
    header = gguf_header(dict(CONFIG, dtype='bfloat16'), manifest, target_hash)
    return header + b''.join(payloads), decoded


def f16_variant(tensors, target_hash):
    """Encode IEEE F16 storage, then reference the independently decoded words."""
    decoded, manifest, payloads = {}, {}, []
    for name, (shape, values) in tensors.items():
        raw = struct.pack('<' + 'e' * len(values), *values)
        decoded[name] = (shape, list(struct.unpack('<' + 'e' * len(values), raw)))
        manifest[name] = {'shape': shape, 'dtype': 'F16'}
        payloads.append(aligned(raw))
    return gguf_header(dict(CONFIG, dtype='float16'), manifest, target_hash) + b''.join(payloads), decoded


def matvec(weights, vector):
    assert len(weights) % len(vector) == 0
    return [sum(w * x for w, x in zip(weights[start:start + len(vector)], vector))
            for start in range(0, len(weights), len(vector))]


def rms(vector, weights, eps=1e-6):
    scale = 1.0 / math.sqrt(sum(x * x for x in vector) / len(vector) + eps)
    return [x * scale * w for x, w in zip(vector, weights)]


def rope(vector, position, dim, theta=10000.0):
    result = list(vector)
    half = dim // 2
    for head in range(len(vector) // dim):
        for j in range(half):
            angle = position / theta ** (2 * j / dim)
            a, b = head * dim + j, head * dim + j + half
            result[a] = vector[a] * math.cos(angle) - vector[b] * math.sin(angle)
            result[b] = vector[a] * math.sin(angle) + vector[b] * math.cos(angle)
    return result


def per_head_norm(vector, weights):
    dim = len(weights)
    return [v for i in range(0, len(vector), dim) for v in rms(vector[i:i + dim], weights)]


def attention(query, keys, values, heads, kv_heads, dim):
    result = []
    for head in range(heads):
        q = query[head * dim:(head + 1) * dim]
        kv = head // (heads // kv_heads)
        scores = [sum(a * b for a, b in zip(q, k[kv * dim:(kv + 1) * dim])) / math.sqrt(dim)
                  for k in keys]
        unnorm = [math.exp(s - max(scores)) for s in scores]
        probabilities = [p / sum(unnorm) for p in unnorm]
        result.extend(sum(p * v[kv * dim + j] for p, v in zip(probabilities, values)) for j in range(dim))
    return result


def add(a, b):
    return [x + y for x, y in zip(a, b)]


def swiglu(gate, up):
    return [g / (1.0 + math.exp(-g)) * u for g, u in zip(gate, up)]


def draft_reference(tensors, features, anchor, count, omit=''):
    c = CONFIG
    def weight(name):
        return tensors[name][1]
    def mv(name, row):
        return matvec(weight(name), row)
    dim, size = c['head_dim'], c['block_size']
    projected = [rms(mv('fc.weight', row), weight('hidden_norm.weight')) for row in features]
    if omit == 'context_projection':
        projected = [list(row) for row in features]
    ids = [anchor] + [c['mask_token_id']] * (size - 1)
    hidden = [weight('embed_tokens.weight')[i * c['hidden_size']:(i + 1) * c['hidden_size']] for i in ids]
    context_keys, context_values = [], []
    for layer in range(c['num_hidden_layers']):
        prefix = f'layers.{layer}.'
        normed = [rms(row, weight(prefix + 'input_layernorm.weight')) for row in hidden]
        queries = [mv(prefix + 'self_attn.q_proj.weight', row) for row in normed]
        sources = projected + normed
        keys = [mv(prefix + 'self_attn.k_proj.weight', row) for row in sources]
        values = [mv(prefix + 'self_attn.v_proj.weight', row) for row in sources]
        if omit != 'qk_norm':
            queries = [per_head_norm(row, weight(prefix + 'self_attn.q_norm.weight')) for row in queries]
            keys = [per_head_norm(row, weight(prefix + 'self_attn.k_norm.weight')) for row in keys]
        queries = [rope(row, len(features) + i, dim) for i, row in enumerate(queries)]
        keys = [rope(row, i, dim) for i, row in enumerate(keys)]
        context_keys.append(keys[:len(features)])
        context_values.append(values[:len(features)])
        update = []
        for i, query in enumerate(queries):
            end = len(features) + i + 1 if omit == 'bidirectional' else len(keys)
            joined = attention(query, keys[:end], values[:end], c['num_attention_heads'], c['num_key_value_heads'], dim)
            update.append(mv(prefix + 'self_attn.o_proj.weight', joined))
        hidden = [add(row, delta) for row, delta in zip(hidden, update)]
        normed = [rms(row, weight(prefix + 'post_attention_layernorm.weight')) for row in hidden]
        update = [mv(prefix + 'mlp.down_proj.weight', swiglu(mv(prefix + 'mlp.gate_proj.weight', row),
                                                           mv(prefix + 'mlp.up_proj.weight', row))) for row in normed]
        hidden = [add(row, delta) for row, delta in zip(hidden, update)]
    hidden = [rms(row, weight('norm.weight')) for row in hidden]
    base_logits = [mv('lm_head.weight', row) for row in hidden]
    tokens, logits, confidence, previous_tokens = [], [], [], []
    previous = anchor
    for row, base in zip(hidden, base_logits):
        previous_tokens.append(previous)
        markov = weight('markov_head.markov_w1.weight')[previous * c['markov_rank']:(previous + 1) * c['markov_rank']]
        corrected = base if omit == 'markov' else add(base, mv('markov_head.markov_w2.weight', markov))
        prediction = max(range(c['vocab_size']), key=lambda token: corrected[token])
        confidence_input = row + ([0.0] * c['markov_rank'] if omit == 'confidence_markov' else markov)
        confidence.append(mv('confidence_head.proj.weight', confidence_input)[0] + weight('confidence_head.proj.bias')[0])
        logits.append(corrected)
        tokens.append(prediction)
        previous = prediction
    return {'anchor': anchor, 'count': count, 'context_rows': len(features),
            'projected_context': projected, 'context_keys': context_keys, 'context_values': context_values,
            'hidden': hidden, 'base_logits': base_logits, 'logits': logits, 'tokens': tokens,
            'previous_tokens': previous_tokens, 'confidence_logits': confidence,
            'confidence_probabilities': [1.0 / (1.0 + math.exp(-x)) for x in confidence],
            'requested_tokens': tokens[:count]}


def target_reference(tensors):
    def weight(name):
        return tensors[name][1]
    def mv(name, row):
        return matvec(weight(name), row)
    prompt = [65, 66, 90, 65]
    keys, values, steps = [[], []], [[], []], []
    dim = 32
    for position, token in enumerate(prompt):
        residual = weight('token_embd.weight')[token * dim:(token + 1) * dim]
        taps = []
        for layer in range(2):
            p = f'blk.{layer}.'
            normed = rms(residual, weight(p + 'attn_norm.weight'))
            query = rope(rms(mv(p + 'attn_q.weight', normed), weight(p + 'attn_q_norm.weight')), position, dim)
            key = rope(rms(mv(p + 'attn_k.weight', normed), weight(p + 'attn_k_norm.weight')), position, dim)
            keys[layer].append(key)
            values[layer].append(mv(p + 'attn_v.weight', normed))
            attn = attention(query, keys[layer], values[layer], 1, 1, dim)
            residual = add(residual, mv(p + 'attn_output.weight', attn))
            normed = rms(residual, weight(p + 'ffn_norm.weight'))
            residual = add(residual, mv(p + 'ffn_down.weight', swiglu(mv(p + 'ffn_gate.weight', normed),
                                                                 mv(p + 'ffn_up.weight', normed))))
            if layer == 0:
                taps = list(residual)
        hidden = rms(residual, weight('output_norm.weight'))
        steps.append({'token': token, 'taps': taps, 'hidden': hidden, 'logits': mv('output.weight', hidden)})
    return {'prompt': prompt, 'layer_ids': [0], 'steps': steps}


def build():
    target, metadata, target_tensors = make_target()
    tensors = make_tensors()
    manifest = {name: {'shape': shape, 'dtype': 'F32'} for name, (shape, _) in tensors.items()}
    target_hash = tokenizer_digest(metadata)
    payload = b''.join(aligned(struct.pack('<' + 'f' * len(values), *values)) for _, values in tensors.values())
    draft = gguf_header(CONFIG, manifest, target_hash) + payload
    bf16_draft, bf16_tensors = bf16_variant(tensors, target_hash)
    f16_draft, f16_tensors = f16_variant(tensors, target_hash)
    all_features = [random_values(f'target-features-{i}', CONFIG['hidden_size'], 0.6) for i in range(5)]
    initial = draft_reference(tensors, all_features[:3], 65, 4)
    appended = draft_reference(tensors, all_features, 66, 3)
    sensitivities = {}
    for omission in ['bidirectional', 'qk_norm', 'markov', 'context_projection', 'confidence_markov']:
        wrong = draft_reference(tensors, all_features[:3], 65, 4, omission)
        key = 'confidence_logits' if omission == 'confidence_markov' else 'logits'
        reference_flat = initial[key] if key == 'confidence_logits' else [x for row in initial[key] for x in row]
        wrong_flat = wrong[key] if key == 'confidence_logits' else [x for row in wrong[key] for x in row]
        difference = max(abs(a - b) for a, b in zip(reference_flat, wrong_flat))
        assert difference > 1e-3, (omission, difference)
        sensitivities[omission] = difference
    prefixes = []
    probabilities = initial['confidence_probabilities']
    thresholds = sorted(set([0.0, 1.0] + [float((a + b) / 2) for a in probabilities for b in probabilities if a < b]))
    for threshold in thresholds:
        length = next((i for i, p in enumerate(probabilities) if p < threshold), CONFIG['block_size'])
        prefixes.append({'threshold': threshold, 'length': length})
    assert any(0 < row['length'] < CONFIG['block_size'] for row in prefixes)
    reference = {
        'description': 'Independent float64 equations over synthetic untrained F32 weights and F32 inputs',
        'pretrained_quality_verified': False,
        'gguf_sha256': hashlib.sha256(draft).hexdigest(),
        'target_gguf_sha256': hashlib.sha256(target).hexdigest(),
        'target_tokenizer_sha256': target_hash,
        'config': CONFIG, 'initial_features': all_features[:3], 'appended_features': all_features[3:],
        'initial': initial, 'appended': appended, 'confidence_prefixes': prefixes,
        'omission_max_error': sensitivities, 'target_reference': target_reference(target_tensors),
        'bf16': {'description': 'Float64 equations over decoded BF16 stored weights; F32 input features',
                 'gguf_sha256': hashlib.sha256(bf16_draft).hexdigest(),
                 'initial': draft_reference(bf16_tensors, all_features[:3], 65, 4)},
        'f16': {'description': 'Float64 equations over decoded IEEE F16 stored weights; F32 input features',
                'gguf_sha256': hashlib.sha256(f16_draft).hexdigest(),
                'initial': draft_reference(f16_tensors, all_features[:3], 65, 4)},
    }
    return draft, target, bf16_draft, f16_draft, (json.dumps(reference, indent=2) + '\n').encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, nargs='?', default=Path(__file__).resolve().parents[1] / 'tests/fixtures/tiny-dspark.gguf')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    draft, target, bf16_draft, f16_draft, reference = build()
    sampling_target, _, _ = make_target(output_scale=0.03)
    products = {args.output: draft, args.output.with_name(args.output.stem + '-target.gguf'): target,
                args.output.with_name(args.output.stem + '-bf16.gguf'): bf16_draft,
                args.output.with_name(args.output.stem + '-f16.gguf'): f16_draft,
                args.output.with_name(args.output.stem + '-sampling-target.gguf'): sampling_target,
                args.output.with_suffix('.reference.json'): reference}
    if args.check:
        for path, data in products.items():
            assert path.read_bytes() == data, f'{path.name} differs from deterministic generator'
        print('DSpark fixture, target, and independent reference match the deterministic generator')
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        for path, data in products.items():
            path.write_bytes(data)
            print(path, len(data), 'bytes')


if __name__ == '__main__':
    main()
