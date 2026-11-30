#!/usr/bin/env python3
"""Create an untrained MiniCPM5 MoE GGUF and independent scalar reference.

Three layers exercise leading dense SwiGLU, gated GQA without Q/K norms,
full split-half RoPE, selection-only router bias, all selected experts, and
multiple shared experts. Python float64 arithmetic uses F32-rounded stored
weights. This is an equation/state regression, not pretrained parity or speed.
Semantics: https://github.com/ggml-org/llama.cpp/pull/32644
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
from make_tiny_fixture import aligned, byte_token, string, u32, u64

EMBED, HEADS, KV_HEADS, HEAD_DIM, LAYERS = 8, 4, 2, 4, 3
DENSE, EXPERT_FF, EXPERTS, TOP_K, SHARED = 12, 6, 4, 2, 2
SCALE = struct.unpack('<f', struct.pack('<f', 1.7))[0]
EPS = struct.unpack('<f', struct.pack('<f', 1e-6))[0]
PROMPT = [65, 66, 90, 65]


def build():
    tokens = [byte_token(i) for i in range(256)] + [
        '</s>', '<s>', '<|im_start|>', '<|im_end|>', '<think>', '</think>',
        '<tool_call>', '</tool_call>',
    ]
    entries, tensors = [], {}

    def meta(key, kind, payload):
        entries.append(string(key) + u32(kind) + payload)

    def integer(suffix, value):
        meta('minicpm5_moe.' + suffix, 4, u32(value))

    def array(key, kind, values):
        encode = string if kind == 8 else u32
        meta(key, 9, u32(kind) + u64(len(values)) + b''.join(map(encode, values)))

    meta('general.architecture', 8, string('minicpm5_moe'))
    meta('general.type', 8, string('model'))
    meta('general.name', 8, string('Nextora synthetic MiniCPM5 equation fixture'))
    for key, value in {
        'block_count': LAYERS, 'context_length': 16, 'embedding_length': EMBED,
        'attention.head_count': HEADS, 'attention.head_count_kv': KV_HEADS,
        'attention.key_length': HEAD_DIM, 'attention.value_length': HEAD_DIM,
        'rope.dimension_count': HEAD_DIM, 'feed_forward_length': DENSE,
        'expert_feed_forward_length': EXPERT_FF, 'expert_count': EXPERTS,
        'expert_used_count': TOP_K, 'expert_shared_count': SHARED,
        'leading_dense_block_count': 1, 'expert_group_count': 1,
        'expert_group_used_count': 1, 'expert_gating_func': 2,
    }.items():
        integer(key, value)
    for key, value in {
        'rope.freq_base': 10000.0, 'attention.layer_norm_rms_epsilon': EPS,
        'expert_weights_scale': SCALE,
    }.items():
        meta('minicpm5_moe.' + key, 6, struct.pack('<f', value))
    meta('minicpm5_moe.expert_weights_norm', 7, b'\x01')
    meta('tokenizer.ggml.model', 8, string('gpt2'))
    meta('tokenizer.ggml.pre', 8, string('minicpm5'))
    array('tokenizer.ggml.tokens', 8, tokens)
    array('tokenizer.ggml.token_type', 4, [1] * 256 + [3, 3, 3, 3, 4, 4, 3, 3])
    array('tokenizer.ggml.merges', 8, [])
    meta('tokenizer.ggml.eos_token_id', 4, u32(256))
    meta('tokenizer.ggml.add_bos_token', 7, b'\x00')
    meta('tokenizer.ggml.add_eos_token', 7, b'\x00')
    meta('tokenizer.chat_template', 8, string(
        "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
    ))

    def tensor(name, dims, values):
        assert len(values) == math.prod(dims)
        raw = struct.pack('<' + 'f' * len(values), *values)
        tensors[name] = (dims, list(struct.unpack('<' + 'f' * len(values), raw)), raw)

    def random_tensor(name, dims, amplitude=0.35):
        state = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], 'little')
        values = []
        for _ in range(math.prod(dims)):
            state = (1664525 * state + 1013904223) & 0xffffffff
            values.append(amplitude * (((state >> 16) % 127) - 63) / 63)
        tensor(name, dims, values)

    def norm(name):
        tensor(name, [EMBED], [0.9 + 0.025 * j for j in range(EMBED)])

    random_tensor('token_embd.weight', [EMBED, len(tokens)], 0.65)
    random_tensor('output.weight', [EMBED, len(tokens)], 0.25)
    norm('output_norm.weight')
    for layer in range(LAYERS):
        prefix = f'blk.{layer}.'
        for kind in ['attn_norm', 'ffn_norm']:
            norm(prefix + kind + '.weight')
        for kind, dims in {
            'attn_q': [EMBED, HEADS * HEAD_DIM],
            'attn_k': [EMBED, KV_HEADS * HEAD_DIM],
            'attn_v': [EMBED, KV_HEADS * HEAD_DIM],
            'attn_gate': [EMBED, HEADS * HEAD_DIM],
            'attn_output': [HEADS * HEAD_DIM, EMBED],
        }.items():
            random_tensor(prefix + kind + '.weight', dims)
        if layer == 0:
            for kind, dims in {
                'ffn_gate': [EMBED, DENSE], 'ffn_up': [EMBED, DENSE],
                'ffn_down': [DENSE, EMBED],
            }.items():
                random_tensor(prefix + kind + '.weight', dims)
        else:
            random_tensor(prefix + 'ffn_gate_inp.weight', [EMBED, EXPERTS], 0.45)
            tensor(prefix + 'exp_probs_b.bias', [EXPERTS], [0.8, -0.2, -0.1, 0.4])
            for kind in ['gate', 'up', 'down']:
                pair = [EXPERT_FF, EMBED] if kind == 'down' else [EMBED, EXPERT_FF]
                random_tensor(prefix + f'ffn_{kind}_exps.weight', pair + [EXPERTS])
                pair = [EXPERT_FF * SHARED, EMBED] if kind == 'down' else [EMBED, EXPERT_FF * SHARED]
                random_tensor(prefix + f'ffn_{kind}_shexp.weight', pair)

    payload, descriptors = bytearray(), bytearray()
    for name, (dims, _, raw) in tensors.items():
        descriptors.extend(string(name) + u32(len(dims)) + b''.join(map(u64, dims)) + u32(0) + u64(len(payload)))
        payload.extend(aligned(raw))
    model = aligned(b'GGUF' + u32(3) + u64(len(tensors)) + u64(len(entries)) + b''.join(entries) + descriptors) + payload

    def values(name):
        return tensors[name][1]

    def mv(name, vector, expert=None):
        dims, data, _ = tensors[name]
        width, rows = dims[:2]
        if expert is not None:
            data = data[expert * width * rows:(expert + 1) * width * rows]
        return [sum(a * b for a, b in zip(data[row * width:(row + 1) * width], vector)) for row in range(rows)]

    def rms(x, w):
        scale = 1.0 / math.sqrt(sum(v*v for v in x) / len(x) + EPS)
        return [v * scale * weight for v, weight in zip(x, w)]

    def sigmoid(x):
        return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))

    def rope(vector, position):
        result = list(vector)
        half = HEAD_DIM // 2
        for head in range(len(vector) // HEAD_DIM):
            for j in range(half):
                angle = position / 10000.0 ** (2 * j / HEAD_DIM)
                a, b = head * HEAD_DIM + j, head * HEAD_DIM + j + half
                result[a] = vector[a] * math.cos(angle) - vector[b] * math.sin(angle)
                result[b] = vector[a] * math.sin(angle) + vector[b] * math.cos(angle)
        return result

    def ffn(prefix, x, suffix='', expert=None):
        gate = mv(prefix + 'ffn_gate' + suffix + '.weight', x, expert)
        up = mv(prefix + 'ffn_up' + suffix + '.weight', x, expert)
        return mv(prefix + 'ffn_down' + suffix + '.weight',
                  [g * sigmoid(g) * u for g, u in zip(gate, up)], expert)

    def reference(normalize=True, omit=''):
        keys, vals, steps = [[] for _ in range(LAYERS)], [[] for _ in range(LAYERS)], []
        for position, token in enumerate(PROMPT):
            residual = values('token_embd.weight')[token * EMBED:(token + 1) * EMBED]
            selected_layers = []
            for layer in range(LAYERS):
                prefix = f'blk.{layer}.'
                x = rms(residual, values(prefix + 'attn_norm.weight'))
                query = rope(mv(prefix + 'attn_q.weight', x), position)
                keys[layer].append(rope(mv(prefix + 'attn_k.weight', x), position))
                vals[layer].append(mv(prefix + 'attn_v.weight', x))
                attention = []
                for head in range(HEADS):
                    kv = head // (HEADS // KV_HEADS)
                    q = query[head * HEAD_DIM:(head + 1) * HEAD_DIM]
                    scores = [sum(a*b for a,b in zip(q, key[kv * HEAD_DIM:(kv + 1) * HEAD_DIM])) / math.sqrt(HEAD_DIM) for key in keys[layer]]
                    exp = [math.exp(score - max(scores)) for score in scores]
                    probs = [p / sum(exp) for p in exp]
                    attention.extend(sum(p * row[kv * HEAD_DIM + j] for p,row in zip(probs,vals[layer])) for j in range(HEAD_DIM))
                if omit != 'gate':
                    gate = mv(prefix + 'attn_gate.weight', x)
                    attention = [a * sigmoid(g) for a,g in zip(attention, gate)]
                residual = [a+b for a,b in zip(residual, mv(prefix + 'attn_output.weight', attention))]
                x = rms(residual, values(prefix + 'ffn_norm.weight'))
                if layer == 0:
                    update = [0.0] * EMBED if omit == 'dense' else ffn(prefix, x)
                    selected_layers.append([])
                else:
                    probs = [sigmoid(v) for v in mv(prefix + 'ffn_gate_inp.weight', x)]
                    bias = [0.0] * EXPERTS if omit == 'bias' else values(prefix + 'exp_probs_b.bias')
                    selected = sorted(range(EXPERTS), key=lambda i: (-(probs[i] + bias[i]), i))[:TOP_K]
                    selected_layers.append(selected)
                    denominator = max(sum(probs[i] for i in selected), 1.0 / 16384.0) if normalize else 1.0
                    update = [0.0] * EMBED
                    for expert in selected:
                        weight = probs[expert] / denominator * SCALE
                        update = [a + weight * b for a,b in zip(update, ffn(prefix, x, '_exps', expert))]
                    if omit != 'shared':
                        update = [a+b for a,b in zip(update, ffn(prefix, x, '_shexp'))]
                residual = [a+b for a,b in zip(residual, update)]
            hidden = rms(residual, values('output_norm.weight'))
            steps.append({'hidden': hidden, 'logits': mv('output.weight', hidden), 'selected': selected_layers})
        return {'steps': steps, 'keys': [[v for row in layer for v in row] for layer in keys],
                'values': [[v for row in layer for v in row] for layer in vals]}

    normalized = reference()
    sensitivity = {}
    for omission in ['gate', 'dense', 'bias', 'shared']:
        altered = reference(omit=omission)
        error = max(abs(a-b) for actual,wrong in zip(normalized['steps'],altered['steps']) for a,b in zip(actual['logits'],wrong['logits']))
        assert error > 1e-3, (omission, error)
        sensitivity[omission] = error
    golden = {'description': 'Independent float64 equations over untrained F32 weights',
              'prompt': PROMPT, 'gguf_sha256': hashlib.sha256(model).hexdigest(),
              'normalized': normalized, 'unnormalized': reference(normalize=False),
              'omission_max_logit_error': sensitivity}
    return bytes(model), (json.dumps(golden, indent=2, ensure_ascii=False) + '\n').encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    model, golden = build()
    reference_path = args.output.with_suffix('.reference.json')
    if args.check:
        assert args.output.read_bytes() == model, 'GGUF fixture differs from deterministic generator'
        assert reference_path.read_bytes() == golden, 'reference differs from deterministic generator'
        print('MiniCPM5 fixture and reference match the deterministic generator')
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(model)
        reference_path.write_bytes(golden)
        print(args.output, len(model), 'bytes')


if __name__ == '__main__':
    main()
