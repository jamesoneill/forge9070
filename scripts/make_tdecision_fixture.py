#!/usr/bin/env python3
"""Eight-layer untrained T-Decision fixture and independent F64 scalar oracle.

Reuses only synthetic weights from make_qwen35_fixture; the two full attention
layers evaluate the entire question. The second half detects a causal-mask bug
that a single final attention layer cannot reveal. No downloaded model weights.
"""
import argparse
import io
import json
import math
import struct
from pathlib import Path
from make_qwen35_fixture import build as base_build
from make_tiny_fixture import aligned, string, u32, u64


def read_fixture(raw):
    stream = io.BytesIO(raw)
    def read(fmt):
        return struct.unpack('<' + fmt, stream.read(struct.calcsize('<' + fmt)))[0]
    def text():
        return stream.read(read('Q')).decode()
    def value(kind):
        if kind == 8:
            return text()
        if kind == 9:
            element, count = read('I'), read('Q')
            return element, [value(element) for _ in range(count)]
        return read({4: 'I', 6: 'f', 7: '?'}[kind])
    assert stream.read(4) == b'GGUF' and read('I') == 3
    tensors_count, metadata_count = read('Q'), read('Q')
    metadata = {}
    for _ in range(metadata_count):
        name, kind = text(), read('I')
        metadata[name] = (kind, value(kind))
    desc = []
    for _ in range(tensors_count):
        name = text()
        dims = [read('Q') for _ in range(read('I'))]
        assert read('I') == 0
        desc.append((name, dims, read('Q')))
    start = (stream.tell() + 31) // 32 * 32
    tensors = {}
    for name, dims, offset in desc:
        stream.seek(start + offset)
        tensors[name] = (dims, list(struct.unpack('<' + 'f' * math.prod(dims), stream.read(4 * math.prod(dims)))))
    return metadata, tensors


def write_fixture(metadata, tensors):
    def value(kind, item):
        if kind == 8:
            return string(item)
        if kind == 9:
            element, values = item
            return u32(element) + u64(len(values)) + b''.join(value(element, x) for x in values)
        return struct.pack('<' + {4: 'I', 6: 'f', 7: '?'}[kind], item)
    entries = b''.join(string(k) + u32(t) + value(t, v) for k, (t, v) in metadata.items())
    descriptors, payload = b'', b''
    for name, (dims, weights) in tensors.items():
        descriptors += string(name) + u32(len(dims)) + b''.join(u64(d) for d in dims) + u32(0) + u64(len(payload))
        payload += aligned(struct.pack('<' + 'f' * len(weights), *weights))
    return aligned(b'GGUF' + u32(3) + u64(len(tensors)) + u64(len(metadata)) + entries + descriptors) + payload


def build():
    metadata, weights = read_fixture(base_build(False)[0])
    metadata['qwen35.block_count'] = (4, 8)
    metadata['qwen35.context_length'] = (4, 1024)
    metadata['qwen35.attention.causal'] = (7, False)
    metadata['qwen35.attention.recurrent_layers'] = (9, (7, [i % 4 != 3 for i in range(8)]))
    metadata['general.name'] = (8, 'Nextora synthetic bidirectional decision oracle')
    metadata['tokenizer.chat_template'] = (8,
        "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}{% endfor %}{{ '<|im_start|>assistant\n' }}")
    for name, (dims, values) in list(weights.items()):
        if name.startswith('blk.'):
            _, layer, rest = name.split('.', 2)
            weights[f'blk.{int(layer) + 4}.{rest}'] = (dims, list(values))
    n, heads, kv, hd, nk, nv, dk, dv, kernel = 8, 2, 1, 8, 2, 4, 2, 2, 4
    prompt = [3, 8, 19, 77]
    def v(name):
        return weights[name][1]
    def mv(name, x):
        dims, values = weights[name]
        return [sum(values[r*dims[0]+j] * x[j] for j in range(dims[0])) for r in range(dims[1])]
    def rms(x, scale):
        inv = 1 / math.sqrt(sum(a*a for a in x) / len(x) + 1e-6)
        return [a * inv * b for a, b in zip(x, scale)]
    def sig(x):
        return 1 / (1 + math.exp(-x))
    def silu(x):
        return x * sig(x)
    def rope(x, position):
        output = list(x)
        for offset in range(0, len(x), hd):
            a, b = x[offset:offset+2]
            output[offset] = a * math.cos(position) - b * math.sin(position)
            output[offset+1] = b * math.cos(position) + a * math.sin(position)
        return output
    rows = [v('token_embd.weight')[token*n:(token+1)*n] for token in prompt]
    for layer in range(8):
        p = f'blk.{layer}.'
        xs = [rms(row, v(p+'attn_norm.weight')) for row in rows]
        updates = []
        if layer % 4 == 3:
            allqg, keys, vals, queries = [], [], [], []
            for pos, x in enumerate(xs):
                qg = mv(p+'attn_q.weight', x)
                q = sum((rms(qg[2*h*hd:2*h*hd+hd], v(p+'attn_q_norm.weight')) for h in range(heads)), [])
                k = rms(mv(p+'attn_k.weight', x), v(p+'attn_k_norm.weight'))
                allqg.append(qg)
                queries.append(rope(q, pos))
                keys.append(rope(k, pos))
                vals.append(mv(p+'attn_v.weight', x))
            for pos, q in enumerate(queries):
                attention = []
                for h in range(heads):
                    scores = [sum(q[h*hd+j] * key[j] for j in range(hd)) / math.sqrt(hd) for key in keys]
                    exp = [math.exp(s-max(scores)) for s in scores]
                    probabilities = [e/sum(exp) for e in exp]
                    attention += [sum(prob*value[j] for prob, value in zip(probabilities, vals)) * sig(allqg[pos][2*h*hd+hd+j]) for j in range(hd)]
                updates.append(mv(p+'attn_output.weight', attention))
        else:
            channels = 2*nk*dk + nv*dv
            conv_state, matrix = [0.]*(channels*(kernel-1)), [0.]*(nv*dk*dv)
            for x in xs:
                qkv = mv(p+'attn_qkv.weight', x)
                z, beta, alpha = [mv(p+name, x) for name in ['attn_gate.weight','ssm_beta.weight','ssm_alpha.weight']]
                conv = v(p+'ssm_conv1d.weight')
                active = [silu(sum(conv_state[tap*channels+c]*conv[c*kernel+tap] for tap in range(kernel-1)) + qkv[c]*conv[c*kernel+kernel-1]) for c in range(channels)]
                conv_state = conv_state[channels:] + qkv
                q, k, vals = active[:nk*dk], active[nk*dk:2*nk*dk], active[2*nk*dk:]
                for vector in [q, k]:
                    for h in range(nk):
                        norm = math.sqrt(sum(t*t for t in vector[h*dk:(h+1)*dk]) + 1e-6)
                        vector[h*dk:(h+1)*dk] = [t/norm for t in vector[h*dk:(h+1)*dk]]
                output = []
                for h in range(nv):
                    kh = h % nk
                    decay = math.exp(v(p+'ssm_a')[h] * math.log1p(math.exp(alpha[h] + v(p+'ssm_dt.bias')[h])))
                    y = []
                    for j in range(dv):
                        offset = (h*dv+j)*dk
                        old = [s*decay for s in matrix[offset:offset+dk]]
                        error = (vals[h*dv+j] - sum(old[i]*k[kh*dk+i] for i in range(dk))) * sig(beta[h])
                        new = [old[i] + error*k[kh*dk+i] for i in range(dk)]
                        matrix[offset:offset+dk] = new
                        y.append(sum(new[i]*q[kh*dk+i] for i in range(dk)) / math.sqrt(dk))
                    normed = rms(y, v(p+'ssm_norm.weight'))
                    output += [normed[j] * silu(z[h*dv+j]) for j in range(dv)]
                updates.append(mv(p+'ssm_out.weight', output))
        for index, (row, update) in enumerate(zip(rows, updates)):
            residual = [a+b for a, b in zip(row, update)]
            x = rms(residual, v(p+'post_attention_norm.weight'))
            gate, up = mv(p+'ffn_gate.weight', x), mv(p+'ffn_up.weight', x)
            update = mv(p+'ffn_down.weight', [silu(a)*b for a, b in zip(gate, up)])
            rows[index] = [a+b for a, b in zip(residual, update)]
    hidden = rms(rows[-1], v('output_norm.weight'))
    return write_fixture(metadata, weights), {'prompt': prompt, 'hidden': hidden, 'logits': mv('output.weight', hidden), 'oracle': 'independent F64 full-question scalar equations; untrained synthetic weights'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    raw, reference = build()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(raw)
    args.output.with_suffix('.reference.json').write_text(json.dumps(reference, indent=2) + '\n')


if __name__ == '__main__':
    main()
