#!/usr/bin/env python3
"""Convert local Ai2 Olmicro base weights to Nextora's distinct olmicro.v1 GGUF.

No model code runs and no network request is made. F32/F16/BF16 payload bytes
are preserved; only names and singleton convolution dimensions change. This
schema is native Nextora, not a claim of llama.cpp/other-engine compatibility.
Reference: allenai/olmicro-275m-base@04437a6ce781aa9fbd3063f74d372cf7e1999c06.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile
from convert_dspark import (DTYPES, FORMATS, check, json_loads, string, positive_int,
                            positive_f32, read_safetensors, finite_payload)

REFERENCE_REVISION = '04437a6ce781aa9fbd3063f74d372cf7e1999c06'
SPLIT = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"


def validate_config(c):
    check(isinstance(c, dict) and c.get('architectures') == ['OlmicroForCausalLM']
          and c.get('model_type') == 'olmicro', 'expected OlmicroForCausalLM')
    check(c.get('hidden_act') == 'silu', 'Olmicro requires SwiGLU/silu')
    check(c.get('attention_bias') is False and c.get('attention_dropout') == 0,
          'attention bias/dropout unsupported')
    check(c.get('tie_word_embeddings') is False, 'released Olmicro has untied embeddings')
    check(c.get('rope_parameters') == {'rope_theta': None} and not c.get('rope_scaling'),
          'Olmicro has no positional encoding')
    check(c.get('bos_token_id') is None, 'Olmicro base tokenizer has no BOS')
    for k, limit in [('hidden_size', 65536), ('vocab_size', 2000000), ('intermediate_size', 1048576),
                     ('num_hidden_layers', 512), ('num_attention_heads', 65536),
                     ('num_key_value_heads', 65536), ('head_dim', 1024),
                     ('linear_num_key_heads', 65536), ('linear_num_value_heads', 65536),
                     ('linear_key_head_dim', 1024), ('linear_value_head_dim', 1024),
                     ('linear_conv_kernel_dim', 64), ('max_position_embeddings', 1048576)]:
        positive_int(c, k, limit)
    check(c['linear_conv_kernel_dim'] >= 2, 'convolution requires at least two taps')
    check(c['num_attention_heads'] % c['num_key_value_heads'] == 0 and
          c['linear_num_value_heads'] % c['linear_num_key_heads'] == 0, 'invalid grouped head geometry')
    for k in ['use_head_qk_norm', 'use_attention_gate', 'linear_allow_neg_eigval']:
        check(type(c.get(k)) is bool, 'missing/invalid config.' + k)
    for k in ['rms_norm_eps', 'embedding_norm_eps', 'embed_scale']:
        check(positive_f32(c.get(k)), 'invalid config.' + k)
    kinds = c.get('layer_types')
    check(isinstance(kinds, list) and len(kinds) == c['num_hidden_layers'] and
          set(kinds) == {'linear_attention', 'full_attention'}, 'explicit mixed layer types required')
    for k in ['eos_token_id', 'pad_token_id']:
        check(type(c.get(k)) is int and 0 <= c[k] < c['vocab_size'], 'invalid config.' + k)
    # Fail closed if a checkpoint declares an additional architecture feature.
    for k in ['mlp_bias', 'num_experts', 'num_local_experts', 'sliding_window', 'mtp_num_hidden_layers',
              'attn_logit_softcapping', 'final_logit_softcapping']:
        check(c.get(k) in (None, False, 0), 'unsupported config.' + k)
    return c


def tensor_spec(c):
    """HF name -> (HF shape, GGUF name, GGUF dimensions); no numerical conversion."""
    validate_config(c)
    n, v, ff, hd = (c[k] for k in ['hidden_size', 'vocab_size', 'intermediate_size', 'head_dim'])
    q, kv = c['num_attention_heads'] * hd, c['num_key_value_heads'] * hd
    nk, nv, dk, dv, kernel = (c[k] for k in ['linear_num_key_heads', 'linear_num_value_heads',
                                           'linear_key_head_dim', 'linear_value_head_dim', 'linear_conv_kernel_dim'])
    result = {}
    def add(hf, shape, name, dims=None):
        result[hf] = (shape, name, list(reversed(shape)) if dims is None else dims)
    add('model.embed_tokens.weight', [v, n], 'token_embd.weight')
    add('model.embed_norm.weight', [n], 'token_embd_norm.weight')
    add('model.norm.weight', [n], 'output_norm.weight')
    add('lm_head.weight', [v, n], 'output.weight')
    for i, kind in enumerate(c['layer_types']):
        p, b = f'model.layers.{i}.', f'blk.{i}.'
        for hf, gg in [('input_layernorm.weight', 'attn_norm.weight'),
                       ('post_attention_layernorm.weight', 'post_attention_norm.weight'),
                       ('ffn_layernorm.weight', 'ffn_norm.weight'),
                       ('post_feedforward_layernorm.weight', 'post_ffn_norm.weight')]:
            add(p + hf, [n], b + gg)
        for hf, shape, gg in [('gate_proj', [ff, n], 'ffn_gate'), ('up_proj', [ff, n], 'ffn_up'),
                              ('down_proj', [n, ff], 'ffn_down')]:
            add(p + 'mlp.' + hf + '.weight', shape, b + gg + '.weight')
        if kind == 'full_attention':
            for hf, shape, gg in [('q_proj', [q, n], 'attn_q'), ('k_proj', [kv, n], 'attn_k'),
                                  ('v_proj', [kv, n], 'attn_v'), ('o_proj', [n, q], 'attn_output')]:
                add(p + 'self_attn.' + hf + '.weight', shape, b + gg + '.weight')
            add(p + 'self_attn.q_norm.weight', [hd if c['use_head_qk_norm'] else q], b + 'attn_q_norm.weight')
            add(p + 'self_attn.k_norm.weight', [hd if c['use_head_qk_norm'] else kv], b + 'attn_k_norm.weight')
            if c['use_attention_gate']:
                add(p + 'self_attn.attn_gate.weight', [q, n], b + 'attn_gate.weight')
        else:
            for hf, shape, gg in [('q_proj', [nk * dk, n], 'ssm_q'), ('k_proj', [nk * dk, n], 'ssm_k'),
                                  ('v_proj', [nv * dv, n], 'ssm_v'), ('g_proj', [nv * dv, n], 'ssm_gate'),
                                  ('a_proj', [nv, n], 'ssm_alpha'), ('b_proj', [nv, n], 'ssm_beta'),
                                  ('o_proj', [n, nv * dv], 'ssm_out')]:
                add(p + 'linear_attn.' + hf + '.weight', shape, b + gg + '.weight')
            for proj, width in [('q', nk * dk), ('k', nk * dk), ('v', nv * dv)]:
                add(p + f'linear_attn.{proj}_conv1d.weight', [width, 1, kernel],
                    b + f'ssm_{proj}_conv1d.weight', [kernel, width])
            add(p + 'linear_attn.A_log', [nv], b + 'ssm_a_log')
            add(p + 'linear_attn.dt_bias', [nv], b + 'ssm_dt.bias')
            add(p + 'linear_attn.o_norm.weight', [dv], b + 'ssm_norm.weight')
    return result


def tokenizer_metadata(c, tok, settings):
    check(isinstance(tok, dict) and tok.get('normalizer') is None and
          tok.get('truncation') is None and tok.get('padding') is None, 'unexpected tokenizer processing')
    expected_pre = {'type': 'Sequence', 'pretokenizers': [
        {'type': 'Split', 'pattern': {'Regex': SPLIT}, 'behavior': 'Removed', 'invert': True},
        {'type': 'ByteLevel', 'add_prefix_space': False, 'trim_offsets': True, 'use_regex': False}]}
    check(tok.get('pre_tokenizer') == expected_pre, 'unrecognized Olmicro pre-tokenizer')
    check(tok.get('decoder', {}).get('type') == 'ByteLevel', 'byte-level decoder required')
    post = tok.get('post_processor')
    check(post is None or post == {'type': 'TemplateProcessing',
          'single': [{'Sequence': {'id': 'A', 'type_id': 0}}],
          'pair': [{'Sequence': {'id': 'A', 'type_id': 0}}, {'Sequence': {'id': 'B', 'type_id': 1}}],
          'special_tokens': {}}, 'tokenizer inserts unsupported tokens')
    check(settings.get('bos_token') is None and not settings.get('chat_template') and
          not settings.get('add_bos_token', False) and not settings.get('add_eos_token', False),
          'expected raw base-model tokenizer without chat/BOS/EOS insertion')
    model = tok.get('model', {})
    check(model.get('type') == 'BPE' and model.get('dropout') is None and model.get('unk_token') is None and
          not model.get('continuing_subword_prefix') and not model.get('end_of_word_suffix') and
          not model.get('fuse_unk') and not model.get('byte_fallback') and not model.get('ignore_merges'),
          'unrecognized byte BPE variant')
    vocab = model.get('vocab', {})
    check(isinstance(vocab, dict) and vocab and all(isinstance(k, str) and k and type(v) is int for k, v in vocab.items())
          and set(vocab.values()) == set(range(len(vocab))) and len(vocab) <= c['vocab_size'], 'invalid contiguous tokenizer vocabulary')
    tokens = [''] * c['vocab_size']
    types = [1] * len(vocab) + [5] * (c['vocab_size'] - len(vocab))
    for name, index in vocab.items(): tokens[index] = name
    for i in range(len(vocab), len(tokens)):
        tokens[i] = f'<|nextora_unused_{i}|>'
        check(tokens[i] not in vocab, 'unused placeholder collides with vocabulary')
    seen = set()
    for added in tok.get('added_tokens', []):
        index = added.get('id')
        check(type(index) is int and 0 <= index < len(vocab) and index not in seen and tokens[index] == added.get('content'),
              'invalid added-token identity')
        check(all(added.get(k) is False for k in ['single_word', 'lstrip', 'rstrip', 'normalized'])
              and type(added.get('special')) is bool, 'unsupported added-token behavior')
        seen.add(index); types[index] = 3 if added['special'] else 4
    check(types[c['eos_token_id']] == 3 and tokens[c['eos_token_id']] == settings.get('eos_token')
          and types[c['pad_token_id']] == 3 and tokens[c['pad_token_id']] == settings.get('pad_token'),
          'EOS/PAD config disagrees with tokenizer')
    merges = []
    for pair in model.get('merges', []):
        if isinstance(pair, str): pair = pair.split(' ')
        check(isinstance(pair, list) and len(pair) == 2 and all(isinstance(x, str) and x in vocab and ' ' not in x for x in pair)
              and ''.join(pair) in vocab, 'invalid byte BPE merge')
        merges.append(' '.join(pair))
    check(len(merges) == len(set(merges)), 'duplicate BPE merge')
    array = lambda kind, items: (9, [(kind, x) for x in items])
    return {'tokenizer.ggml.model': (8, 'gpt2'), 'tokenizer.ggml.pre': (8, 'olmicro'),
            'tokenizer.ggml.tokens': array(8, tokens), 'tokenizer.ggml.token_type': array(4, types),
            'tokenizer.ggml.merges': array(8, merges), 'tokenizer.ggml.eos_token_id': (4, c['eos_token_id']),
            'tokenizer.ggml.padding_token_id': (4, c['pad_token_id']), 'tokenizer.ggml.source_vocab_size': (4, len(vocab)),
            'tokenizer.ggml.add_bos_token': (7, False), 'tokenizer.ggml.add_eos_token': (7, False)}


def metadata(c, tokenizer, source_model='', source_revision='', checksums=None):
    m = dict(tokenizer)
    m.update({'general.architecture': (8, 'olmicro'), 'general.type': (8, 'model'),
              'general.name': (8, source_model or 'Olmicro base'), 'general.license': (8, 'apache-2.0'),
              'olmicro.schema_version': (4, 1), 'olmicro.positional_encoding': (8, 'none'),
              'olmicro.instruction_tuned': (7, False), 'olmicro.attention.causal': (7, True),
              'olmicro.layer_types': (9, [(8, x) for x in c['layer_types']]),
              'olmicro.source.model': (8, source_model), 'olmicro.source.revision': (8, source_revision)})
    for suffix, key in {'block_count': 'num_hidden_layers', 'context_length': 'max_position_embeddings',
                        'embedding_length': 'hidden_size', 'feed_forward_length': 'intermediate_size',
                        'attention.head_count': 'num_attention_heads', 'attention.head_count_kv': 'num_key_value_heads',
                        'attention.key_length': 'head_dim', 'attention.value_length': 'head_dim',
                        'ssm.group_count': 'linear_num_key_heads', 'ssm.time_step_rank': 'linear_num_value_heads',
                        'ssm.state_size': 'linear_key_head_dim', 'ssm.conv_kernel': 'linear_conv_kernel_dim'}.items():
        m['olmicro.' + suffix] = (4, c[key])
    m['olmicro.ssm.inner_size'] = (4, c['linear_num_value_heads'] * c['linear_value_head_dim'])
    for suffix, key in {'attention.layer_norm_rms_epsilon': 'rms_norm_eps',
                        'embedding_scale': 'embed_scale', 'embedding_norm_epsilon': 'embedding_norm_eps'}.items():
        m['olmicro.' + suffix] = (6, c[key])
    m['olmicro.ssm.norm_epsilon'] = (6, 1e-5)
    for suffix, key in {'attention.per_head_qk_norm': 'use_head_qk_norm', 'attention.output_gate': 'use_attention_gate',
                        'ssm.allow_negative_eigenvalues': 'linear_allow_neg_eigval'}.items():
        m['olmicro.' + suffix] = (7, c[key])
    for name, digest in (checksums or {}).items(): m['olmicro.source.' + name + '_sha256'] = (8, digest)
    return m


def header(meta, tensors, spec):
    def value_bytes(kind, value):
        if kind == 8: return string(value)
        if kind == 9:
            child = value[0][0] if value else 8
            check(all(k == child for k, _ in value), 'mixed GGUF array types')
            return struct.pack('<IQ', child, len(value)) + b''.join(value_bytes(k, v) for k, v in value)
        return struct.pack('<' + FORMATS[kind], value)
    entries = b''.join(string(k) + struct.pack('<I', t) + value_bytes(t, value) for k, (t, value) in sorted(meta.items()))
    descriptions, offset = bytearray(), 0
    for hf, record in tensors.items():
        _, name, dims = spec[hf]
        descriptions.extend(string(name) + struct.pack('<I', len(dims)) + b''.join(struct.pack('<Q', d) for d in dims)
                            + struct.pack('<IQ', DTYPES[record['dtype']][0], offset))
        size = math.prod(dims) * DTYPES[record['dtype']][1]
        offset += (size + 31) // 32 * 32
    result = b'GGUF' + struct.pack('<IQQ', 3, len(tensors), len(meta)) + entries + descriptions
    return result + bytes((-len(result)) % 32)


def convert(directory, output, source_model='', source_revision=''):
    directory, output = Path(directory).resolve(strict=True), Path(output)
    inputs = [directory / x for x in ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'model.safetensors']]
    check(not output.exists() and not output.is_symlink(), 'output already exists')
    check(output.resolve() not in inputs, 'output aliases an input')
    snapshots = [p.stat() for p in inputs]
    raw = []
    for path in inputs[:3]:
        with path.open('rb') as stream: raw.append(stream.read(32 * 1024 * 1024 + 1))
    check(all(len(x) <= 32 * 1024 * 1024 for x in raw), 'configuration/tokenizer exceeds size limit')
    c, tok, settings = [json_loads(x) for x in raw]
    validate_config(c); spec = tensor_spec(c)
    data_start, tensors = read_safetensors(inputs[3], {k: item[0] for k, item in spec.items()})
    tensors = dict(sorted(tensors.items(), key=lambda item: item[1]['data_offsets'][0]))
    checksums = {name: hashlib.sha256(data).hexdigest() for name, data in zip(['config', 'tokenizer', 'tokenizer_config'], raw)}
    meta = metadata(c, tokenizer_metadata(c, tok, settings), source_model, source_revision, checksums)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, prefix='.olmicro-', delete=False) as dest:
            temporary = Path(dest.name); dest.write(header(meta, tensors, spec))
            with inputs[3].open('rb') as source:
                for record in tensors.values():
                    start, end = record['data_offsets']; source.seek(data_start + start); remaining = end - start
                    while remaining:
                        block = source.read(min(remaining, 8 * 1024 * 1024))
                        check(block, 'weights changed during conversion'); finite_payload(block, record['dtype'])
                        dest.write(block); remaining -= len(block)
                    dest.write(bytes((-(end - start)) % 32))
            dest.flush(); os.fsync(dest.fileno())
        for path, before in zip(inputs, snapshots):
            after = path.stat()
            check((before.st_size, before.st_mtime_ns, before.st_ino) ==
                  (after.st_size, after.st_mtime_ns, after.st_ino), 'input changed during conversion')
        os.link(temporary, output)
    finally:
        if temporary is not None: temporary.unlink(missing_ok=True)
    return {'output': str(output), 'bytes': output.stat().st_size, 'tensors': len(tensors),
            'architecture': 'olmicro', 'schema_version': 1, 'weights_preserved': True,
            'instruction_tuned': False, 'native_backend': 'cpu', 'source_revision': source_revision}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--source-model', default='')
    p.add_argument('--source-revision', default='')
    args = p.parse_args()
    print(json.dumps(convert(args.model_dir, args.output, args.source_model, args.source_revision), indent=2))


if __name__ == '__main__': main()
