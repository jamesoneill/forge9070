#!/usr/bin/env python3
"""Prepare raw-tokenizer parity cases from an original published tokenizer.json.

Requires tokenizers==0.23.1. No checkpoint/model code executes. Every vocabulary
ID contributes its decoded spelling, followed by deterministic multilingual and
boundary/fuzz inputs. Raw encoding explicitly disables automatic BOS/EOS.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import random
import struct
import tokenizers
from convert_dspark import FORMATS, string, target_metadata, tokenizer_digest


def encode_metadata(kind, value):
    if kind == 8:
        return string(value)
    if kind == 9:
        child = value[0][0] if value else 8
        assert all(k == child for k, _ in value)
        return struct.pack('<IQ', child, len(value)) + b''.join(
            encode_metadata(k, v) for k, v in value)
    return struct.pack('<' + FORMATS[kind], value)


def metadata_only_gguf(header_path, output):
    """Copy the published tokenizer metadata exactly, with zero weight tensors."""
    source = target_metadata(header_path)
    selected = {key: value for key, value in source.items() if key.startswith('tokenizer.')}
    selected['general.name'] = (8, 'Published tokenizer metadata only; no model weights')
    raw = b'GGUF' + struct.pack('<IQQ', 3, 0, len(selected))
    for key, (kind, value) in selected.items():
        raw += string(key) + struct.pack('<I', kind) + encode_metadata(kind, value)
    raw += bytes(-len(raw) % 32)
    output.write_bytes(raw)
    assert tokenizer_digest(source) == tokenizer_digest(target_metadata(output))
    return {'gguf_source_header_sha256': hashlib.sha256(Path(header_path).read_bytes()).hexdigest(),
        'metadata_only_gguf_sha256': hashlib.sha256(raw).hexdigest(),
        'gguf_source_pre_tokenizer': source['tokenizer.ggml.pre'][1],
        'metadata_tensor_count': 0}


def prepare(path, output, model, revision, gguf_header=None):
    path, output = Path(path), Path(output)
    raw = path.read_bytes()
    spec = json.loads(raw)
    tokenizer = tokenizers.Tokenizer.from_file(str(path))
    vocabulary = tokenizer.get_vocab(with_added_tokens=True)
    texts = set(tokenizer.decode([i], skip_special_tokens=False) for i in vocabulary.values())
    texts.update(['', 'hello world', "I'm you'll we'd shouldn't", ' 1234567890\n',
        '\t١٢٣٤٥٦٧ １２３４５６７ १२३४५६७\n', 'cafe\u0301 café', '日本語 中文 한국어 😀',
        "we'ſee a'ſfoo I'Kfoo", 'a\r\n\r\n b\t  c', '\0\x01\x7f',
        '<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n',
        '<think>reason</think><tool_call>{"x":12345}</tool_call>',
        'def f(x):\n    return x**2  # café\n', '\\n != \n', 'e\u0301\u0338'])
    alphabet = list("aAzZ09 \n\r\t'\".,_<>/=-+\\") + list('éßſİı你好日本語١٢٣１２３') + ['\u0301','😀','\0']
    rng = random.Random(20261201)
    for _ in range(4096):
        texts.add(''.join(rng.choice(alphabet) for _ in range(rng.randrange(1,48))))
    output.mkdir(parents=True, exist_ok=True)
    cases_path = output/'tokenizer-cases.jsonl'
    with cases_path.open('w', encoding='utf-8') as dest:
        for text in sorted(texts):
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            dest.write(json.dumps({'text': text, 'ids': ids,
                'decoded': tokenizer.decode(ids, skip_special_tokens=False)}, ensure_ascii=False)+'\n')
    metadata = {'source_model': model, 'source_revision': revision,
        'tokenizer_json_sha256': hashlib.sha256(raw).hexdigest(),
        'reference_implementation': 'Hugging Face tokenizers from original published JSON',
        'reference_version': tokenizers.__version__, 'add_special_tokens': False,
        'vocabulary_entries': len(vocabulary), 'base_vocabulary_entries': len(spec['model']['vocab']),
        'added_tokens': len(spec['added_tokens']), 'cases': len(texts),
        'cases_sha256': hashlib.sha256(cases_path.read_bytes()).hexdigest(),
        'scope': 'published tokenizer configuration and native GGUF reconstruction; no model-weight inference'}
    if gguf_header is not None:
        metadata.update(metadata_only_gguf(gguf_header, output/'tokenizer-only.gguf'))
    (output/'tokenizer-reference.json').write_text(json.dumps(metadata,indent=2)+'\n')
    return metadata


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tokenizer-json',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--source-model',required=True)
    p.add_argument('--source-revision',required=True)
    p.add_argument('--gguf-header',type=Path,
        help='optional published header prefix; writes a zero-tensor tokenizer-only GGUF')
    a=p.parse_args()
    print(json.dumps(prepare(a.tokenizer_json,a.output,a.source_model,a.source_revision,a.gguf_header),indent=2))
