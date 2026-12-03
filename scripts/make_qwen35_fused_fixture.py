#!/usr/bin/env python3
"""Concatenate original synthetic Qwen35 projection rows without changing weights.

Layout contract: llama.cpp d4adfb478e8f217a971686ed37a8cedd7c9cc7dd,
conversion/qwen.py Qwen3_5TextModel._SHARED_INPUT_MERGES and
src/models/qwen35.cpp build_qkvz / build_linear_attn.
The unchanged independent goldens belong to the separate-projection fixtures.
No model download or execution of publisher code is involved.
"""
import argparse
from pathlib import Path
from make_qwen35_fixture import build as causal_fixture
from make_tdecision_fixture import build as decision_fixture, read_fixture, write_fixture


def pack(raw):
    metadata, tensors = read_fixture(raw)
    layers = metadata['qwen35.block_count'][1]
    for layer in range(layers):
        prefix = f'blk.{layer}.'
        if prefix + 'attn_qkv.weight' not in tensors:
            continue
        for combined, first, second in [
            ('attn_qkv_gate.weight', 'attn_qkv.weight', 'attn_gate.weight'),
            ('ssm_beta_alpha.weight', 'ssm_beta.weight', 'ssm_alpha.weight'),
        ]:
            ad, a = tensors.pop(prefix + first)
            bd, b = tensors.pop(prefix + second)
            assert len(ad) == len(bd) == 2 and ad[0] == bd[0]
            tensors[prefix + combined] = ([ad[0], ad[1] + bd[1]], a + b)
    return write_fixture(metadata, tensors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / 'tests/fixtures'
    for name, source in [('tiny-qwen35-fused.gguf', causal_fixture(False)[0]),
                         ('tiny-tdecision-fused.gguf', decision_fixture()[0])]:
        result = pack(source)
        path = root / name
        if args.check:
            assert path.read_bytes() == result, f'{name}: fixture differs'
        else:
            path.write_bytes(result)
        print(f'{name}: {len(result)} bytes; projection rows preserved')


if __name__ == '__main__':
    main()
