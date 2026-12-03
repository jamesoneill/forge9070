#!/usr/bin/env python3
"""Read only the pinned T-Decision-1-2B Q4_K_M header, with no tensor payload.

Explicit optional reproduction helper; requires network access. Uses the same
bounded reader as the DR-Tulu2 check, including mandatory HTTP 206, Content-Range,
16 MiB maximum, and an independently recorded exact header size and SHA256.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path


def fetch(output: Path) -> dict:
    root = Path(__file__).resolve().parent.parent
    pin = json.loads((root/'tests/fixtures/tdecision-header-source.json').read_text())
    spec = importlib.util.spec_from_file_location('bounded_header', root/'scripts/fetch-dr-tulu2-header.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.fetch(output, repository=pin['repo'], revision=pin['revision'],
                        filename=pin['filename'], file_bytes=pin['file_bytes'],
                        expected_header_bytes=pin['header_bytes'],
                        expected_header_sha256=pin['header_sha256'],
                        header_filename='tdecision-2b-q4-k-m.header')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    result = fetch(parser.parse_args().output)
    print(json.dumps({k:v for k,v in result.items() if k not in ('metadata','tensors')}, indent=2))
