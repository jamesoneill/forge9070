#!/usr/bin/env python3
"""Stream a pinned public DSpark safetensors artifact into one checked GGUF.

Validation utility: no full source copy is kept. Only the exact immutable
Hugging Face URL in the checked manifest is accepted. All source bytes are
SHA256 verified before exclusive publication. No remote Python code executes.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile
import time
import urllib.request
import urllib.parse
from convert_dspark import (check, check_target, expected_tensors, finite_payload,
    gguf_header, json_loads, target_metadata, validate_config, validate_manifest)


def check_public_hf_url(url):
    parsed = urllib.parse.urlsplit(url)
    host = parsed.hostname or ''
    check(parsed.scheme == 'https' and parsed.username is None and parsed.password is None
        and parsed.port in (None, 443) and (host == 'huggingface.co'
        or host.endswith('.huggingface.co') or host.endswith('.hf.co')),
        'download redirects must remain on public HTTPS Hugging Face hosts')


class PublicHfRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, new_url):
        check_public_hf_url(new_url)
        return super().redirect_request(request, fp, code, message, headers, new_url)


def fetch(manifest_path, target_path, output, expected_sha256, maximum_bytes=3_000_000_000):
    manifest_path = Path(manifest_path)
    with manifest_path.open('rb') as stream:
        raw_manifest = stream.read(16*1024*1024 + 1)
    check(len(raw_manifest) <= 16*1024*1024, 'audit manifest exceeds 16MiB')
    source = json_loads(raw_manifest)
    revision, model = source['revision'], source['model']
    check(isinstance(model, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*', model),
        'source model must be a plain Hugging Face owner/repository name')
    check(len(revision) == 40 and all(c in '0123456789abcdef' for c in revision), 'source revision must be immutable SHA')
    url = 'https://huggingface.co/' + model + '/resolve/' + revision + '/model.safetensors'
    check(source['url'] == url and '..' not in model and model.count('/') == 1, 'unexpected source URL')
    check(len(expected_sha256) == 64 and all(c in '0123456789abcdef' for c in expected_sha256), 'expected SHA256 is required')
    config = validate_config(source['config'])
    expected = expected_tensors(config)
    size = source['safetensors_bytes']
    check(type(size) is int and type(maximum_bytes) is int and 0 < size <= maximum_bytes,
        'source exceeds explicit download byte limit')
    output = Path(output)
    sidecar = output.with_suffix('.download.json')
    check(not output.exists() and not output.is_symlink(), 'output already exists')
    check(not sidecar.exists() and not sidecar.is_symlink(), 'provenance sidecar already exists')
    output.parent.mkdir(parents=True, exist_ok=True)
    check(shutil.disk_usage(output.parent).free >= size + 256 * 1024 * 1024, 'insufficient disk reserve for one converted artifact')
    target_hash = check_target(config, target_metadata(target_path))
    started = time.monotonic()
    temporary = None
    source_hash, result_hash = hashlib.sha256(), hashlib.sha256()
    tensor_hashes = {}
    try:
        # A distinct download URL prevents a proxy from reusing an earlier
        # partial header response for a whole-file request.
        request = urllib.request.Request(url + '?download=true', headers={'Accept-Encoding': 'identity'})
        check_public_hf_url(request.full_url)
        opener = urllib.request.build_opener(PublicHfRedirects())
        with opener.open(request, timeout=60) as response:
            check(response.status == 200, 'expected complete HTTP200 response')
            declared = response.headers.get('Content-Length')
            check(declared is None or int(declared) == size, 'source HTTP length differs from pinned manifest')
            def read_exact(count):
                data = bytearray()
                while len(data) < count:
                    block = response.read(min(count-len(data), 8*1024*1024))
                    check(block, 'truncated source response')
                    data.extend(block)
                return bytes(data)
            prefix = read_exact(8)
            length, = struct.unpack('<Q', prefix)
            check(length == source['header_length'] and length <= 16*1024*1024, 'source header size changed')
            raw_header = read_exact(length)
            manifest = json_loads(raw_header)
            check(manifest == source['manifest'], 'source tensor manifest differs from pinned audit')
            tensors = validate_manifest(manifest, size-8-length, expected)
            tensors = dict(sorted(tensors.items(), key=lambda item: item[1]['data_offsets'][0]))
            header = gguf_header(config, tensors, target_hash, {
                'model': model, 'revision': revision, 'config_sha256': source['config_sha256'],
                'safetensors_sha256': expected_sha256,
            })
            source_hash.update(prefix + raw_header)
            transferred = 8 + length
            with tempfile.NamedTemporaryFile(dir=output.parent, prefix='.dspark-validation-', delete=False) as dest:
                temporary = Path(dest.name)
                def write(data):
                    dest.write(data)
                    result_hash.update(data)
                write(header)
                for name, record in tensors.items():
                    start, end = record['data_offsets']
                    check(transferred == 8+length+start, 'source interval order differs')
                    remaining = end-start
                    tensor_hash = hashlib.sha256()
                    while remaining:
                        block = read_exact(min(remaining, 8*1024*1024))
                        finite_payload(block, record['dtype'])
                        source_hash.update(block)
                        tensor_hash.update(block)
                        write(block)
                        remaining -= len(block)
                        transferred += len(block)
                    write(bytes((-(end-start)) % 32))
                    tensor_hashes[name] = tensor_hash.hexdigest()
                    print(json.dumps({'tensor': name, 'source_bytes': transferred, 'total_bytes': size}), flush=True)
                check(transferred == size and not response.read(1), 'source extent differs from pinned file')
                check(source_hash.hexdigest() == expected_sha256, 'complete safetensors SHA256 mismatch')
                dest.flush()
                os.fsync(dest.fileno())
        os.link(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    result = {'source_model': model, 'source_revision': revision,
        'source_url': url, 'source_bytes': size, 'source_sha256': source_hash.hexdigest(),
        'source_sha256_verified': True, 'gguf_bytes': output.stat().st_size,
        'gguf_sha256': result_hash.hexdigest(), 'tensor_count': len(tensor_hashes),
        'tensor_sha256': tensor_hashes, 'target_tokenizer_sha256': target_hash,
        'elapsed_seconds': time.monotonic()-started,
        'scope': 'complete pretrained draft weights; no target inference or numerical parity implied'}
    with sidecar.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(result, indent=2)+'\n')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--target-gguf', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--sha256', required=True)
    p.add_argument('--max-bytes', type=int, default=3_000_000_000)
    a = p.parse_args()
    print(json.dumps(fetch(a.manifest, a.target_gguf, a.output, a.sha256, a.max_bytes), indent=2))


if __name__ == '__main__':
    main()
