#!/usr/bin/env python3
"""Read only the pinned DR-Tulu2 Q6_K GGUF header; never download tensor payloads.

Optional reproduction helper. Requires an explicit invocation and network access.
The strict runtime validator is a separate ignored Rust test consuming its manifest.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import struct
import urllib.request

REPOSITORY = 'bartowski/allenai_DR-Tulu2-4B-GGUF'
REVISION = '71847f39f71b2c9efa2eb76676c599f008e8fd22'
FILENAME = 'allenai_DR-Tulu2-4B-Q6_K.gguf'
FILE_BYTES = 3689876672
EXPECTED_HEADER_BYTES = 10966208
EXPECTED_HEADER_SHA256 = '8a4b75d7a6bb58c205d19e25074ed1159bf7d5c7999f04de76193cb4a7cf882f'
MAX_HEADER = 16 * 1024 * 1024
FORMATS = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}


def fetch(output: Path, *, repository=REPOSITORY, revision=REVISION,
          filename=FILENAME, file_bytes=FILE_BYTES,
          expected_header_bytes=EXPECTED_HEADER_BYTES,
          expected_header_sha256=EXPECTED_HEADER_SHA256,
          header_filename='dr-tulu2-q6-k.header') -> dict:
    """Fetch one caller-pinned header with mandatory size and digest checks."""
    url = f'https://huggingface.co/{repository}/resolve/{revision}/{filename}'
    request = urllib.request.Request(url, headers={'Range': f'bytes=0-{MAX_HEADER-1}', 'Accept-Encoding':'identity'})
    raw = bytearray()
    with urllib.request.urlopen(request, timeout=30) as response:
        if response.status != 206 or response.headers.get('Content-Range') != f'bytes 0-{MAX_HEADER-1}/{file_bytes}':
            raise ValueError('server did not honor the bounded pinned header range')
        def read(size):
            if not 0 <= size <= MAX_HEADER-len(raw):
                raise ValueError('GGUF header exceeds the 16 MiB metadata cap')
            value = response.read(size)
            if len(value) != size:
                raise ValueError('truncated GGUF header')
            raw.extend(value)
            return value
        def number(fmt):
            return struct.unpack('<'+fmt,read(struct.calcsize('<'+fmt)))[0]
        def text():
            return read(number('Q')).decode('utf-8')
        def value(kind,depth=0):
            if depth > 8:
                raise ValueError('metadata nesting too deep')
            if kind == 8:
                return text()
            if kind == 9:
                child,count = number('I'),number('Q')
                if count > 2_000_000:
                    raise ValueError('too many array entries')
                for _ in range(count):
                    value(child,depth+1)
                return None
            return number(FORMATS[kind])
        if read(4) != b'GGUF' or number('I') != 3:
            raise ValueError('expected GGUF v3')
        tensors,metadata = number('Q'),number('Q')
        if tensors > 200_000 or metadata > 200_000:
            raise ValueError('unbounded GGUF entries')
        selected = {}
        alignment = 32
        for _ in range(metadata):
            key,kind = text(),number('I')
            item = value(kind)
            if key == 'general.alignment': alignment = item
            if not key.startswith('tokenizer.') and item is not None:
                selected[key] = item
            if key == 'tokenizer.chat_template':
                selected['chat_template_sha256'] = hashlib.sha256(item.encode()).hexdigest()
        shapes = []
        for _ in range(tensors):
            name,dims = text(),number('I')
            if not 1 <= dims <= 4:
                raise ValueError('invalid tensor dimension count')
            shape = [number('Q') for _ in range(dims)]
            shapes.append({'name':name,'shape':shape,'type':number('I'),'offset':number('Q')})
        if not isinstance(alignment,int) or alignment <= 0 or alignment > 1024*1024:
            raise ValueError('invalid GGUF alignment')
        read(-len(raw) % alignment)
        # Closing here is essential: the next byte is tensor payload, not metadata.
    if len(raw) != expected_header_bytes or hashlib.sha256(raw).hexdigest() != expected_header_sha256:
        raise ValueError('header bytes do not match the pinned verification record')
    output.mkdir(parents=True,exist_ok=True)
    header = output/header_filename
    header.write_bytes(raw)
    result = {'repo':repository,'revision':revision,'url':url,'filename':filename,
              'file_bytes':file_bytes,'header_path':str(header.resolve()),'header_bytes':len(raw),
              'header_sha256':hashlib.sha256(raw).hexdigest(),'metadata':selected,'tensors':shapes,
              'scope':'Header bytes only; no tensor payload, full-file integrity, numerical or performance validation.'}
    (output/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=fetch(args.output)
    print(json.dumps({k:v for k,v in result.items() if k!='tensors'},indent=2))
