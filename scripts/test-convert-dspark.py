#!/usr/bin/env python3
"""Offline tests for the bounded, byte-preserving native DSpark converter."""
from __future__ import annotations
import copy
import contextlib
import hashlib
import io
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock
import convert_dspark as converter
import fetch_dspark_validation as fetcher
from make_dspark_fixture import CONFIG, make_target, make_tensors

ROOT = Path(__file__).resolve().parents[1]


def encode_values(dtype, values):
    if dtype == 'BF16':
        words = [struct.unpack('<I', struct.pack('<f', value))[0] for value in values]
        return b''.join(struct.pack('<H', ((word + 0x7fff + ((word >> 16) & 1)) >> 16) & 0xffff) for word in words)
    return struct.pack('<' + ('f' if dtype == 'F32' else 'e') * len(values), *values)


def safe_file(tensors, dtypes=None):
    manifest, payload = {'__metadata__': {'format': 'pt'}}, bytearray()
    for index, (name, (shape, values)) in enumerate(tensors.items()):
        dtype = dtypes[index % len(dtypes)] if dtypes else 'F32'
        raw = encode_values(dtype, values)
        manifest[name] = {'dtype': dtype, 'shape': shape, 'data_offsets': [len(payload), len(payload) + len(raw)]}
        payload.extend(raw)
    return manifest, bytes(payload)


def write_safetensors(path, manifest, payload):
    raw = json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()
    raw += b' ' * ((-len(raw)) % 8)
    path.write_bytes(struct.pack('<Q', len(raw)) + raw + payload)


def read_converted(path):
    data = path.read_bytes()
    stream = io.BytesIO(data)
    reader = converter.GgufReader(stream)
    assert reader.read(4) == b'GGUF' and reader.integer('I') == 3
    tensors, count = reader.integer('Q'), reader.integer('Q')
    metadata, descriptors = {}, {}
    for _ in range(count):
        name, kind = reader.text(), reader.integer('I')
        metadata[name] = (kind, reader.value(kind))
    for _ in range(tensors):
        name, dimensions = reader.text(), reader.integer('I')
        shape = [reader.integer('Q') for _ in range(dimensions)]
        dtype, offset = reader.integer('I'), reader.integer('Q')
        descriptors[name] = (shape, dtype, offset)
    start = (stream.tell() + 31) // 32 * 32
    payloads = {}
    for name, (shape, dtype, offset) in descriptors.items():
        size = math.prod(shape) * (4 if dtype == 0 else 2)
        payloads[name] = data[start + offset:start + offset + size]
    return metadata, descriptors, payloads


class ConverterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='nextora-dspark-test-')
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        self.config = self.directory / 'config.json'
        self.weights = self.directory / 'model.safetensors'
        self.target = self.directory / 'target.gguf'
        self.output = self.directory / 'draft.gguf'
        self.config.write_text(json.dumps(CONFIG))
        self.target.write_bytes(make_target()[0])
        self.tensors = make_tensors()
        self.manifest, self.payload = safe_file(self.tensors)
        write_safetensors(self.weights, self.manifest, self.payload)

    def convert(self):
        return converter.convert(self.config, self.weights, self.target, self.output,
                                 'synthetic-test', 'test-revision')

    def test_f32_roundtrip_preserves_every_tensor_and_inputs(self):
        before = {p: hashlib.sha256(p.read_bytes()).digest() for p in [self.config, self.weights, self.target]}
        report = self.convert()
        metadata, descriptors, payloads = read_converted(self.output)
        self.assertEqual(report['tensor_count'], len(self.tensors))
        self.assertEqual(report['schema'], 'nextora_dspark.v1')
        self.assertTrue(report['weights_preserved'])
        self.assertFalse(report['pretrained_quality_verified'])
        self.assertEqual(json.loads(metadata['nextora_dspark.config_json'][1]), CONFIG)
        self.assertEqual(metadata['nextora_dspark.source.config_sha256'][1], before[self.config].hex())
        self.assertEqual(report['target_tokenizer_sha256'], '4fe45736abbc5a8c338166b2e8d09f4f95c52ec6747a9daff36eb5995c67b51c')
        for name, record in self.manifest.items():
            if name == '__metadata__':
                continue
            start, end = record['data_offsets']
            shape, dtype, offset = descriptors[name]
            self.assertEqual(shape, list(reversed(record['shape'])))
            self.assertEqual(dtype, 0)
            self.assertEqual(offset % 32, 0)
            self.assertEqual(payloads[name], self.payload[start:end])
        for path, digest in before.items():
            self.assertEqual(hashlib.sha256(path.read_bytes()).digest(), digest)

    def test_mixed_f32_f16_bf16_payloads_are_copied_without_rounding(self):
        manifest, payload = safe_file(self.tensors, ['F32', 'F16', 'BF16'])
        write_safetensors(self.weights, manifest, payload)
        self.convert()
        _, descriptors, payloads = read_converted(self.output)
        for name, record in manifest.items():
            if name == '__metadata__':
                continue
            start, end = record['data_offsets']
            self.assertEqual(descriptors[name][1], converter.DTYPES[record['dtype']][0])
            self.assertEqual(payloads[name], payload[start:end])

    def test_public_pinned_checkpoint_header_matches_supported_schema(self):
        source = json.loads((ROOT / 'tests/fixtures/dspark-qwen3-4b.manifest.json').read_bytes())
        tensors = converter.validate_manifest(source['manifest'],
            source['safetensors_bytes'] - source['header_length'] - 8, converter.expected_tensors(source['config']))
        self.assertEqual(source['revision'], '3457dff1417cb84927f6098a5fcb7cee85c934b7')
        self.assertEqual(len(tensors), 64)
        self.assertEqual(source['safetensors_bytes'], 2786273970)
        self.assertEqual({record['dtype'] for record in tensors.values()}, {'BF16'})

    def test_unsupported_configurations_fail_before_output_creation(self):
        variants = {
            'architecture': {'architectures': ['Qwen3ForCausalLM']},
            'gated Markov': {'markov_head_type': 'gated'},
            'attention bias': {'attention_bias': True},
            'dropout': {'attention_dropout': 0.1},
            'MLP bias': {'mlp_bias': True},
            'tied output': {'tie_word_embeddings': True},
            'activation': {'hidden_act': 'gelu'},
            'sliding': {'layer_types': ['sliding_attention'] * 2},
            'sliding window': {'sliding_window': 128},
            'boolean sliding window': {'sliding_window': False},
            'scaled rope': {'rope_scaling': {'rope_type': 'yarn', 'factor': 4}},
            'partial rope': {'rope_parameters': {'rope_type': 'default', 'rope_theta': 10000, 'partial_rotary_factor': 0.5}},
            'last tap': {'target_layer_ids': [1]}, 'embedding tap': {'target_layer_ids': [-1]},
            'duplicate tap': {'target_layer_ids': [0, 0]}, 'no tap': {'target_layer_ids': []},
            'bad heads': {'num_attention_heads': 3, 'num_key_value_heads': 2}, 'odd head': {'head_dim': 7},
            'zero epsilon': {'rms_norm_eps': 0}, 'underflow epsilon': {'rms_norm_eps': 1e-100},
            'overflow theta': {'rope_parameters': {'rope_type': 'default', 'rope_theta': 1e100}},
            'negative theta': {'rope_parameters': {'rope_type': 'default', 'rope_theta': -1}},
            'bad token': {'mask_token_id': 261}, 'boolean size': {'hidden_size': True},
            'huge block': {'block_size': 33}, 'huge block output': {'block_size': 32, 'vocab_size': 2000000},
            'confidence type': {'enable_confidence_head': 1},
        }
        for label, update in variants.items():
            with self.subTest(label=label):
                self.config.write_text(json.dumps(dict(CONFIG, **update)))
                with self.assertRaises(ValueError):
                    self.convert()
                self.assertFalse(self.output.exists())

    def test_target_geometry_and_tokenizer_identity_are_checked(self):
        metadata = converter.target_metadata(self.target)
        original = converter.check_target(CONFIG, metadata)
        variants = {
            'architecture': ('general.architecture', (8, 'qwen3moe')),
            'width': ('qwen3.embedding_length', (4, 64)),
            'depth': ('qwen3.block_count', (4, 1)),
            'vocabulary': ('tokenizer.ggml.tokens', (9, metadata['tokenizer.ggml.tokens'][1][:-1])),
            'vocabulary type': ('tokenizer.ggml.tokens', (8, 'wrong')),
        }
        for label, (key, value) in variants.items():
            with self.subTest(label=label):
                with self.assertRaises(ValueError):
                    converter.check_target(CONFIG, dict(metadata, **{key: value}))
        reordered = dict(reversed(list(metadata.items())))
        reordered['general.name'] = (8, 'a harmless different display name')
        self.assertEqual(converter.tokenizer_digest(reordered), original)
        self.assertNotEqual(converter.tokenizer_digest(dict(metadata, **{'tokenizer.ggml.eos_token_id': (10, 256)})), original)
        changed_tokens = copy.deepcopy(metadata)
        changed_tokens['tokenizer.ggml.tokens'][1][65] = (8, 'different token')
        self.assertNotEqual(converter.tokenizer_digest(changed_tokens), original)

    def test_malformed_tensor_manifests_are_rejected(self):
        name = 'layers.0.self_attn.q_proj.weight'
        variants = {}
        missing = copy.deepcopy(self.manifest)
        del missing[name]
        variants['missing'] = missing
        extra = copy.deepcopy(self.manifest)
        extra['extra.weight'] = copy.deepcopy(extra[name])
        variants['unexpected'] = extra
        for label, field, value in [
            ('transposed shape', 'shape', [32, 16]), ('dtype', 'dtype', 'I8'),
            ('offset overlap', 'data_offsets', [0, 2048]),
            ('oversize', 'data_offsets', [0, len(self.payload) + 1]),
            ('boolean offset', 'data_offsets', [False, 2048]), ('dtype container', 'dtype', ['F32']),
        ]:
            altered = copy.deepcopy(self.manifest)
            altered[name][field] = value
            variants[label] = altered
        for label, manifest in variants.items():
            with self.subTest(label=label):
                write_safetensors(self.weights, manifest, self.payload)
                with self.assertRaises(ValueError):
                    self.convert()
                self.assertFalse(self.output.exists())

    def test_truncated_or_trailing_payloads_are_rejected(self):
        for payload in [self.payload[:-1], self.payload + b'\0']:
            write_safetensors(self.weights, self.manifest, payload)
            with self.assertRaises(ValueError):
                self.convert()
            self.assertFalse(self.output.exists())
        self.weights.write_bytes(struct.pack('<Q', 2 ** 40))
        with self.assertRaisesRegex(ValueError, 'header length'):
            self.convert()

    def test_duplicate_json_keys_are_not_silently_overwritten(self):
        self.config.write_text(json.dumps(CONFIG)[:-1] + ',"hidden_size":32}')
        with self.assertRaisesRegex(ValueError, 'duplicate JSON key'):
            self.convert()
        self.assertFalse(self.output.exists())

    def test_enabled_confidence_requires_an_explicit_markov_input_contract(self):
        config = dict(CONFIG)
        del config['confidence_head_with_markov']
        with self.assertRaisesRegex(ValueError, 'requires explicit'):
            converter.validate_config(config)
        config['enable_confidence_head'] = False
        converter.validate_config(config)

    def test_source_configuration_read_is_bounded(self):
        self.config.write_bytes(b' ' * (1024 * 1024) + json.dumps(CONFIG).encode())
        with self.assertRaisesRegex(ValueError, 'config exceeds 1 MiB'):
            self.convert()
        self.assertFalse(self.output.exists())

    def test_nonfinite_weight_failure_removes_partial_output(self):
        for dtype, values in [
            ('F32', [0x7f800000, 0xff800000, 0x7fc00000]),
            ('F16', [0x7c00, 0xfc00, 0x7e00]), ('BF16', [0x7f80, 0xff80, 0x7fc0]),
        ]:
            fmt = '<I' if dtype == 'F32' else '<H'
            width = converter.DTYPES[dtype][1]
            for value in values:
                with self.subTest(dtype=dtype, bits=hex(value)):
                    with self.assertRaisesRegex(ValueError, 'non-finite'):
                        converter.finite_payload(bytes(width) + struct.pack(fmt, value) + bytes(width), dtype)
            manifest, payload = safe_file(self.tensors, [dtype])
            payload = struct.pack(fmt, values[0]) + payload[width:]
            write_safetensors(self.weights, manifest, payload)
            with self.assertRaisesRegex(ValueError, 'non-finite'):
                self.convert()
            self.assertFalse(self.output.exists())
            self.assertFalse(list(self.directory.glob('.dspark-*')))
        for dtype, finite in [('F32', [0, 1, 0x7f7fffff, 0xff7fffff]),
                               ('F16', [0, 1, 0x7bff, 0xfbff]), ('BF16', [0, 1, 0x7f7f, 0xff7f])]:
            fmt = '<I' if dtype == 'F32' else '<H'
            converter.finite_payload(b''.join(struct.pack(fmt, v) for v in finite), dtype)

    def test_existing_output_and_input_paths_cannot_be_overwritten(self):
        self.output.write_bytes(b'preserve this file')
        with self.assertRaisesRegex(ValueError, 'already exists'):
            self.convert()
        self.assertEqual(self.output.read_bytes(), b'preserve this file')
        digest = hashlib.sha256(self.weights.read_bytes()).digest()
        with self.assertRaises(ValueError):
            converter.convert(self.config, self.weights, self.target, self.weights)
        self.assertEqual(hashlib.sha256(self.weights.read_bytes()).digest(), digest)


class DownloadTests(unittest.TestCase):
    def setUp(self):
        ConverterTests.setUp(self)
        self.raw = self.weights.read_bytes()
        self.digest = hashlib.sha256(self.raw).hexdigest()
        self.audit = self.directory / 'audit.json'
        self.source = {'model': 'fixture/draft', 'revision': '0' * 40,
            'url': 'https://huggingface.co/fixture/draft/resolve/' + '0' * 40 + '/model.safetensors',
            'config': CONFIG, 'config_sha256': hashlib.sha256(self.config.read_bytes()).hexdigest(),
            'safetensors_bytes': len(self.raw), 'header_length': struct.unpack_from('<Q', self.raw)[0],
            'manifest': self.manifest}
        self.audit.write_text(json.dumps(self.source))

    def run_fetch(self, raw=None, digest=None):
        response = io.BytesIO(self.raw if raw is None else raw)
        response.status = 200
        response.headers = {'Content-Length': str(len(self.raw))}
        opener = mock.Mock()
        opener.open.return_value = response
        with mock.patch.object(fetcher.urllib.request, 'build_opener', return_value=opener), \
                contextlib.redirect_stdout(io.StringIO()):
            return fetcher.fetch(self.audit, self.target, self.output, digest or self.digest)

    def test_streamed_download_preserves_every_tensor_and_whole_source_hash(self):
        report = self.run_fetch()
        _, descriptors, payloads = read_converted(self.output)
        self.assertTrue(report['source_sha256_verified'])
        self.assertEqual(report['source_sha256'], self.digest)
        self.assertEqual(report['gguf_sha256'], hashlib.sha256(self.output.read_bytes()).hexdigest())
        self.assertEqual(json.loads(self.output.with_suffix('.download.json').read_text()), report)
        for name, record in self.manifest.items():
            if name != '__metadata__':
                start, end = record['data_offsets']
                self.assertEqual(payloads[name], self.payload[start:end])
                self.assertEqual(report['tensor_sha256'][name], hashlib.sha256(self.payload[start:end]).hexdigest())

    def test_truncated_or_changed_download_never_publishes_partial_model(self):
        for raw, digest in [(self.raw[:-1], self.digest), (self.raw, '0' * 64)]:
            with self.assertRaises(ValueError):
                self.run_fetch(raw=raw, digest=digest)
            self.assertFalse(self.output.exists())
            self.assertFalse(self.output.with_suffix('.download.json').exists())
            self.assertFalse(list(self.directory.glob('.dspark-validation-*')))

    def test_download_cannot_overwrite_existing_or_symlinked_provenance(self):
        sidecar = self.output.with_suffix('.download.json')
        sidecar.write_text('preserve existing provenance')
        with self.assertRaisesRegex(ValueError, 'sidecar already exists'):
            self.run_fetch()
        self.assertEqual(sidecar.read_text(), 'preserve existing provenance')
        sidecar.unlink()
        sentinel = self.directory / 'sentinel'
        sentinel.write_bytes(b'unchanged')
        try:
            sidecar.symlink_to(sentinel)
        except (OSError, NotImplementedError):
            return  # Windows may not grant symlink creation to this test account.
        with self.assertRaisesRegex(ValueError, 'sidecar already exists'):
            self.run_fetch()
        self.assertEqual(sentinel.read_bytes(), b'unchanged')

    def test_unpinned_urls_and_private_redirects_fail_before_network(self):
        self.source['model'] = 'fixture/draft?redirect=http://127.0.0.1'
        self.audit.write_text(json.dumps(self.source))
        with mock.patch.object(fetcher.urllib.request, 'build_opener') as opener:
            with self.assertRaises(ValueError):
                fetcher.fetch(self.audit, self.target, self.output, self.digest)
            opener.assert_not_called()
        for url in ['http://huggingface.co/a', 'https://127.0.0.1/a', 'file:///etc/passwd',
                    'https://huggingface.co.evil.invalid/a', 'https://user@huggingface.co/a']:
            with self.assertRaises(ValueError):
                fetcher.PublicHfRedirects().redirect_request(None, None, 302, '', {}, url)
        fetcher.check_public_hf_url('https://cas-bridge.xethub.hf.co/xet-bridge-us/example')


if __name__ == '__main__':
    unittest.main()
