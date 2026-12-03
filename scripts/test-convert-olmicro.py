#!/usr/bin/env python3
"""Converter contract tests. No downloads or pretrained weights are needed."""
import copy
import json
from pathlib import Path
import struct
import tempfile
import unittest
from convert_dspark import GgufReader, target_metadata, validate_manifest
from convert_olmicro import convert, tensor_spec, tokenizer_metadata, validate_config
from make_olmicro_fixture import config, tokenizer, write_weights

ROOT=Path(__file__).resolve().parents[1]


class Conversion(unittest.TestCase):
    def prepare(self,directory,dtype='F32'):
        directory=Path(directory);c=config()
        (directory/'config.json').write_text(json.dumps(c))
        (directory/'tokenizer.json').write_text(json.dumps(tokenizer()))
        (directory/'tokenizer_config.json').write_text(json.dumps({'eos_token':'<|endoftext|>','pad_token':'<|pad|>','bos_token':None}))
        write_weights(directory/'model.safetensors',c,dtype)
        return c

    def test_pinned_real_275m_header_has_exact_supported_tensor_contract(self):
        c=json.loads((ROOT/'tests/fixtures/olmicro-275m.config.json').read_text())
        manifest=json.loads((ROOT/'tests/fixtures/olmicro-275m.safetensors-header.json').read_text())
        expected={name:shape for name,(shape,_,_) in tensor_spec(c).items()}
        checked=validate_manifest(manifest,551009096-21568-8,expected)
        self.assertEqual(len(checked),192)
        self.assertEqual({x['dtype'] for x in checked.values()},{'BF16'})

    def test_all_storage_formats_preserve_every_payload_and_squeeze_only_conv_axis(self):
        for dtype in ['F32','F16','BF16']:
            with self.subTest(dtype=dtype),tempfile.TemporaryDirectory() as root:
                root=Path(root);c=self.prepare(root,dtype);output=root/'out.gguf'
                convert(root,output,'synthetic','v1')
                weights=(root/'model.safetensors').read_bytes();hlen=struct.unpack('<Q',weights[:8])[0]
                manifest=json.loads(weights[8:8+hlen]);spec=tensor_spec(c)
                with output.open('rb') as stream:
                    r=GgufReader(stream);self.assertEqual(r.read(4),b'GGUF');self.assertEqual(r.integer('I'),3)
                    count,entries=r.integer('Q'),r.integer('Q')
                    for _ in range(entries):r.text();r.value(r.integer('I'))
                    descriptors=[]
                    for _ in range(count):
                        name=r.text();dims=[r.integer('Q') for _ in range(r.integer('I'))]
                        kind,offset=r.integer('I'),r.integer('Q');descriptors.append((name,dims,kind,offset))
                    data=(stream.tell()+31)//32*32
                    reverse={v[1]:k for k,v in spec.items()}
                    for name,dims,kind,offset in descriptors:
                        hf=reverse[name];record=manifest[hf];start,end=record['data_offsets']
                        self.assertEqual(dims,spec[hf][2]);self.assertEqual(kind,{'F32':0,'F16':1,'BF16':30}[dtype])
                        stream.seek(data+offset);self.assertEqual(stream.read(end-start),weights[8+hlen+start:8+hlen+end])
                meta=target_metadata(output)
                self.assertEqual(meta['general.architecture'],(8,'olmicro'))
                self.assertNotIn('tokenizer.chat_template',meta)
                self.assertEqual(meta['tokenizer.ggml.token_type'][1][-1],(4,5))

    def test_existing_output_and_inputs_are_never_replaced(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root);self.prepare(root);output=root/'out.gguf';output.write_bytes(b'keep')
            with self.assertRaisesRegex(ValueError,'already exists'):convert(root,output)
            self.assertEqual(output.read_bytes(),b'keep')
            before=(root/'model.safetensors').read_bytes()
            with self.assertRaises(ValueError):convert(root,root/'model.safetensors')
            self.assertEqual((root/'model.safetensors').read_bytes(),before)

    def test_architecture_semantics_are_not_silently_ignored(self):
        for key,value in [('model_type','qwen3_5'),('rope_parameters',{'rope_theta':10000}),
                          ('tie_word_embeddings',True),('attention_bias',True),('hidden_act','gelu'),
                          ('num_key_value_heads',3),('linear_num_key_heads',3),
                          ('layer_types',['linear_attention']*5),('sliding_window',128)]:
            with self.subTest(key=key):
                c=config();c[key]=value
                with self.assertRaises(ValueError):validate_config(c)

    def test_tokenizer_variant_and_chat_wrappers_are_rejected(self):
        settings={'eos_token':'<|endoftext|>','pad_token':'<|pad|>','bos_token':None}
        for field,value in [('normalizer',{'type':'NFC'}),('pre_tokenizer',{'type':'ByteLevel'})]:
            t=tokenizer();t[field]=value
            with self.assertRaises(ValueError):tokenizer_metadata(config(),t,settings)
        with self.assertRaises(ValueError):tokenizer_metadata(config(),tokenizer(),dict(settings,chat_template='chat'))

    def test_bad_shapes_and_nonfinite_payload_do_not_publish(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root);self.prepare(root);weights=root/'model.safetensors';raw=bytearray(weights.read_bytes())
            n=struct.unpack('<Q',raw[:8])[0];raw[8+n:12+n]=struct.pack('<f',float('nan'));weights.write_bytes(raw)
            with self.assertRaisesRegex(ValueError,'non-finite'):convert(root,root/'out.gguf')
            self.assertFalse((root/'out.gguf').exists())
        c=config();manifest=json.loads((ROOT/'tests/fixtures/olmicro-275m.safetensors-header.json').read_text())
        broken=copy.deepcopy(manifest);broken['lm_head.weight']['shape']=[1,1]
        real=json.loads((ROOT/'tests/fixtures/olmicro-275m.config.json').read_text())
        with self.assertRaisesRegex(ValueError,'shape'):
            validate_manifest(broken,551009096-21568-8,{k:v[0] for k,v in tensor_spec(real).items()})


if __name__=='__main__':unittest.main()
