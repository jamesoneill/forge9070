#!/usr/bin/env python3
"""Bounded NumPy float64 reference for a complete pretrained native DSpark draft.

Implements the pinned official DeepSpec equations independently. Stored model
weights are decoded exactly from F32/F16/BF16 GGUF rows; only bounded matrix-row
chunks become float64. Inputs are declared synthetic target features: this
validates pretrained draft numerics, not a matching target/draft pair or quality.
Reference: deepseek-ai/DeepSpec@005e03b81cec38b7da6399833d609ee89a2587f2.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import time
import numpy as np
from convert_dspark import GgufReader, validate_config


class Weights:
    def __init__(self, path):
        self.path = Path(path)
        with self.path.open('rb') as stream:
            r = GgufReader(stream)
            assert r.read(4) == b'GGUF' and r.integer('I') == 3
            count, metas = r.integer('Q'), r.integer('Q')
            self.meta = {}
            for _ in range(metas):
                name, kind = r.text(), r.integer('I')
                self.meta[name] = (kind, r.value(kind))
            self.tensors = {}
            for _ in range(count):
                name, nd = r.text(), r.integer('I')
                dims = [r.integer('Q') for _ in range(nd)]
                kind, offset = r.integer('I'), r.integer('Q')
                assert kind in (0, 1, 30)
                self.tensors[name] = (list(reversed(dims)), kind, offset)
            self.data_offset = (stream.tell()+31)//32*32
        self.config = validate_config(json.loads(self.meta['nextora_dspark.config_json'][1]))

    def rows(self, name, start=0, end=None):
        shape, kind, offset = self.tensors[name]
        width = shape[-1]
        rows = math.prod(shape[:-1]) if len(shape)>1 else 1
        end = rows if end is None else end
        assert 0 <= start < end <= rows
        dtype = {0:'<f4',1:'<f2',30:'<u2'}[kind]
        item_size = 4 if kind == 0 else 2
        words = np.memmap(self.path, mode='r', dtype=dtype,
            offset=self.data_offset+offset+start*width*item_size, shape=(end-start,width))
        if kind == 30:
            result = (np.asarray(words).astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        else:
            result = np.asarray(words).astype(np.float64)
        assert np.isfinite(result).all(), name
        return result

    def vector(self, name):
        return self.rows(name)[0]

    def linear(self, name, x):
        x = np.asarray(x, dtype=np.float64)
        single = x.ndim == 1
        x = x[None,:] if single else x
        shape = self.tensors[name][0]
        assert len(shape) == 2 and x.shape[-1] == shape[1]
        result = np.empty((len(x),shape[0]),dtype=np.float64)
        # At most 16 MiB of decoded weights, plus small input/output matrices.
        batch = max(1, 16*1024*1024//(shape[1]*8))
        for start in range(0,shape[0],batch):
            end = min(start+batch,shape[0])
            result[:,start:end] = x @ self.rows(name,start,end).T
        return result[0] if single else result


def rms(x, weight, epsilon):
    return x / np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+epsilon) * weight


def rotary(x, positions, theta):
    width = x.shape[-1]
    half = width//2
    angles = np.asarray(positions,dtype=np.float64)[:,None] / theta**(np.arange(half,dtype=np.float64)*2/width)[None,:]
    cos, sin = np.cos(angles)[:,None,:],np.sin(angles)[:,None,:]
    left,right = x[...,:half],x[...,half:]
    return np.concatenate([left*cos-right*sin,right*cos+left*sin],axis=-1)


def features(config):
    state, result = 20261201, []
    for row in range(3):
        values=[]
        for _ in range(config['hidden_size']*len(config['target_layer_ids'])):
            state=(1664525*state+1013904223)&0xffffffff
            values.append(np.float32(0.03*(((state>>16)%127)-63)/63))
        result.append(np.asarray(values,dtype=np.float64))
    return np.asarray(result)


def evaluate(w, feature_rows, anchor, count):
    c=w.config
    hidden,heads,kv,dim,block = (c[k] for k in ['hidden_size','num_attention_heads','num_key_value_heads','head_dim','block_size'])
    epsilon=float(np.float32(c['rms_norm_eps']))
    theta=c.get('rope_parameters',{}).get('rope_theta',c.get('rope_theta'))
    projected=rms(w.linear('fc.weight',feature_rows),w.vector('hidden_norm.weight'),epsilon)
    ids=[anchor]+[c['mask_token_id']]*(block-1)
    x=np.concatenate([w.rows('embed_tokens.weight',i,i+1) for i in ids])
    cached_keys,cached_values=[],[]
    for layer in range(c['num_hidden_layers']):
        p=f'layers.{layer}.'
        n=rms(x,w.vector(p+'input_layernorm.weight'),epsilon)
        q=w.linear(p+'self_attn.q_proj.weight',n).reshape(block,heads,dim)
        sources=np.concatenate([projected,n],axis=0)
        k=w.linear(p+'self_attn.k_proj.weight',sources).reshape(len(sources),kv,dim)
        v=w.linear(p+'self_attn.v_proj.weight',sources).reshape(len(sources),kv,dim)
        q=rms(q,w.vector(p+'self_attn.q_norm.weight'),epsilon)
        k=rms(k,w.vector(p+'self_attn.k_norm.weight'),epsilon)
        q=rotary(q,np.arange(len(feature_rows),len(feature_rows)+block),theta)
        k=rotary(k,np.arange(len(sources)),theta)
        cached_keys.append(k[:len(feature_rows)].reshape(len(feature_rows),-1).copy())
        cached_values.append(v[:len(feature_rows)].reshape(len(feature_rows),-1).copy())
        attention=np.empty((block,heads,dim),dtype=np.float64)
        for head in range(heads):
            group=head//(heads//kv)
            scores=q[:,head,:]@k[:,group,:].T/math.sqrt(dim)
            probabilities=np.exp(scores-np.max(scores,axis=1,keepdims=True))
            probabilities/=np.sum(probabilities,axis=1,keepdims=True)
            attention[:,head,:]=probabilities@v[:,group,:]
        x=x+w.linear(p+'self_attn.o_proj.weight',attention.reshape(block,-1))
        n=rms(x,w.vector(p+'post_attention_layernorm.weight'),epsilon)
        gate=w.linear(p+'mlp.gate_proj.weight',n)
        up=w.linear(p+'mlp.up_proj.weight',n)
        exp=np.exp(-np.abs(gate))
        silu=gate*np.where(gate>=0,1/(1+exp),exp/(1+exp))
        x=x+w.linear(p+'mlp.down_proj.weight',silu*up)
        print(f'reference layer {layer+1}/{c["num_hidden_layers"]}',flush=True)
    x=rms(x,w.vector('norm.weight'),epsilon)
    base=w.linear('lm_head.weight',x)
    logits,confidence,tokens,margins=[],[],[],[]
    previous=anchor
    for index,row in enumerate(x):
        latent=w.rows('markov_head.markov_w1.weight',previous,previous+1)[0]
        corrected=base[index]+w.linear('markov_head.markov_w2.weight',latent)
        token=int(np.argmax(corrected))
        top=np.partition(corrected,-2)[-2:]
        margins.append(float(np.max(top)-np.min(top)))
        if c['enable_confidence_head']:
            value=np.concatenate([row,latent]) if c.get('confidence_head_with_markov',False) else row
            confidence.append(float(w.linear('confidence_head.proj.weight',value)[0]+w.vector('confidence_head.proj.bias')[0]))
        logits.append(corrected);tokens.append(token);previous=token
    return {'hidden':x,'logits':np.asarray(logits),'confidence_logits':np.asarray(confidence),
        'keys':np.asarray(cached_keys),'values':np.asarray(cached_values),
        'tokens':tokens[:count],'full_tokens':tokens,'argmax_margins':margins,
        'anchor':anchor,'count':count,'context_rows':len(feature_rows)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    w=Weights(a.model)
    rows=features(w.config)
    result={'scope':'complete pretrained draft numerical parity with synthetic target features; target pair and language quality untested',
        'numpy_version':np.__version__,'config':w.config,
        'source_model':w.meta.get('nextora_dspark.source.model',(8,''))[1],
        'source_revision':w.meta.get('nextora_dspark.source.revision',(8,''))[1],
        'source_safetensors_sha256':w.meta.get('nextora_dspark.source.safetensors_sha256',(8,''))[1],
        'reference_arithmetic':'float64 over exact decoded stored weights and F32-rounded input features',
        'initial_features':rows[:2].tolist(),'appended_features':rows[2:].tolist(),
        'atol':0.0005,'rtol':0.00005,'cases':{}}
    for name,feature_rows,anchor,count in [('initial',rows[:2],9707,w.config['block_size']),
                                            ('appended',rows,382,min(5,w.config['block_size']))]:
        case=evaluate(w,feature_rows,anchor,count)
        arrays={}
        for key in ['hidden','logits','confidence_logits','keys','values']:
            data=case.pop(key)
            raw=np.asarray(data,dtype='<f8').tobytes()
            file=name+'.'+key+'.f64le'
            (a.output/file).write_bytes(raw)
            arrays[key]={'file':file,'shape':list(data.shape),'sha256':hashlib.sha256(raw).hexdigest()}
        case['arrays']=arrays
        result['cases'][name]=case
    result['elapsed_seconds']=time.monotonic()-started
    (a.output/'reference.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'reference':str(a.output/'reference.json'),'elapsed_seconds':result['elapsed_seconds'],
        'tokens':{k:v['tokens'] for k,v in result['cases'].items()}},indent=2))


if __name__ == '__main__':
    main()
