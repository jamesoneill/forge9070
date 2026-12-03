#!/usr/bin/env python3
"""Generate untrained Olmicro fixtures and independent full-sequence goldens.

The reference processes an entire sequence layer-by-layer using NumPy matrices;
the native engine executes token-by-token. Grouped GDN heads, unequal Q/K/V
dimensions, three independent convolutions, NoPE and both peri-norms are tested.
No downloaded code or weights are used. This is an equation test, not a quality
or throughput benchmark. NumPy is required only to regenerate the fixture.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import tempfile
import numpy as np
from convert_olmicro import SPLIT, convert, tensor_spec
from make_tiny_fixture import byte_token


def config():
    return dict(architectures=['OlmicroForCausalLM'], model_type='olmicro',
                hidden_size=8, vocab_size=260, intermediate_size=12, num_hidden_layers=5,
                num_attention_heads=4, num_key_value_heads=2, head_dim=3,
                linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=3,
                linear_value_head_dim=2, linear_conv_kernel_dim=4,
                layer_types=['linear_attention','linear_attention','full_attention','linear_attention','full_attention'],
                max_position_embeddings=64, hidden_act='silu', rms_norm_eps=1e-6,
                embedding_norm_eps=2e-6, embed_scale=math.sqrt(8), attention_bias=False,
                attention_dropout=0.0, use_head_qk_norm=True, use_attention_gate=True,
                linear_allow_neg_eigval=True, tie_word_embeddings=False,
                rope_parameters={'rope_theta': None}, bos_token_id=None, eos_token_id=256,pad_token_id=257)


def tokenizer():
    tokens=[byte_token(i) for i in range(256)]+['<|endoftext|>','<|pad|>']
    return {'version':'1.0','truncation':None,'padding':None,'normalizer':None,'post_processor':None,
            'pre_tokenizer':{'type':'Sequence','pretokenizers':[
                {'type':'Split','pattern':{'Regex':SPLIT},'behavior':'Removed','invert':True},
                {'type':'ByteLevel','add_prefix_space':False,'trim_offsets':True,'use_regex':False}]},
            'decoder':{'type':'ByteLevel','add_prefix_space':True,'trim_offsets':True,'use_regex':True},
            'added_tokens':[dict(id=i,content=tokens[i],single_word=False,lstrip=False,rstrip=False,
                                 normalized=False,special=True) for i in [256,257]],
            'model':dict(type='BPE',dropout=None,unk_token=None,continuing_subword_prefix='',end_of_word_suffix='',
                         fuse_unk=False,byte_fallback=False,ignore_merges=False,
                         vocab={s:i for i,s in enumerate(tokens)},merges=[])}


def write_weights(path,c,dtype):
    arrays={};manifest={};payload=bytearray()
    for index,(name,(shape,_,_)) in enumerate(sorted(tensor_spec(c).items())):
        count=math.prod(shape);xs=np.arange(count,dtype=np.float64)
        if name.endswith('A_log'):
            values=np.log(.25+np.arange(count)*.13)
        elif name.endswith('dt_bias'):
            values=-.4+np.arange(count)*.21
        elif len(shape)==1:
            values=.85+.17*np.cos(xs*.8+index*.3)
        else:
            values=.15*np.sin(xs*.73+index*.37)+.06*np.cos(xs*.31+index*.41)
            if 'conv1d' in name: values+=np.tile([.02,.04,.12,.6],shape[0])
        f32=values.astype('<f4')
        if dtype=='F32': raw=f32.tobytes();restored=f32
        elif dtype=='BF16':
            # Nearest-even BF16 conversion, then expand exactly for the oracle.
            bits=f32.view('<u4');half=((bits+0x7fff+((bits>>16)&1))>>16).astype('<u2')
            raw=half.tobytes();restored=(half.astype('<u4')<<16).view('<f4')
        else: raw=f32.astype('<f2').tobytes();restored=np.frombuffer(raw,dtype='<f2').astype('<f4')
        start=len(payload);payload.extend(raw)
        manifest[name]=dict(dtype=dtype,shape=shape,data_offsets=[start,len(payload)])
        arrays[name]=restored.astype(np.float64).reshape(shape)
    header=json.dumps(manifest,separators=(',',':')).encode()
    header+=b' '*((-len(header))%8)
    path.write_bytes(struct.pack('<Q',len(header))+header+payload)
    return arrays


def reference(c,w,tokens):
    def norm(x,weight,eps=1e-6): return x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+eps)*weight
    def sigmoid(x): return 1/(1+np.exp(-x))
    def silu(x): return x*sigmoid(x)
    def linear(x,name): return x@w[name].T
    def conv(x,weight):
        width=weight.shape[-1]
        padded=np.pad(x,((width-1,0),(0,0)))
        # Explicit time windows are independent of the native rolling buffer.
        return silu(np.stack([np.sum(padded[t:t+width].T*weight[:,0,:],axis=-1) for t in range(len(x))]))
    x=norm(w['model.embed_tokens.weight'][tokens]*c['embed_scale'],w['model.embed_norm.weight'],c['embedding_norm_eps'])
    cache=[{} for _ in tokens]
    for li,kind in enumerate(c['layer_types']):
        p=f'model.layers.{li}.';z=norm(x,w[p+'input_layernorm.weight'])
        if kind=='linear_attention':
            g=p+'linear_attn.';T=len(tokens);nk,nv,dk,dv=(c[k] for k in ['linear_num_key_heads','linear_num_value_heads','linear_key_head_dim','linear_value_head_dim'])
            projected=[linear(z,g+k+'_proj.weight') for k in ['q','k','v']]
            q,k,v=[conv(a,w[g+n+'_conv1d.weight']).reshape(T,h,d)
                   for a,n,h,d in zip(projected,['q','k','v'],[nk,nk,nv],[dk,dk,dv])]
            q=q/np.sqrt(np.sum(q*q,axis=-1,keepdims=True)+1e-6)
            k=k/np.sqrt(np.sum(k*k,axis=-1,keepdims=True)+1e-6)
            q=np.repeat(q,nv//nk,axis=1);k=np.repeat(k,nv//nk,axis=1)
            beta=sigmoid(linear(z,g+'b_proj.weight'))*(2 if c['linear_allow_neg_eigval'] else 1)
            decay=np.exp(-np.exp(w[g+'A_log'])*np.logaddexp(0,linear(z,g+'a_proj.weight')+w[g+'dt_bias']))
            state=np.zeros((nv,dk,dv));outputs=[]
            for t in range(T):
                state=state*decay[t,:,None,None]
                prediction=np.einsum('hkv,hk->hv',state,k[t])
                delta=(v[t]-prediction)*beta[t,:,None]
                state=state+np.einsum('hk,hv->hkv',k[t],delta)
                outputs.append(np.einsum('hk,hkv->hv',q[t]/np.sqrt(dk),state))
                history=c['linear_conv_kernel_dim']-1
                conv_state=np.concatenate([np.pad(a[:t+1],((max(0,history-t-1),0),(0,0)))[-history:].T.flatten()
                                           for a in projected])
                cache[t][str(li)]={'convolution':conv_state.tolist(),'matrix':state.flatten().tolist()}
            y=norm(np.stack(outputs),w[g+'o_norm.weight'],1e-5)
            y*=silu(linear(z,g+'g_proj.weight').reshape(T,nv,dv))
            update=linear(y.reshape(T,nv*dv),g+'o_proj.weight')
        else:
            g=p+'self_attn.';T=len(tokens);heads,kv,d=(c[k] for k in ['num_attention_heads','num_key_value_heads','head_dim'])
            q=norm(linear(z,g+'q_proj.weight').reshape(T,heads,d),w[g+'q_norm.weight'])
            k=norm(linear(z,g+'k_proj.weight').reshape(T,kv,d),w[g+'k_norm.weight'])
            v=linear(z,g+'v_proj.weight').reshape(T,kv,d)
            for t in range(T):cache[t][str(li)]={'key':k[:t+1].flatten().tolist(),'value':v[:t+1].flatten().tolist()}
            k=np.repeat(k,heads//kv,axis=1);v=np.repeat(v,heads//kv,axis=1)
            scores=np.einsum('thd,shd->hts',q,k)/np.sqrt(d)
            scores=np.where(np.tri(T,dtype=bool)[None,:,:],scores,-np.inf)
            scores=np.exp(scores-np.max(scores,axis=-1,keepdims=True));scores/=np.sum(scores,axis=-1,keepdims=True)
            y=np.einsum('hts,shd->thd',scores,v).reshape(T,heads*d)
            y*=sigmoid(linear(z,g+'attn_gate.weight'))
            update=linear(y,g+'o_proj.weight')
        x=x+norm(update,w[p+'post_attention_layernorm.weight'])
        z=norm(x,w[p+'ffn_layernorm.weight'])
        update=linear(silu(linear(z,p+'mlp.gate_proj.weight'))*linear(z,p+'mlp.up_proj.weight'),p+'mlp.down_proj.weight')
        x=x+norm(update,w[p+'post_feedforward_layernorm.weight'])
    hidden=norm(x,w['model.norm.weight']);logits=linear(hidden,'lm_head.weight')
    return [dict(token=token,hidden=hidden[i].tolist(),logits=logits[i].tolist(),layers=cache[i]) for i,token in enumerate(tokens)]


def build(destination,dtype):
    c=config();name='tiny-olmicro'+('' if dtype=='F32' else '-'+dtype.lower())
    with tempfile.TemporaryDirectory(prefix='olmicro-fixture-') as directory:
        directory=Path(directory)
        (directory/'config.json').write_text(json.dumps(c))
        (directory/'tokenizer.json').write_text(json.dumps(tokenizer(),ensure_ascii=False))
        (directory/'tokenizer_config.json').write_text(json.dumps({'eos_token':'<|endoftext|>','pad_token':'<|pad|>','bos_token':None}))
        weights=write_weights(directory/'model.safetensors',c,dtype)
        output=destination/(name+'.gguf')
        output.unlink(missing_ok=True)
        convert(directory,output,'nextora/untrained-olmicro-fixture','synthetic-v1')
    data=dict(reference='Independent NumPy full-sequence layered oracle; synthetic weights only',
              dtype=dtype,config=c,gguf_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
              steps=reference(c,weights,[3,8,19,77,12,4,151,23]))
    (destination/(name+'.reference.json')).write_text(json.dumps(data,separators=(',',':'))+'\n')
    print(name,output.stat().st_size)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=Path('tests/fixtures'))
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    for dtype in ['F32','F16','BF16']:build(args.out,dtype)
