#!/usr/bin/env python3
"""Untrained Inkling2Loop GGUF plus independent scalar equation oracle.

No downloaded tensors, packages, model/runtime import, or accelerated operations.
Weights are deterministic F32. The oracle uses Python floats and full chronological
KV histories, while the Rust executor uses F32 and sliding-window ring buffers.
The tiny network retains eight routed experts, independent pass caches, nonzero
message gates, relative attention, dynamic convolutions, padding and softcaps.
"""
import argparse
import hashlib
import json
import math
import struct
from pathlib import Path
from make_tiny_fixture import aligned, byte_token, string, u32, u64

ROOT = Path(__file__).resolve().parents[1]
ARCH = "inkling2_loop"
N, LAYERS, START, END, PASSES, BLOCK, RANK = 8, 8, 2, 6, 3, 2, 3
KERNEL, WINDOW, REL, EXTENT, FF, EXPERTS, TOP = 4, 3, 2, 4, 6, 10, 8
PADDED, VOCAB, EPS = 272, 264, 1e-6
TOKENS = [65, 66, 90, 65, 88, 91, 65]

def build(nvfp4=False):
    tensors, metadata, weights = [], [], {}
    def meta(key, kind, payload):
        metadata.append(string(key) + u32(kind) + payload)
    def integer(key, value): meta(key, 4, u32(value))
    def scalar(key, value): meta(key, 6, struct.pack('<f', value))
    def text(key, value): meta(key, 8, string(value))
    def array(key, kind, values):
        enc = {4: u32, 7: lambda b: bytes([b]), 8: string}[kind]
        meta(key, 9, u32(kind) + u64(len(values)) + b''.join(enc(v) for v in values))
    text('general.architecture', ARCH)
    text('general.type', 'model')
    text('general.name', 'Nextora untrained independent Inkling loop fixture')
    integers = {'block_count':LAYERS, 'context_length':64, 'embedding_length':N,
        'vocab_size':PADDED, 'vocab_size_unpadded':VOCAB,
        'attention.key_length':4, 'attention.value_length':4,
        'attention.key_length_swa':2, 'attention.value_length_swa':2,
        'attention.sliding_window':WINDOW, 'attention.relative_length':REL,
        'attention.relative_extent':EXTENT, 'attention.log_scale_floor':2,
        'attn_res.block_size':BLOCK, 'shortconv.l_cache':KERNEL,
        'expert_count':EXPERTS, 'expert_used_count':TOP,
        'expert_feed_forward_length':FF, 'expert_gating_func':2,
        'loop.start':START, 'loop.end':END, 'loop.count':PASSES,
        'loop.gate_rank':RANK, 'rope.dimension_count':0}
    for k, v in integers.items(): integer(f'{ARCH}.{k}', v)
    scalars = {'attention.layer_norm_rms_epsilon':EPS, 'attention.qk_clip':0.7,
        'attention.relative_clip':0.45, 'attention.log_scale_alpha':0.1,
        'expert_weights_scale':2.0, 'activation.situ_beta':0.7,
        'activation.situ_linear_beta':1.1, 'final_logit_softcapping':3.0}
    for k, v in scalars.items(): scalar(f'{ARCH}.{k}', v)
    array(f'{ARCH}.attention.head_count', 4, [3 if i % 2 == 0 else 4 for i in range(LAYERS)])
    array(f'{ARCH}.attention.head_count_kv', 4, [1 if i % 2 == 0 else 2 for i in range(LAYERS)])
    array(f'{ARCH}.attention.sliding_window_pattern', 7, [i % 2 == 0 for i in range(LAYERS)])
    meta(f'{ARCH}.expert_weights_norm', 7, b'\x01')
    meta(f'{ARCH}.loop.varying', 7, b'\x00')
    special = ['<|endoftext|>', '<|im_start|>', '<|im_end|>', '<think>', '</think>', '<tool_call>', '</tool_call>', '<|pad|>']
    vocabulary = [byte_token(i) for i in range(256)] + special
    text('tokenizer.ggml.model', 'gpt2')
    text('tokenizer.ggml.pre', 'inkling2')
    array('tokenizer.ggml.tokens', 8, vocabulary)
    array('tokenizer.ggml.merges', 8, [])
    array('tokenizer.ggml.token_type', 4, [1] * 256 + [3] * 8)
    integer('tokenizer.ggml.eos_token_id', 256)
    meta('tokenizer.ggml.add_bos_token', 7, b'\x00')
    text('tokenizer.chat_template', "{% for message in messages %}{{ message['role'] }}: {{ message['content'] }}\n{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}")
    def tensor(name, dimensions, values):
        assert math.prod(dimensions) == len(values)
        raw = struct.pack('<' + 'f' * len(values), *values)
        stored = list(struct.unpack('<' + 'f' * len(values), raw))
        kind = 0
        if nvfp4 and name.endswith('_exps.weight'):
            assert dimensions[0] % 64 == 0
            kind, encoded, decoded = 40, bytearray(), []
            codebook = [0.,.5,1.,1.5,2.,3.,4.,6.,0.,-.5,-1.,-1.5,-2.,-3.,-4.,-6.]
            for offset in range(0, len(stored), 64):
                # Exact powers of two span independent 16-value subblocks.
                scale_codes = [24,32,40,48]
                encoded.extend(scale_codes)
                for group, code in enumerate(scale_codes):
                    scale = 2 ** ((code >> 3) - 7)
                    chunk = stored[offset+group*16:offset+(group+1)*16]
                    indices = [min(range(16),key=lambda i:abs(v-scale*codebook[i])) for v in chunk]
                    encoded.extend(indices[j] | (indices[j+8] << 4) for j in range(8))
                    decoded.extend(scale*codebook[i] for i in indices)
            raw,stored = bytes(encoded),decoded
        weights[name] = (dimensions, stored)
        tensors.append((name, dimensions, raw, kind))
    def random(name, dimensions, amplitude=.3, center=0):
        state = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], 'little')
        values = []
        for _ in range(math.prod(dimensions)):
            state = (1664525 * state + 1013904223) & 0xffffffff
            values.append(center + amplitude * (2 * state / 0xffffffff - 1))
        tensor(name, dimensions, values)
    random('token_embd.weight', [N, PADDED], .8)
    random('token_embd_norm.weight', [N], .15, 1)
    random('output_norm.weight', [N], .15, 1)
    random('output_res_query.weight', [N], .4)
    random('output.weight', [N, PADDED], .7)
    for i in range(LAYERS):
        p = f'blk.{i}.'
        sliding = i % 2 == 0
        heads, kv, hd = (3, 1, 2) if sliding else (4, 2, 4)
        qw, kw = heads * hd, kv * hd
        for name, shape in {'attn_q':[N,qw], 'attn_k':[N,kw], 'attn_v':[N,kw],
                'attn_output':[qw,N], 'attn_gate':[N,qw], 'attn_sink_proj':[N,heads],
                'attn_rel':[N,heads*REL]}.items():
            random(p+name+'.weight', shape, .4)
        random(p+'attn_q_clip.weight', [hd,heads], .2, 1)
        random(p+'attn_rel_clip.weight', [REL,heads], .2, 1)
        random(p+'attn_rel_bias.weight', [REL, WINDOW if sliding else EXTENT], .5)
        for name in ['attn_k_conv','attn_v_conv','attn_post_conv','ffn_post_conv']:
            random(p+name+'.weight', [KERNEL, kw if name in ('attn_k_conv','attn_v_conv') else N], .4)
        for name in ['ffn_norm'] + (['attn_norm'] if sliding else ['attn_q_inp_norm','attn_k_inp_norm','attn_v_inp_norm']):
            random(p+name+'.weight', [N], .15, 1)
        if not sliding:
            for name in ['attn_k_conv_proj','attn_v_conv_proj']:
                random(p+name+'.weight', [N, KERNEL * kv], .25)
        if i:
            random(p+'attn_res_query.weight', [N,1 if sliding else 3], .4)
        random(p+'ffn_res_query.weight', [N], .4)
        random(p+'ffn_gate_inp.weight', [N,EXPERTS], .5)
        random(p+'exp_probs_b.bias', [EXPERTS], .25)
        random(p+'ffn_gate_up_exps.weight', [N,2*FF,EXPERTS], .5)
        random(p+'ffn_down_exps.weight', [FF,N,EXPERTS], .5)
        # GGUF may retain independent outer scales after expert quantization.
        random(p+'ffn_gate_up_exps.scale', [EXPERTS], .4, .9)
        random(p+'ffn_down_exps.scale', [EXPERTS], .35, 1.1)
        if START <= i < END:
            random(p+'loop_msg_query.weight', [N,4], .4)
            for kind in ['q','k','v','ffn']:
                random(p+f'loop_{kind}_ctrl_down.weight', [2*N,RANK], .3)
                for op in ['gain','forget']:
                    random(p+f'loop_{kind}_ctrl_{op}.weight', [RANK,N], .4)
    payload, descriptors = b'', b''
    for name, dims, raw, kind in tensors:
        descriptors += string(name)+u32(len(dims))+b''.join(u64(d) for d in dims)+u32(kind)+u64(len(payload))
        payload += aligned(raw)
    gguf = aligned(b'GGUF'+u32(3)+u64(len(tensors))+u64(len(metadata))+b''.join(metadata)+descriptors)+payload
    return gguf, weights

class Oracle:
    """Deliberately stores full histories, with direct equation evaluation."""
    def __init__(self, weights):
        self.weights = weights
        self.pos = 0
        self.caches = [dict(k=[], v=[], conv=[[] for _ in range(4)]) for _ in range(LAYERS+(PASSES-1)*(END-START))]
    def w(self, name): return self.weights[name][1]
    def linear(self, name, x, expert=None):
        dims, w = self.weights[name]
        cols = dims[0]
        rows = dims[1] if len(dims)>1 else 1
        start = 0 if expert is None else expert*cols*rows
        return [sum(w[start+r*cols+c]*x[c] for c in range(cols)) for r in range(rows)]
    @staticmethod
    def norm(x, scale=None):
        factor = 1/math.sqrt(sum(v*v for v in x)/len(x)+EPS)
        return [v*factor*(scale[i] if scale is not None else 1) for i,v in enumerate(x)]
    @staticmethod
    def sigmoid(x): return 1/(1+math.exp(-x))
    @staticmethod
    def dot(x,y): return sum(a*b for a,b in zip(x,y))
    def mix(self, name, blocks, residual):
        stack = [self.norm(row) for row in blocks+[residual]]
        q = self.w(name)
        result = []
        for start in range(0,len(q),N):
            score = [self.dot(q[start:start+N], v)/math.sqrt(N) for v in stack]
            maximum = max(score)
            probabilities = [math.exp(s-maximum) for s in score]
            denominator = sum(probabilities)
            result.append([sum(p*v[d] for p,v in zip(probabilities,stack))/denominator for d in range(N)])
        return result
    def control(self,p,kind,current,message):
        pair=self.norm(current)+self.norm(message)
        hidden=self.linear(p+f'loop_{kind}_ctrl_down.weight',pair)
        gain=self.linear(p+f'loop_{kind}_ctrl_gain.weight',hidden)
        forget=self.linear(p+f'loop_{kind}_ctrl_forget.weight',hidden)
        return [(1-math.tanh(f))*h+math.tanh(g)*m for h,m,g,f in zip(current,message,gain,forget)]
    def conv(self,p,name,cache,index,current,dynamic=None):
        history=cache['conv'][index]
        taps=self.w(p+name+'.weight')
        out=[]
        for ch in range(len(current)):
            total=current[ch]
            for lag in range(KERNEL):
                value=current[ch] if lag==0 else history[-lag][ch] if lag<=len(history) else 0
                weight=taps[ch*KERNEL+KERNEL-1-lag]
                if dynamic is not None:
                    kv_heads=len(dynamic)//KERNEL
                    head=ch//(len(current)//kv_heads)
                    weight+=dynamic[head*KERNEL+lag]
                total+=value*weight
            out.append(total/math.sqrt((2 if dynamic is not None else 1)*KERNEL+1))
        history.append(current[:])
        return out
    def clipped(self,x,width,threshold,scales=None):
        x=[v*(scales[i] if scales is not None else 1) for i,v in enumerate(x)]
        out=[]
        for start in range(0,len(x),width):
            row=x[start:start+width]
            factor=min(1,threshold/(math.sqrt(self.dot(row,row))+1e-6))
            out.extend(v*factor for v in row)
        return out
    def attention(self,p,physical,slot,inputs):
        sliding=physical%2==0
        heads,kv,hd=(3,1,2) if sliding else (4,2,4)
        cache=self.caches[slot]
        q=self.clipped(self.linear(p+'attn_q.weight',inputs[0]),hd,.7,self.w(p+'attn_q_clip.weight'))
        k=self.linear(p+'attn_k.weight',inputs[1]);v=self.linear(p+'attn_v.weight',inputs[2])
        kd=None if sliding else self.linear(p+'attn_k_conv_proj.weight',inputs[1])
        vd=None if sliding else self.linear(p+'attn_v_conv_proj.weight',inputs[2])
        k=self.clipped(self.conv(p,'attn_k_conv',cache,0,k,kd),hd,.7)
        v=self.conv(p,'attn_v_conv',cache,1,v,vd)
        v=[value for h in range(kv) for value in self.norm(v[h*hd:(h+1)*hd])]
        rel=self.clipped(self.linear(p+'attn_rel.weight',inputs[0]),REL,.45,self.w(p+'attn_rel_clip.weight'))
        if not sliding:
            tau=1+.1*math.log(max((self.pos+1)/2,1))
            q=[x*tau for x in q];rel=[x*tau for x in rel]
        cache['k'].append(k);cache['v'].append(v)
        sinks=self.linear(p+'attn_sink_proj.weight',inputs[0])
        first=max(0,self.pos+1-WINDOW) if sliding else 0
        extent=WINDOW if sliding else EXTENT
        bias=self.w(p+'attn_rel_bias.weight')
        output=[]
        for head in range(heads):
            kv_head=head//(heads//kv)
            scores=[]
            for t in range(first,self.pos+1):
                distance=self.pos-t
                relative=self.dot(rel[head*REL:(head+1)*REL],bias[distance*REL:(distance+1)*REL]) if distance<extent else 0
                scores.append(self.dot(q[head*hd:(head+1)*hd],cache['k'][t][kv_head*hd:(kv_head+1)*hd])/math.sqrt(hd)+relative)
            maximum=max(scores+[sinks[head]])
            ps=[math.exp(x-maximum) for x in scores]
            denominator=sum(ps)+math.exp(sinks[head]-maximum)
            output.extend(sum(prob*cache['v'][t][kv_head*hd+d] for t,prob in zip(range(first,self.pos+1),ps))/denominator for d in range(hd))
        gate=self.linear(p+'attn_gate.weight',inputs[0])
        output=[v*self.sigmoid(g) for v,g in zip(output,gate)]
        return self.conv(p,'attn_post_conv',cache,2,self.linear(p+'attn_output.weight',output))
    def moe(self,p,x):
        raw=[self.sigmoid(v) for v in self.linear(p+'ffn_gate_inp.weight',x)]
        corrected=[a+b for a,b in zip(raw,self.w(p+'exp_probs_b.bias'))]
        ids=sorted(range(EXPERTS),key=lambda i:(-corrected[i],i))[:TOP]
        total=sum(raw[i] for i in ids)+1e-20
        routes=[(i,raw[i]/total*2) for i in sorted(ids)]
        output=[0]*N
        for expert,weight in routes:
            projected=[v*self.w(p+'ffn_gate_up_exps.scale')[expert] for v in self.linear(p+'ffn_gate_up_exps.weight',x,expert)]
            z=[.7*math.tanh(g/.7)*self.sigmoid(g)*1.1*math.tanh(u/1.1) for g,u in zip(projected[:FF],projected[FF:])]
            contribution=[v*self.w(p+'ffn_down_exps.scale')[expert] for v in self.linear(p+'ffn_down_exps.weight',z,expert)]
            output=[a+weight*b for a,b in zip(output,contribution)]
        return output,routes
    def layer(self,physical,slot,current,blocks,messages):
        p=f'blk.{physical}.'
        if physical:
            inputs=self.mix(p+'attn_res_query.weight',blocks,current)
            if physical%2==0: inputs=inputs*3
        else: inputs=[current]*3
        if messages is not None:
            inputs=[self.control(p,kind,h,m) for kind,h,m in zip(['q','k','v'],inputs,messages)]
        norms=['attn_norm']*3 if physical%2==0 else ['attn_q_inp_norm','attn_k_inp_norm','attn_v_inp_norm']
        inputs=[self.norm(h,self.w(p+norm+'.weight')) for h,norm in zip(inputs,norms)]
        update=self.attention(p,physical,slot,inputs)
        if physical%BLOCK==0:
            blocks.append(current[:]);partial=update
        else: partial=[a+b for a,b in zip(current,update)]
        x=self.mix(p+'ffn_res_query.weight',blocks,partial)[0]
        if messages is not None: x=self.control(p,'ffn',x,messages[3])
        update,route=self.moe(p,self.norm(x,self.w(p+'ffn_norm.weight')))
        update=self.conv(p,'ffn_post_conv',self.caches[slot],3,update)
        return [a+b for a,b in zip(partial,update)],route
    def step(self,token):
        x=self.norm(self.w('token_embd.weight')[token*N:(token+1)*N],self.w('token_embd_norm.weight'))
        blocks=[];visits=[];routes=[];slots=[]
        def visit(physical,slot,messages=None):
            nonlocal x
            x,route=self.layer(physical,slot,x,blocks,messages)
            visits.append(x[:]);routes.append(route);slots.append(slot)
        for physical in range(START): visit(physical,physical)
        prelude=x[:];preblocks=[v[:] for v in blocks]
        for loop in range(PASSES):
            if loop:
                prior=[v[:] for v in blocks[len(preblocks)+1:]]
                prior_out=x[:]
                x=prelude[:];blocks=[v[:] for v in preblocks]
            for physical in range(START,END):
                slot=physical if loop==0 else LAYERS+(loop-1)*(END-START)+physical-START
                message=None if loop==0 else self.mix(f'blk.{physical}.loop_msg_query.weight',prior,prior_out)
                visit(physical,slot,message)
        for physical in range(END,LAYERS): visit(physical,physical)
        hidden=self.norm(self.mix('output_res_query.weight',blocks,x)[0],self.w('output_norm.weight'))
        logits=[3*math.tanh(v/3) for v in self.linear('output.weight',hidden)[:VOCAB]]
        self.pos+=1
        return {'token':token,'hidden':hidden,'logits':logits,'visits':visits,'routes':routes,'slots':slots}
    def state(self):
        output=[]
        for slot,cache in enumerate(self.caches):
            physical=slot if slot<LAYERS else START+(slot-LAYERS)%(END-START)
            cap=WINDOW if physical%2==0 else self.pos
            output.append({'keys':cache['k'][-cap:], 'values':cache['v'][-cap:],
                'convolution':[rows[-(KERNEL-1):] for rows in cache['conv']]})
        return output

def outputs():
    raw,weights=build();oracle=Oracle(weights)
    steps=[oracle.step(token) for token in TOKENS]
    data={'provenance':'independent Python scalar interpreter; deterministic untrained F32 tensors; no pretrained or GPU claim',
        'tokens':TOKENS,'steps':steps,'state':oracle.state(),'sha256':hashlib.sha256(raw).hexdigest()}
    result = {'tiny-inkling2-loop.gguf':raw,'tiny-inkling2-loop-reference.json':(json.dumps(data,indent=2)+'\n').encode()}
    # Wider rows make complete 64-value NVFP4 blocks possible. Four physical
    # layers retain a prelude, a two-layer mixed-attention core repeated three
    # times, and a coda while keeping the checked-in binary compact. The F32
    # fixture above retains the larger graph and two-layer residual blocks.
    # This independent oracle consumes decoded stored values, not pre-quantized
    # floats, with non-unit outer scales on every repeated core pass.
    global N, FF, LAYERS, START, END, BLOCK
    original=N,FF,LAYERS,START,END,BLOCK
    N,FF,LAYERS,START,END,BLOCK=64,64,4,1,3,1
    try:
        raw,weights=build(nvfp4=True);oracle=Oracle(weights)
        rows=[oracle.step(token) for token in TOKENS[:2]]
        data={'provenance':'independent Python scalar oracle of own NVFP4-encoded weights',
              'geometry':{'physical_layers':LAYERS,'core_start':START,'core_end':END,
                          'loop_passes':PASSES,'residual_block_size':BLOCK,
                          'logical_visits':LAYERS+(PASSES-1)*(END-START),
                          'experts':EXPERTS,'selected_experts':TOP},
              'tokens':TOKENS[:2],'steps':rows,'state':oracle.state(),
              'sha256':hashlib.sha256(raw).hexdigest()}
        result['tiny-inkling2-nvfp4.gguf']=raw
        result['tiny-inkling2-nvfp4-reference.json']=(json.dumps(data,indent=2)+'\n').encode()
    finally:
        N,FF,LAYERS,START,END,BLOCK=original
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');args=parser.parse_args()
    destination=ROOT/'tests'/'fixtures'
    for name,data in outputs().items():
        path=destination/name
        if args.check:
            if not path.exists() or path.read_bytes()!=data: raise SystemExit(f'fixture differs: {path}')
        else: path.write_bytes(data)
        print(f'{name}: {len(data)} bytes; {hashlib.sha256(data).hexdigest()}')
if __name__=='__main__': main()
