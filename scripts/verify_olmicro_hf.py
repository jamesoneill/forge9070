#!/usr/bin/env python3
"""Check synthetic Olmicro equations against the pinned Ai2 PyTorch reference.

Explicitly executes the two locally supplied, SHA256-pinned reference modules.
Downloads nothing and never reads pretrained weights. Install torch==2.11.0,
transformers==5.12.1 and numpy in a separate CPU environment; omit FLA.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import numpy as np
import torch
import transformers
from make_olmicro_fixture import config, reference, write_weights
from convert_olmicro import REFERENCE_REVISION

HASHES={
    'configuration_olmicro.py':'c02d1b5b3c9981464e3e35fe146f297cbf43be3c5406fa7858d645e648bac966',
    'modeling_olmicro.py':'52ca5783cbb2e2d0889dc0b09ab3629d83df81fb70b0f0da3d207f28112a06b1',
}


def load_reference(directory):
    directory=Path(directory)
    for name,digest in HASHES.items():
        actual=hashlib.sha256((directory/name).read_bytes()).hexdigest()
        if actual!=digest:raise ValueError(f'{name}: reference checksum mismatch')
    package=types.ModuleType('nextora_checked_olmicro');package.__path__=[str(directory)]
    sys.modules[package.__name__]=package
    modules=[]
    for filename in HASHES:
        name=package.__name__+'.'+filename.removesuffix('.py')
        spec=importlib.util.spec_from_file_location(name,directory/filename)
        module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
        modules.append(module)
    if modules[1].is_fast_path_available:raise ValueError('run without FLA: this gate verifies the CPU reference')
    return modules


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference-dir',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True);args=p.parse_args()
    torch.set_num_threads(2)
    config_module,model_module=load_reference(args.reference_dir)
    results=[];tokens=[3,8,19,77,12,4,151,23]
    for dtype in ['F32','F16','BF16']:
        c=config()
        with tempfile.TemporaryDirectory(prefix='olmicro-hf-oracle-') as temp:
            w=write_weights(Path(temp)/'synthetic.safetensors',c,dtype)
        golden=reference(c,w,tokens)
        cfg=config_module.OlmicroConfig(**c);cfg._attn_implementation='eager'
        model=model_module.OlmicroForCausalLM(cfg).float().eval()
        model.load_state_dict({name:torch.from_numpy(value.astype(np.float32)) for name,value in w.items()},strict=True)
        ids=torch.tensor([tokens])
        with torch.no_grad():
            full=model(ids,use_cache=True,output_hidden_states=True)
            cache=None;rows=[]
            for token in tokens:
                step=model(torch.tensor([[token]]),past_key_values=cache,use_cache=True)
                cache=step.past_key_values;rows.append(step.logits[0,0].numpy())
            chunk_cache=None;chunk_rows=[]
            for group in [tokens[:3],tokens[3:5],tokens[5:]]:
                chunk=model(torch.tensor([group]),past_key_values=chunk_cache,use_cache=True)
                chunk_cache=chunk.past_key_values;chunk_rows.extend(chunk.logits[0].numpy())
        expected=np.array([x['logits'] for x in golden]);expected_hidden=np.array([x['hidden'] for x in golden])
        errors={'full_logits':float(np.max(np.abs(full.logits[0].numpy()-expected))),
                'full_hidden':float(np.max(np.abs(full.hidden_states[-1][0].numpy()-expected_hidden))),
                'cached_decode_logits':float(np.max(np.abs(np.array(rows)-expected))),
                'cached_chunk_logits':float(np.max(np.abs(np.array(chunk_rows)-expected)))}
        for li,kind in enumerate(c['layer_types']):
            if kind=='linear_attention':
                actual=cache.recurrent_states[li].numpy().flatten()
                expected_state=np.array(golden[-1]['layers'][str(li)]['matrix'])
                errors[f'layer_{li}_recurrent']=float(np.max(np.abs(actual-expected_state)))
        passed=max(errors.values())<8e-5
        results.append(dict(stored_dtype=dtype,compute_dtype='float32',tokens=len(tokens),max_abs_errors=errors,passed=passed))
    report=dict(source_model='allenai/olmicro-275m-base',source_revision=REFERENCE_REVISION,
                reference_source_sha256=HASHES,torch_version=torch.__version__,transformers_version=transformers.__version__,
                numpy_version=np.__version__,reference_device='cpu',fast_linear_attention=False,
                scope='Pinned HF reference vs independent NumPy full-sequence synthetic equations; native Rust tests consume the same goldens',
                pretrained_weights_used=False,pretrained_quality_verified=False,physical_gpu_tested=False,
                passed=all(x['passed'] for x in results),results=results)
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    if not report['passed']:raise SystemExit('Olmicro reference parity failed')


if __name__=='__main__':main()
