#!/usr/bin/env python3
"""Native Inkling CLI gate; tiny own weights only, no network or GPU claims."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from make_inkling_fixture import build, Oracle, TOKENS

ROOT=Path(__file__).resolve().parents[1]

def run(binary,arguments,success=True):
    result=subprocess.run([str(binary),*arguments],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',timeout=120)
    if (result.returncode==0)!=success:
        raise RuntimeError(f'Unexpected exit {result.returncode}: {result.stderr}')
    return json.loads(result.stdout) if success else result.stderr

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--binary',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    binary=args.binary.resolve();fixture=ROOT/'tests/fixtures/tiny-inkling2-loop.gguf'
    raw,weights=build();assert fixture.read_bytes()==raw
    oracle=Oracle(weights)
    for token in TOKENS: last=oracle.step(token)
    expected=[]
    for index in range(8):
        token=max(range(len(last['logits'])),key=last['logits'].__getitem__)
        if token in [256,258]: break
        expected.append(token)
        if index+1<8:last=oracle.step(token)
    base=['generate','--model',str(fixture),'--ctx','32','--prompt',bytes(TOKENS).decode('ascii'),'--max-tokens','8','--json','--threads','1','--ram-margin-mib','0']
    cases=[]
    # Exercise both cache-disabled mapping and the actual fused-expert owned cache.
    for backend,cache in [('cpu',0),('cpu',1),('auto',1)]:
        report=run(binary,base+['--backend',backend,'--expert-ram-mib',str(cache)])
        assert report['token_ids']==expected,(report['token_ids'],expected)
        runtime=report['runtime'];assert runtime['config']['architecture']=='inkling2_loop'
        assert runtime['execution']['backend']=='cpu' and runtime['backend_selection']['selected']=='cpu'
        assert runtime['inkling2']['stored_layers']==8 and runtime['inkling2']['executed_layer_visits']==16
        assert runtime['config']['vocab_size']==264 and not report['gpu_performance_verified']
        assert not runtime['expert_warmup']['enabled']
        stats=runtime['expert_cache']
        if cache:
            assert stats['hits']>0 and stats['resident_bytes']>0
            assert stats['resident_bytes']<=stats['capacity_bytes']
        else: assert stats['resident_bytes']==0 and stats['mapped_bypasses']>0
        cases.append({'requested_backend':backend,'expert_ram_mib':cache,'token_ids':report['token_ids'],
            'actual_backend':runtime['execution']['backend'],'expert_cache':runtime['expert_cache'],
            'state_reserve_bytes':runtime['host_memory_plan']['state_reserve_bytes'],'passed':True})
    quantized=ROOT/'tests/fixtures/tiny-inkling2-nvfp4.gguf'
    oracle_json=json.loads((ROOT/'tests/fixtures/tiny-inkling2-nvfp4-reference.json').read_text(encoding='utf-8'))
    final_logits=oracle_json['steps'][-1]['logits']
    expected_quantized=max(range(len(final_logits)),key=final_logits.__getitem__)
    assert expected_quantized not in [256,258]
    quantized_args=base[:]
    for key,value in [('--model',str(quantized)),('--prompt','AB'),('--max-tokens','1')]:
        quantized_args[quantized_args.index(key)+1]=value
    quantized_report=run(binary,quantized_args+['--backend','cpu','--expert-ram-mib','1'])
    assert quantized_report['token_ids']==[expected_quantized]
    assert quantized_report['runtime']['config']['embedding_length']==64
    assert quantized_report['runtime']['execution']['backend']=='cpu'
    cases.append({'model':'own_nvfp4_fixture','requested_backend':'cpu',
        'token_ids':quantized_report['token_ids'],'actual_backend':'cpu',
        'independent_decoded_weight_oracle':True,'passed':True})
    for backend in ['vulkan','hybrid']:
        error=run(binary,base+['--backend',backend,'--expert-ram-mib','0'],False)
        assert 'inkling2_loop' in error
        cases.append({'requested_backend':backend,'rejected_before_gpu_execution':True,'passed':True})
    report={'schema_version':1,'platform':platform.system(),'scope':'synthetic native CPU CLI and independent scalar oracle',
        'fixture_sha256':hashlib.sha256(raw).hexdigest(),'pretrained_model_parity_verified':False,
        'physical_gpu_tested':False,'performance_claim':None,'passed':True,'cases':cases}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'passed':True,'cases':len(cases),'oracle_token_ids':expected}))
if __name__=='__main__':main()
