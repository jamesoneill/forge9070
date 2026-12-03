#!/usr/bin/env python3
"""Run the pinned DR-Tulu2 text/tool protocol through synthetic native Qwen3.5.

No pretrained weights or network calls are used. This verifies serving and
continuation behavior, not learned research quality or GPU performance.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
FIXTURES=ROOT/'tests/fixtures/dr-tulu2'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    spec=importlib.util.spec_from_file_location('dr_api',ROOT/'scripts/validate-native-api.py')
    api=importlib.util.module_from_spec(spec);sys.modules['dr_api']=api;spec.loader.exec_module(api)
    reference=json.loads((FIXTURES/'cases.json').read_text())
    cases={case['name']:case for case in reference['cases']}
    template=(FIXTURES/'chat_template.jinja').read_text()
    checks=[]
    with tempfile.TemporaryDirectory(prefix='nextora-dr-protocol-') as temporary:
        model=Path(temporary)/'synthetic-dr-protocol.gguf'
        case=cases['search_output_round_trip']
        # One deterministic output token is the assistant text actually rendered
        # by independent Jinja2 from the pinned official template.
        api.fixtures.TOOL_TEXT=case['wire_output'].removeprefix('<think>\n')
        api.fixtures.fixture_copy(ROOT/'tests/fixtures/tiny-qwen35.gguf',model,True)
        api.TEMPLATE=template
        api.add_template(model)
        with api.server(args.binary.resolve(),model,parallel=1,context=4096,max_tokens=64) as (_,request):
            _,status=api.json_call(request,'/v1/status')
            api.check(status['runtime']['config']['architecture']=='qwen35',str(status))
            checks.append('Actual native Qwen3.5 CPU runtime loads the synthetic checkpoint with the unmodified DR template')
            body={'model':model.name,'messages':[case['request']['messages'][0]],'tools':case['request']['tools'],
                  'max_tokens':1,'temperature':0,'chat_template_kwargs':{'enable_thinking':True,'preserve_thinking':True}}
            code,result=api.json_call(request,'/v1/chat/completions',body)
            api.check(code==200,str(result))
            message=result['choices'][0]['message']
            api.check(result['choices'][0]['finish_reason']=='tool_calls',str(result))
            api.check(message['reasoning_content']==case['expected_reasoning'],str(message))
            call=message['tool_calls'][0]
            api.check(call['function']['name']=='search',str(call))
            api.check(json.loads(call['function']['arguments'])==case['expected_calls'][0]['arguments'],str(call))
            checks.append('Source-rendered XML tool output becomes the exact function name/string arguments plus preserved reasoning')
            body['messages'].append(message)
            body['messages'].append({'role':'tool','tool_call_id':call['id'],'content':'Observed URL: https://example.org/archive'})
            code,context=api.json_call(request,'/api/context',body)
            api.check(code==200 and context['prompt_tokens']>result['usage']['prompt_tokens'],str(context))
            code,continued=api.json_call(request,'/v1/chat/completions',body)
            api.check(code==200,str(continued))
            next_message=continued['choices'][0]['message']
            api.check(next_message['reasoning_content']==message['reasoning_content'],str(continued))
            api.check(next_message['tool_calls'][0]['id']!=call['id'],str(continued))
            checks.append('Returned assistant reasoning/call IDs plus client tool results resume through the real template and native model')
            body['stream']=True
            code,_,raw=request('/v1/chat/completions',body)
            api.check(code==200,str(raw))
            events=api.fixtures.events(raw)
            deltas=[event['choices'][0]['delta'] for event in events if event.get('choices')]
            tool_deltas=[delta for delta in deltas if delta.get('tool_calls')]
            api.check(len(tool_deltas)==1 and tool_deltas[0]['tool_calls'][0]['index']==0,str(events))
            api.check(any(delta.get('reasoning_content')==case['expected_reasoning'] for delta in deltas),str(events))
            checks.append('SSE reports separated reasoning and indexed OpenAI function-call deltas')
            malformed=json.loads(json.dumps(body));malformed.pop('stream');malformed['messages'][-1]['tool_call_id']='orphan'
            api.check(api.json_call(request,'/v1/chat/completions',malformed)[0]==400,'orphan result accepted')
            bad=json.loads(json.dumps(body));bad.pop('stream');bad['chat_template_kwargs']['preserve_thinking']=False
            api.check(api.json_call(request,'/v1/chat/completions',bad)[0]==400,'reasoning-deletion request accepted')
            checks.append('Invalid tool-result IDs and explicit reasoning deletion are rejected')
    result={'schema':'nextora.dr-tulu2.protocol-validation.v1','checks_passed':len(checks),'checks':checks,
            'binary_sha256':hashlib.sha256(args.binary.read_bytes()).hexdigest(),
            'official_template_sha256':hashlib.sha256(template.encode()).hexdigest(),
            'backend':'native Qwen3.5 CPU on synthetic weights',
            'limits':['No pretrained DR-Tulu2 inference or model-quality verification.',
                      'No real tool execution, live search, external client or physical GPU benchmark.',
                      'Pinned GGUF header validation is a separate opt-in test.']}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
