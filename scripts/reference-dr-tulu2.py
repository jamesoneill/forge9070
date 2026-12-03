#!/usr/bin/env python3
"""Regenerate DR-Tulu2 prompt/tool reference cases with independent Python Jinja2.

Uses pinned local official metadata only. Requires development-only Jinja2 3.1.6;
never downloads weights or imports/executes upstream client/model code.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import jinja2

ROOT=Path(__file__).resolve().parents[1]
FIXTURES=ROOT/'tests/fixtures/dr-tulu2'


def tools():
    return [
        {'type':'function','function':{'name':'search',
         'description':(FIXTURES/'search-description.txt').read_text().strip(),
         'parameters':{'type':'object','properties':{'query':{'type':'string','description':'Focused web search query.'}},'required':['query']}}},
        {'type':'function','function':{'name':'webterminal',
         'description':(FIXTURES/'webterminal-description.txt').read_text().strip(),
         'parameters':{'type':'object','properties':{'command':{'type':'string','description':'A browse command, optionally followed by a pipeline.'}},'required':['command']}}},
    ]


def generate():
    source=(FIXTURES/'chat_template.jinja').read_text()
    env=jinja2.Environment(autoescape=False,extensions=['jinja2.ext.loopcontrols'])
    env.filters['tojson']=lambda value:json.dumps(value,ensure_ascii=False,sort_keys=False)
    def fail(message):raise ValueError(message)
    env.globals['raise_exception']=fail
    template=env.from_string(source)
    definitions=tools()
    cases=[]
    def add(name,messages,thinking=True,definitions=definitions,wire=False):
        request={'model':'dr-tulu2-protocol-fixture','messages':messages,'max_tokens':32,
                 'tools':definitions,'chat_template_kwargs':{'enable_thinking':thinking,'preserve_thinking':True}}
        request=json.loads(json.dumps(request,sort_keys=True))
        normalized=[];pending={}
        for original in request['messages']:
            message=json.loads(json.dumps(original))
            if message['role']=='developer':message['role']='system'
            if isinstance(message.get('content'),list):message['content']=''.join(part['text'] for part in message['content'])
            if message.get('content') is None:message['content']=''
            for call in message.get('tool_calls',[]):
                pending[call['id']]=call['function']['name']
                if isinstance(call['function']['arguments'],str):
                    call['function']['arguments']=json.loads(call['function']['arguments'])
            if message['role']=='tool':message['name']=pending.pop(message['tool_call_id'])
            if message['role']=='system' and normalized and normalized[-1]['role']=='system':
                normalized[-1]['content']+='\n\n'+message['content']
            else:normalized.append(message)
        rendered=template.render(messages=normalized,tools=request['tools'],add_generation_prompt=True,
            enable_thinking=thinking,preserve_thinking=True,add_vision_id=False,bos_token='',eos_token='<|im_end|>')
        case={'name':name,'request':request,'expected':rendered}
        if wire:
            assistant=next(m for m in normalized if m['role']=='assistant')
            marker='<|im_start|>assistant\n'
            text=rendered.split(marker,1)[1].split('<|im_end|>',1)[0]
            case['wire_output']=text
            case['expected_calls']=[call['function'] for call in assistant['tool_calls']]
            case['expected_reasoning']=assistant.get('reasoning_content','')
        cases.append(case)
    def call(name,args,id='c1'):
        return {'id':id,'type':'function','function':{'name':name,'arguments':json.dumps(args,ensure_ascii=False)}}
    user={'role':'user','content':'Research the observatory records.'}
    add('plain_reasoning',[user],definitions=[])
    add('plain_nonreasoning',[user],False,definitions=[])
    add('instruction_roles_and_text_parts',[{'role':'system','content':'Be precise.'},{'role':'developer','content':'Cite inspected sources.'},{'role':'user','content':[{'type':'text','text':'Find '},{'type':'text','text':'café records.'}]}])
    add('official_query_only_tools',[user])
    add('search_output_round_trip',[user,{'role':'assistant','content':'','reasoning_content':'Find primary sources first.','tool_calls':[call('search',{'query':'observatory café <history> "1890"'})]}, {'role':'tool','tool_call_id':'c1','content':'Candidate URL: https://example.org/archive'}],wire=True)
    add('terminal_literal_values',[user,{'role':'assistant','content':'','reasoning_content':'Read the original lines.','tool_calls':[call('webterminal',{'command':"browse https://example.org/archive | rg -n '1890|café'"})]}, {'role':'tool','tool_call_id':'c1','content':'18: The observatory opened in 1890.'}],wire=True)
    add('parallel_tools_and_responses',[user,{'role':'assistant','content':None,'reasoning_content':'Compare two records.','tool_calls':[call('search',{'query':'true'},'a'),call('webterminal',{'command':'1'},'b')]},{'role':'tool','tool_call_id':'a','content':'Candidate one.'},{'role':'tool','tool_call_id':'b','content':'Candidate two.'}],False,wire=True)
    add('active_research_loop_preserves_both_reasoning_steps',[user,
        {'role':'assistant','content':'','reasoning_content':'FIRST_RESEARCH_PLAN','tool_calls':[call('search',{'query':'observatory'},'a')]},
        {'role':'tool','tool_call_id':'a','content':'URL https://example.org/archive'},
        {'role':'assistant','content':'','reasoning_content':'SECOND_RESEARCH_PLAN','tool_calls':[call('webterminal',{'command':'browse https://example.org/archive | head -n 40'},'b')]},
        {'role':'tool','tool_call_id':'b','content':'Opened in 1890.'}])
    add('older_user_query_reasoning_follows_official_template',[{'role':'user','content':'Earlier question.'},{'role':'assistant','content':'Earlier answer.','reasoning_content':'OLD_QUERY_REASONING'},user])
    add('literal_content_reasoning_markup',[user,{'role':'assistant','content':'<think>INLINE_RESEARCH_PLAN</think>\n\n','tool_calls':[call('search',{'query':'archive'})]},{'role':'tool','tool_call_id':'c1','content':'Result.'}])
    result={'source_sha256':hashlib.sha256(source.encode()).hexdigest(),'reference':'Python Jinja2 '+jinja2.__version__,
            'scope':'Original protocol cases rendered with pinned upstream template; no pretrained inference.','cases':cases}
    (FIXTURES/'cases.json').write_bytes((json.dumps(result,ensure_ascii=False,indent=2)+'\n').encode())
    example=ROOT/'examples/dr-tulu2';example.mkdir(parents=True,exist_ok=True)
    prompt=json.loads((FIXTURES/'prompt.json').read_text())['chat_template']
    for message in prompt:message['content']=message['content'].replace('150 total','8 total').replace('{question}','Replace this with your research question.')
    request={'model':'allenai_DR-Tulu2-4B-Q6_K.gguf','messages':prompt,'tools':definitions,'max_tokens':1024,
             'temperature':0,'chat_template_kwargs':{'enable_thinking':True,'preserve_thinking':True}}
    (example/'request.json').write_bytes((json.dumps(request,ensure_ascii=False,indent=2)+'\n').encode())
    print(json.dumps({'cases':len(cases),'template_sha256':result['source_sha256'],'reference':result['reference']}))


if __name__=='__main__':generate()
