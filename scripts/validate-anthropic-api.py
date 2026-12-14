#!/usr/bin/env python3
"""Check text/tool Anthropic subset using actual synthetic native inference."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time
import importlib.util
import sys

ROOT = Path(__file__).resolve().parents[1]
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

api = load("anthropic_native_api", ROOT / "scripts/validate-native-api.py")
checks = []
def assert_check(value, message):
    if not value: raise AssertionError(message)
def passed(label): checks.append(label)

def stream_events(request, body):
    status, headers, raw = request("/v1/messages", {**body, "stream": True})
    assert_check(status == 200 and headers.get("Content-Type", "").startswith("text/event-stream"), raw)
    assert_check(raw.endswith("\n\n") and "data: [DONE]" not in raw, raw)
    events = []
    for frame in raw[:-2].split("\n\n"):
        event, data = frame.split("\ndata: ", 1)
        payload = json.loads(data)
        assert_check(event == "event: " + payload["type"], frame)
        events.append(payload)
    first = events[0]
    assert_check(first["type"] == "message_start" and first["message"]["content"] == [], first)
    assert_check(first["message"]["model"] == body["model"] and first["message"]["id"], first)
    assert_check(first["message"]["usage"]["input_tokens"] > 0, first)
    return events


def check_end(events, count, reason, stop=None):
    assert_check(events[-2] == {"type":"message_delta",
        "delta":{"stop_reason":reason,"stop_sequence":stop},
        "usage":{"output_tokens":count}}, events)
    assert_check(events[-1] == {"type":"message_stop"}, events)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args=p.parse_args()
    binary=args.binary.resolve()
    started=time.monotonic()
    with tempfile.TemporaryDirectory(prefix="nextora-anthropic-") as td:
        model=Path(td)/"tiny.gguf"
        source=ROOT/"tests/fixtures/tiny-qwen3moe.gguf"
        api.fixtures.fixture_copy(source, model, False)
        api.add_template(model)
        tool_model=Path(td)/"tools.gguf"
        api.fixtures.fixture_copy(source, tool_model, True)
        api.add_template(tool_model)
        with api.server(binary, model) as (_, request):
            body={"model":"tiny.gguf","max_tokens":4,"stream":False,
                  "messages":[{"role":"user","content":"Hello"}]}
            code, response = api.json_call(request, "/v1/messages", body)
            assert_check(code==200, str(response))
            assert_check(response["type"]=="message" and response["role"]=="assistant", str(response))
            assert_check(response["content"]==[{"type":"text","text":"AAAA"}], str(response))
            assert_check(response["stop_reason"]=="max_tokens" and response["usage"]["output_tokens"]==4,str(response))
            passed("Real native synthetic inference translated to Anthropic Messages")
            events=stream_events(request, {**body,"max_tokens":24})
            assert_check(events[1] == {"type":"content_block_start","index":0,
                                      "content_block":{"type":"text","text":""}},events)
            deltas=events[2:-3]
            assert_check(len(deltas)>1 and all(e["type"]=="content_block_delta"
                         and e["index"]==0 and e["delta"]["type"]=="text_delta" for e in deltas), events)
            assert_check("".join(e["delta"]["text"] for e in deltas)=="A"*24,events)
            assert_check(events[-3]=={"type":"content_block_stop","index":0},events)
            check_end(events,24,"max_tokens")
            passed("Incremental text deltas reconstruct the exact response and token count")
            stopped={**body,"stop_sequences":["AA"]}
            events=stream_events(request,stopped)
            assert_check(len(events)==3,events)
            check_end(events,2,"stop_sequence","AA")
            status, reply=api.json_call(request,"/v1/messages",stopped)
            assert_check(status==200 and reply["stop_reason"]=="stop_sequence"
                         and reply["stop_sequence"]=="AA" and reply["content"]==[],reply)
            passed("JSON and SSE withhold stop sequences and report the matched string")
            status, _, raw=request("/v1/chat/completions",{**body,"stream":True})
            assert_check(status==200 and api.fixtures.events(raw) and "event: " not in raw,raw)
            passed("Chat Completions retains its native event framing")
            assert_check(request("/v1/messages",body,auth=False)[0]==401,"Anonymous Messages request succeeded")
            assert_check(request("/v1/messages",body,content_type="text/plain")[0]==400,"Invalid content type accepted")
            passed("Existing bearer authentication and JSON content-type checks apply")
            for changes in [
                {"stream":"true"},
                {"thinking":{"type":"enabled","budget_tokens":128}},
                {"top_k":10},
                {"tool_choice":{"type":"any"}},
                {"messages":[{"role":"user","content":[{"type":"image","source":{}}]}]},
                {"messages":[{"role":"assistant","content":[{"type":"thinking","thinking":"x"}]}]},
                {"tools":[{"name":"f","input_schema":{},"eager_input_streaming":True}]},
            ]:
                payload={**body,"stream":True,**changes}
                code,reply=api.json_call(request,"/v1/messages",payload)
                assert_check(code==400,(changes,reply))
            passed("Malformed stream flags, thinking, images and unsupported controls fail before SSE")
            tool={
                **body,
                "messages":[
                    {"role":"user","content":"Read code"},
                    {"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"read_file","input":{"path":"main.rs"}}]},
                    {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"source text"}]},
                ],
                "tools":[{"name":"read_file","input_schema":{"type":"object"}}],
            }
            code, reply=api.json_call(request,"/v1/messages",tool)
            assert_check(code==200,(code,reply))
            passed("Function tool use/result turns preserve IDs through native chat")
            broken=json.loads(json.dumps(tool))
            broken["messages"][2]["content"][0]["tool_use_id"]="missing"
            code,_=api.json_call(request,"/v1/messages",broken)
            assert_check(code==400,"Unmatched tool result accepted")
            passed("Orphaned tool results reject before inference")
            code,reply=api.json_call(request,"/api/models/load",{"model":tool_model.name})
            assert_check(code==200,reply)
            func=api.fixtures.TOOL["function"]
            call_body={**body,"model":tool_model.name,"max_tokens":1,
                       "tools":[{"name":func["name"],"input_schema":func["parameters"]}]}
            events=stream_events(request,call_body)
            assert_check(len(events)==6,events)
            start,delta,end=events[1:4]
            block=start["content_block"]
            assert_check(start["type"]=="content_block_start" and start["index"]==0
                         and block["type"]=="tool_use" and block["name"]=="read_file"
                         and block["id"] and block["input"]=={},events)
            assert_check(delta["type"]=="content_block_delta" and delta["index"]==0
                         and delta["delta"]["type"]=="input_json_delta",events)
            tool_input=json.loads(delta["delta"]["partial_json"])
            assert_check(tool_input=={"path":"src/main.rs"},events)
            assert_check(end=={"type":"content_block_stop","index":0},events)
            check_end(events,1,"tool_use")
            followup={**call_body,"messages":[*body["messages"],
                {"role":"assistant","content":[{**block,"input":tool_input}]},
                {"role":"user","content":[{"type":"tool_result","tool_use_id":block["id"],
                                           "content":"fn main() {}"}]}]}
            code,reply=api.json_call(request,"/v1/messages",followup)
            assert_check(code==200 and reply["stop_reason"]=="tool_use",reply)
            passed("Generated tool arguments and IDs round-trip through a streamed call and result")
            events=stream_events(request,{**call_body,"tools":[{"name":"other","input_schema":{}}]})
            assert_check(len(events)==2 and events[-1]["type"]=="error"
                         and events[-1]["error"]["type"]=="api_error",events)
            passed("An unavailable generated tool produces a terminal error without an action")
    result={"schema":"nextora.anthropic-validation.v1","passed":len(checks),
            "checks":checks,"seconds":round(time.monotonic()-started,3),
            "binary_sha256":hashlib.sha256(binary.read_bytes()).hexdigest(),
            "limitations":["Synthetic CPU only; no pretrained quality claim",
                           "No images, extended thinking, eager tool arguments or full Claude Code validation"]}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
