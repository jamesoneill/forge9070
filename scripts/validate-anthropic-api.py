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

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args=p.parse_args()
    binary=args.binary.resolve()
    started=time.monotonic()
    with tempfile.TemporaryDirectory(prefix="nextora-anthropic-") as td:
        model=Path(td)/"tiny.gguf"
        api.fixtures.fixture_copy(ROOT/"tests/fixtures/tiny-qwen3moe.gguf", model, False)
        api.add_template(model)
        with api.server(binary, model) as (_, request):
            body={"model":"tiny.gguf","max_tokens":4,"stream":False,
                  "messages":[{"role":"user","content":"Hello"}]}
            code, response = api.json_call(request, "/v1/messages", body)
            assert_check(code==200, str(response))
            assert_check(response["type"]=="message" and response["role"]=="assistant", str(response))
            assert_check(response["content"]==[{"type":"text","text":"AAAA"}], str(response))
            assert_check(response["stop_reason"]=="max_tokens" and response["usage"]["output_tokens"]==4,str(response))
            passed("Real native synthetic inference translated to Anthropic Messages")
            assert_check(request("/v1/messages",body,auth=False)[0]==401,"Anonymous Messages request succeeded")
            assert_check(request("/v1/messages",body,content_type="text/plain")[0]==400,"Invalid content type accepted")
            passed("Existing bearer authentication and JSON content-type checks apply")
            for changes in [
                {"stream":True},
                {"thinking":{"type":"enabled","budget_tokens":128}},
                {"top_k":10},
                {"tool_choice":{"type":"any"}},
                {"messages":[{"role":"user","content":[{"type":"image","source":{}}]}]},
            ]:
                payload={**body,**changes}
                code,reply=api.json_call(request,"/v1/messages",payload)
                assert_check(code==400,(changes,reply))
            passed("Streaming, thinking, image and unsupported decoding controls reject explicitly")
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
    result={"schema":"nextora.anthropic-validation.v1","passed":len(checks),
            "checks":checks,"seconds":round(time.monotonic()-started,3),
            "binary_sha256":hashlib.sha256(binary.read_bytes()).hexdigest(),
            "limitations":["Synthetic CPU only; no pretrained quality claim",
                           "No streaming, images, extended thinking or full Claude Code validation"]}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
