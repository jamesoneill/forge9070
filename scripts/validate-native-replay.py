#!/usr/bin/env python3
"""Check greedy replay, cache namespaces, prompt lookup and raw-vector isolation."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("native_api", ROOT/"scripts/validate-native-api.py")
api = importlib.util.module_from_spec(spec)
spec.loader.exec_module(api)


def chat(request, model, text, salt, limit, **extra):
    body = api.body(model.name, messages=[{"role": "user", "content": text}],
                    cache_salt=salt, max_tokens=limit, **extra)
    code, reply = api.json_call(request, "/v1/chat/completions", body)
    api.check(code == 200, reply)
    return reply


def check_replay(binary, folder, checks):
    model = folder/"mixed.gguf"
    api.fixtures.fixture_copy(ROOT/"tests/fixtures/tiny-qwen35.gguf", model, False)
    api.add_template(model)
    with api.server(binary, model, parallel=1, context=512, max_tokens=16,
                    backend=["--cpu", "--recurrent-cache-mib", "1", "--prefill-chunk-tokens", "8"]) as (_, request):
        stem = "alpha beta " * 10
        old = chat(request, model, stem + "first", "thread-a", 1)
        new = chat(request, model, stem + "second", "thread-a", 1)
        cold = chat(request, model, stem + "second", "thread-b", 1)
        api.check(0 < old["timings"]["recurrent_checkpoints"] <= 8, old)
        restored = new["timings"]["recurrent_restored_tokens"]
        api.check(0 < restored < new["usage"]["prompt_tokens"], new)
        api.check(new["timings"]["cached_prompt_tokens"] == restored, new)
        api.check(cold["timings"]["cached_prompt_tokens"] == 0, cold)
        api.check(new["choices"] == cold["choices"], "edited replay differed from cold input")
        checks.append("Qwen3.5 edited prefix and cold replay, including cache namespace isolation")


def check_lookup(binary, folder, checks):
    model = folder/"routed.gguf"
    api.fixtures.fixture_copy(ROOT/"tests/fixtures/tiny-qwen3moe.gguf", model, False)
    api.add_template(model)
    with api.server(binary, model, parallel=1, backend=["--cpu"]) as (_, request):
        baseline = chat(request, model, "Hello", "cold", 24)
        api.check(request("/v1/embeddings", {"model":model.name,"input":"test"})[0] == 404, "opt-in required")
    with api.server(binary, model, parallel=1,
                    backend=["--cpu", "--prompt-lookup", "--hidden-embeddings"]) as (_, request):
        result = chat(request, model, "Hello", "one", 24)
        api.check(result["choices"] == baseline["choices"], result)
        api.check(result["timings"]["prompt_lookup"]["reused_rows"] > 0, result)
        stop = chat(request, model, "Hello", "two", 24, stop=["AAAAA"])
        api.check(stop["choices"][0]["message"]["content"] == "", stop)
        api.check(stop["choices"][0]["finish_reason"] == "stop", stop)
        checks.append("Repeated token proposal, exact greedy baseline and early stop")
        body = {"model": model.name, "input": "Hello"}
        api.check(request("/v1/embeddings", body, auth=False)[0] == 401, "authentication required")
        for bad in [{"input": []}, {"input": ""}, {"model": "missing"}, {"encoding_format": "base64"}]:
            api.check(request("/v1/embeddings", {**body, **bad})[0] == 400, bad)
        code, response = api.json_call(request, "/v1/embeddings", body)
        api.check(code == 200 and response["pooling"] == "last_token_l2", response)
        values = response["data"][0]["embedding"]
        api.check(abs(math.fsum(x*x for x in values) - 1) < 1e-5, "expected unit norm")
        again = chat(request, model, "Hello", "two", 24)
        api.check(again["timings"]["cached_prompt_tokens"] == 0, again)
        api.check(again["choices"] == baseline["choices"], again)
        checks.append("Authenticated unit vectors, input validation and isolation from chat")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    if args.output.suffix.lower() != ".json" or args.output.is_symlink() or (
            args.output.exists() and args.output.samefile(binary)):
        parser.error("choose a JSON report distinct from the executable")
    checks = []
    with tempfile.TemporaryDirectory() as temp:
        check_replay(binary, Path(temp), checks)
        check_lookup(binary, Path(temp), checks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"schema":"nextora.replay.v1", "passed":len(checks),
                                       "checks":checks,"synthetic":True}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
