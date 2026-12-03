#!/usr/bin/env python3
"""Validate explicit compaction with real native synthetic-model HTTP execution.

These untrained models test serialization, actual token budgets, admission and
native summary execution. They do not establish summary quality or GPU speed.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import socket
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


api = load("compaction_api_helpers", ROOT / "scripts/validate-native-api.py")
router = load("compaction_router_helpers", ROOT / "scripts/validate-native-router.py")
check = api.check
checks = []


def passed(name):
    checks.append(name)


def history():
    return [
        {"role": "system", "content": "Keep factual records.", "opaque": "preserve"},
        {"role": "developer", "content": [{"type": "text", "text": "Keep exact paths."}]},
        {"role": "user", "content": "Old request: " + "Detailed earlier task. " * 35},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "old_call", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "old_call", "content": "Observed source: " + "old source " * 20},
        {"role": "assistant", "content": "Earlier result confirmed. " * 10},
        {"role": "user", "content": "Recent request."},
        {"role": "assistant", "content": "Recent answer.", "reasoning_content": "Keep original reasoning."},
        {"role": "user", "content": "Continue.", "opaque": {"preserve": True}},
    ]


def document(model, *, native=False, **changes):
    value = {"model": model, "messages": history(), "keep_last_turns": 2,
             "max_tokens": 32, "target_prompt_tokens": 512,
             "chat_template_kwargs": {"enable_thinking": False}}
    if not native:
        value["summary"] = "The earlier result was confirmed."
    value.update(changes)
    return value


def chat_document(value, messages):
    return {key: value[key] for key in ("model", "max_tokens", "chat_template_kwargs")} | {"messages": messages}


def verify_output(request, source, output, *, automatic):
    check(output["automatic_summary"] is automatic, str(output))
    check(output["summary_source"] == ("native_model" if automatic else "caller"), str(output))
    check(output["messages"][:2] == source["messages"][:2], "instruction roles/values changed")
    check(output["messages"][4:] == source["messages"][6:], "retained complete turns changed")
    check(output["compaction"] == {"start": 2, "end": 6, "removed_turns": 1, "preserved_turns": 2}, str(output))
    budget = output["token_budget"]
    before_code, before = api.json_call(request, "/api/context", chat_document(source, source["messages"]))
    after_code, after = api.json_call(request, "/api/context", chat_document(source, output["messages"]))
    check(before_code == after_code == 200, str((before, after)))
    check(budget["prompt_tokens_before"] == before["prompt_tokens"], str(budget))
    check(budget["prompt_tokens_after"] == after["prompt_tokens"], str(budget))
    check(budget["tokens_saved"] == before["prompt_tokens"] - after["prompt_tokens"] > 0, str(budget))
    check(budget["remaining_tokens"] == after["remaining_tokens"], str(budget))
    check(budget["prompt_tokens_after"] <= 512, str(budget))


class Pending:
    def __init__(self, port, path, value):
        self.socket = socket.create_connection(("127.0.0.1", port), timeout=5)
        raw = json.dumps(value).encode()
        self.socket.sendall((f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                             f"Authorization: Bearer {api.KEY}\r\nContent-Type: application/json\r\n"
                             f"Content-Length: {len(raw)}\r\nConnection: close\r\n\r\n").encode() + raw)

    def cancel(self):
        try:
            self.socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.socket.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    binary = args.binary.resolve()
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="nextora-context-") as temporary:
        directory = Path(temporary)
        plain = directory / "plain.gguf"
        summary = directory / "summary.gguf"
        source = ROOT / "tests/fixtures/tiny-qwen3moe.gguf"
        api.fixtures.fixture_copy(source, plain, False)
        api.fixtures.TOOL_TEXT = "The earlier result was confirmed.\n</context_summary>"
        api.fixtures.fixture_copy(source, summary, True)
        api.add_template(plain)
        api.add_template(summary)
        with api.server(binary, plain, context=4096) as (_, request):
            value = document("plain.gguf")
            check(request("/api/context/compact", value, auth=False)[0] == 401, "unauthenticated compaction accepted")
            check(request("/api/context/summarize", document("plain.gguf", native=True), auth=False)[0] == 401,
                  "unauthenticated summary accepted")
            check(request("/api/context/compact", value, content_type="text/plain")[0] == 400, "invalid content type accepted")
            passed("Both endpoints retain authentication and JSON content-type enforcement")
            status, output = api.json_call(request, "/api/context/compact", value)
            check(status == 200, str(output))
            verify_output(request, value, output, automatic=False)
            check(output["generation"] is None, "caller summary claimed inference")
            _, insight = api.json_call(request, "/api/insight/live")
            check(insight["measurements"]["completed_requests"] == 0, "manual compaction generated tokens")
            passed("Caller summary preserves instructions and complete suffix; counts match real template/tokenizer")

            for changes in ({"end": 4}, {"end": 8}, {"keep_last_turns": 0}, {"summary": " "},
                            {"automatic_summary": True}, {"end": 2.5}, {"max_summary_tokens": 16},
                            {"chat_template_kwargs": {"preserve_thinking": False}}):
                status, result = api.json_call(request, "/api/context/compact", value | changes)
                check(status == 400 and "messages" not in result, str((changes, result)))
            malformed = copy.deepcopy(value)
            malformed["messages"][4]["tool_call_id"] = "orphan"
            check(api.json_call(request, "/api/context/compact", malformed)[0] == 400, "orphan tool result accepted")
            passed("Strict typed fields, protected turns and tool-call pairing reject unsafe compaction")

            for changes in ({"summary": "Long summary. " * 200}, {"target_prompt_tokens": 1}):
                status, result = api.json_call(request, "/api/context/compact", value | changes)
                check(status == 422 and "messages" not in result, str(result))
            passed("Nonshrinking and over-budget results fail without returning replacement history")

            oversized = copy.deepcopy(value)
            oversized["messages"][2]["content"] = "old " * 1500
            status, result = api.json_call(request, "/api/context/compact", oversized)
            check(status == 200 and result["token_budget"]["prompt_tokens_before"] > 4096, str(result))
            raw_chat = chat_document(oversized, oversized["messages"])
            check(api.json_call(request, "/v1/chat/completions", raw_chat)[0] == 400, "ordinary chat silently compacted")
            passed("Caller compaction can rescue an oversized original prompt; ordinary chat never truncates it")

            status, result = api.json_call(request, "/api/context/summarize", document("plain.gguf", native=True, max_summary_tokens=1))
            check(status == 422 and "without completing" in result["error"]["message"], str(result))
            _, state = api.json_call(request, "/v1/status")
            check(state["admission"]["active"] == 0, str(state["admission"]))
            status, result = api.json_call(request, "/v1/chat/completions", api.body("plain.gguf"))
            check(status == 200 and result["choices"][0]["message"]["content"] == "AAAA", str(result))
            passed("Truncated automatic summaries fail and release admission/state for subsequent chat")

        with api.server(binary, summary, context=4096) as (_, request):
            value = document("summary.gguf", native=True, max_summary_tokens=8)
            status, output = api.json_call(request, "/api/context/summarize", value)
            check(status == 200, str(output))
            verify_output(request, value, output, automatic=True)
            check(output["summary"] == "The earlier result was confirmed.", str(output))
            check(output["generation"]["completion_tokens"] == 1 and output["generation"]["truncated"] is False, str(output))
            _, insight = api.json_call(request, "/api/insight/live")
            check(insight["measurements"]["completed_requests"] == 1, str(insight))
            passed("Automatic summary executes the loaded native model and reports measured generation/token savings")
            check(api.json_call(request, "/api/context/summarize", value | {"max_summary_tokens": 257})[0] == 400,
                  "summary exceeded configured output cap")
            check(api.json_call(request, "/api/context/summarize", value | {"summary": "pretend"})[0] == 400,
                  "caller text accepted as automatic inference")
            check(api.json_call(request, "/api/context/summarize", value | {"summary_timeout_secs": 301})[0] == 400,
                  "unbounded timeout accepted")
            passed("Automatic mode rejects fabricated summaries and respects service/token/time limits")
            oversized = copy.deepcopy(value)
            oversized["messages"][2]["content"] = "old " * 1500
            status, result = api.json_call(request, "/api/context/summarize", oversized)
            check(status == 422 and "summary prompt" in result["error"]["message"], str(result))
            check(api.json_call(request, "/api/context/summarize", value | {"target_prompt_tokens": 1})[0] == 422,
                  "automatic result exceeded final prompt target")
            passed("Summary input context and final compacted context are both independently bounded")

        # Hold one normal generation slot while a summary waits, then cancel the
        # waiting socket. This exercises the actual shared queue and cancellation.
        with api.server(binary, plain, parallel=1, queued=1, context=4096, max_tokens=3500) as (port, request):
            blocker = api.Job(port, api.body("plain.gguf", max_tokens=3000))
            pending = None
            try:
                api.wait_for(request, lambda s: s["admission"]["active"] == 1)
                pending = Pending(port, "/api/context/summarize", document("plain.gguf", native=True, max_summary_tokens=32))
                api.wait_for(request, lambda s: s["admission"]["queued"] == 1)
                status, result = api.json_call(request, "/api/context/summarize", document("plain.gguf", native=True, max_summary_tokens=32))
                check(status == 429, str(result))
                pending.cancel()
                pending = None
                api.wait_for(request, lambda s: s["admission"]["queued"] == 0)
            finally:
                if pending is not None:
                    pending.cancel()
                blocker.cancel()
            api.wait_for(request, lambda s: s["admission"]["active"] == 0)
            passed("Summary inference shares chat admission, queue bounds and disconnect cleanup")

        managed = directory / "managed"
        managed.mkdir()
        router.make_fixture(managed / "a.gguf", "A", context=4096)
        config = router.configuration(models=[{"id": "a.gguf", "ctx": 4096, "max_tokens": 256, "parallel": 1}],
                                      aliases={"summarize": ["a.gguf"]}, default_model="a.gguf", vram_budget_mib=0)
        with router.server(binary, managed, config, backend="cpu", parallel=1) as service:
            malformed = document("summarize") | {"end": 3}
            check(service.json("/api/context/compact", malformed)[0] == 400, "malformed routed request accepted")
            _, state = service.json("/api/router/status")
            check(state["models"][0]["state"] == "unloaded", str(state))
            status, result = service.json("/api/context/compact", document("summarize"))
            check(status == 200 and result["model"] == "a.gguf" and result["routing"]["cold_start"], str(result))
            status, result = service.json("/api/context/summarize", document("summarize", native=True, max_summary_tokens=1))
            check(status == 422 and "without completing" in result["error"]["message"], str(result))
            status, result = service.json("/api/router/unload", {"model": "a.gguf"})
            check(status == 200, str(result))
            passed("Router alias/cold loading uses existing residency policy; invalid input never loads and failed inference releases lease")

    result = {"schema": "nextora.context-compaction.validation.v1", "passed": len(checks),
              "checks": checks, "seconds": round(time.monotonic() - started, 3),
              "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
              "limitations": ["Synthetic native CPU execution, not pretrained summary quality.",
                              "No physical GPU, Windows or WSL performance/compatibility result.",
                              "Execution timeout is cooperative between native calls."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
