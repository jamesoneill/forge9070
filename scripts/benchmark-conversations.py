#!/usr/bin/env python3
"""Measure concurrent synthetic coding chats on a dedicated Nextora loopback server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import secrets
import tempfile
import threading
import time


def require(condition, message):
    if not condition:
        raise ValueError(message)


def count(value):
    require(type(value) is int and value >= 0, "invalid token count or capacity")
    return value


def seconds(value):
    require(type(value) in (float, int) and math.isfinite(value) and value >= 0,
            "invalid native timing")
    return value


class Client:
    def __init__(self, args):
        self.args = args
        self.headers = {"Content-Type": "application/json"}
        if args.auth:
            key = os.getenv("NEXTORA_API_KEY", "")
            require(key.isascii() and key.isprintable() and key.strip(), "invalid NEXTORA_API_KEY")
            self.headers["Authorization"] = "Bearer " + key

    def request(self, path, payload=None):
        # Numeric loopback only. No proxy discovery, redirects or generic URL arguments.
        conn = http.client.HTTPConnection("127.0.0.1", self.args.port, timeout=self.args.timeout)
        try:
            body = json.dumps(payload, ensure_ascii=False).encode() if payload else None
            conn.request("POST" if body else "GET", path, body, self.headers)
            response = conn.getresponse()
            require(response.status == 200, f"{path} returned HTTP {response.status}")
            limit = 8 * 1024 * 1024
            data = response.read(limit + 1)
            require(len(data) <= limit, "oversized server response")
            result = json.loads(data)
            require(isinstance(result, dict), "expected native JSON object")
            return result
        finally:
            conn.close()

    def status(self):
        status = self.request("/v1/status")
        runtime = status["runtime"]
        require(status["model"] == self.args.model and runtime and runtime["engine"] == "nextora-native",
                "use an exact, loaded Nextora model ID on a dedicated single-model server")
        capacity = count(status["admission"]["capacity"])
        require(capacity >= max(self.args.clients), "increase --parallel to match the largest client count")
        backend = runtime["execution"]["backend"]
        require(backend in ("cpu", "vulkan", "vulkan_hybrid"), "unknown execution backend")
        return {"engine": "nextora-native", "backend": backend, "capacity": capacity,
                "model_id_sha256": hashlib.sha256(self.args.model.encode()).hexdigest(),
                "kv_precision": runtime["kv_precision"], "version": runtime["version"]}

    def chat(self, messages, salt, limit, barrier=None, cold=False):
        payload = {"model": self.args.model, "messages": messages, "temperature": 0,
                   "max_tokens": limit, "cache_salt": salt, "stream": False,
                   "chat_template_kwargs": {"enable_thinking": False}}
        if barrier:
            barrier.wait(timeout=30)
        start = time.monotonic()
        reply = self.request("/v1/chat/completions", payload)
        end = time.monotonic()
        require(reply["model"] == self.args.model and reply["object"] == "chat.completion"
                and len(reply["choices"]) == 1, "model or response shape changed")
        choice = reply["choices"][0]
        message, finish = choice["message"], choice["finish_reason"]
        require(message["role"] == "assistant" and isinstance(message["content"], str)
                and isinstance(message.get("reasoning_content", ""), str)
                and set(message) <= {"role", "content", "reasoning_content"}
                and finish in ("stop", "length"), "expected a text completion")
        usage, timings = reply["usage"], reply["timings"]
        prompt, generated = count(usage["prompt_tokens"]), count(usage["completion_tokens"])
        cached = count(usage["prompt_tokens_details"]["cached_tokens"])
        require(0 < prompt and generated <= limit and count(usage["total_tokens"]) == prompt + generated
                and cached == count(timings["cached_prompt_tokens"]) <= prompt
                and (finish != "length" or generated == limit), "inconsistent usage")
        require(not cold or cached == 0, "cache hit in a fresh namespace")
        restored = None
        if "recurrent_restored_tokens" in timings:
            restored = count(timings["recurrent_restored_tokens"])
            require(restored <= cached, "invalid recurrent cache usage")
        metrics = {"prompt_tokens": prompt, "cached_prompt_tokens": cached,
                   "recurrent_restored_tokens": restored, "completion_tokens": generated,
                   "finish": finish, "prefill_seconds": seconds(timings["prefill_seconds"]),
                   "decode_seconds": seconds(timings["decode_seconds"]), "latency_seconds": end - start}
        return message, metrics, start, end


def parity(original, replay):
    require(original[0] == replay[0] and all(original[1][k] == replay[1][k]
            for k in ("prompt_tokens", "completion_tokens", "finish")), "greedy replay mismatch")


def probe(client):
    # With max_tokens=1 the native model retains exactly the prompt, no generated suffix.
    messages = [{"role": "user", "content": "Return the integer 42."}]
    salt = secrets.token_hex(16)
    first = client.chat(messages, salt, 1, cold=True)
    warm = client.chat(messages, salt, 1)
    separate = client.chat(messages, secrets.token_hex(16), 1, cold=True)
    require(warm[1]["cached_prompt_tokens"] == warm[1]["prompt_tokens"], "exact replay missed cache")
    parity(first, warm)
    parity(first, separate)


def coding_prompt(lines, lane, edited):
    code = [f"def step_{i}(x): return x + {i}" for i in range(lines)]
    if edited:
        code[lines // 2] = f"def step_{lines // 2}(x): return x - 1"
    return {"role": "user", "content": "Review these Python helpers.\n" + "\n".join(code)
            + f"\nIn module {lane}, suggest one boundary test. Be brief."}


def run(client, clients):
    args = client.args
    histories = [[coding_prompt(args.lines, i, False)] for i in range(clients)]
    salts = [secrets.token_hex(16) for _ in histories]
    samples, checks = [], []
    wall = 0.0
    edit = args.turns // 2
    with ThreadPoolExecutor(max_workers=clients) as pool:
        for turn in range(args.turns):
            barrier = threading.Barrier(clients)
            if turn:
                for lane, history in enumerate(histories):
                    if turn == edit:
                        history[0] = coding_prompt(args.lines, lane, True)
                    history.append({"role": "user", "content":
                                    f"Give a distinct assertion for step_{(turn + lane) % args.lines}."})
            futures = [pool.submit(client.chat, history, salt, args.max_tokens, barrier, turn == 0)
                       for history, salt in zip(histories, salts)]
            batch = [future.result() for future in futures]
            wall += max(row[3] for row in batch) - min(row[2] for row in batch)
            for lane, result in enumerate(batch):
                if turn in (edit, args.turns - 1):
                    checks.append((list(histories[lane]), result))
                histories[lane].append(result[0])
                samples.append({"turn": turn + 1, "lane": lane + 1, "edited": turn == edit, **result[1]})
    # Replay after measurement so validation traffic cannot evict a live conversation.
    for messages, original in checks:
        parity(original, client.chat(messages, secrets.token_hex(16), args.max_tokens, cold=True))
    generated = sum(s["completion_tokens"] for s in samples)
    require(wall > 0 and generated > 0, "no measured completion work")
    latency = sorted(s["latency_seconds"] for s in samples)
    return {"clients": clients, "samples": samples, "cold_replays_passed": len(checks),
            "measured_batch_seconds": wall, "completion_tokens_per_wall_second": generated / wall,
            "p95_request_seconds": latency[math.ceil(.95 * len(samples)) - 1],
            "prefill_tokens_executed": sum(s["prompt_tokens"] - s["cached_prompt_tokens"] for s in samples),
            "zero_reuse_after_first_turn": sum(s["turn"] > 1 and not s["cached_prompt_tokens"] for s in samples)}


def benchmark(args):
    client = Client(args)
    status = client.status()
    probe(client)
    runs = [run(client, clients) for clients in args.clients]
    require(client.status() == status, "runtime changed during benchmark")
    return {"schema": "nextora.conversations.v1", "runtime": status, "namespace_probe_passed": True,
            "turns": args.turns, "lines": args.lines, "max_tokens": args.max_tokens, "runs": runs,
            "scope": "Client concurrency and end-to-end batch throughput. Server overlap is unverified."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="exact loaded ID from /v1/models")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--port", type=int, default=9070)
    parser.add_argument("--auth", action="store_true", help="send NEXTORA_API_KEY to loopback")
    parser.add_argument("--clients", nargs="+", type=int, choices=(1, 2, 4), default=[1, 2, 4])
    parser.add_argument("--turns", type=int, default=8)
    parser.add_argument("--lines", type=int, default=64)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    if not (args.model.strip() and 1 <= args.port <= 65535 and 1 <= args.timeout <= 86400
            and 3 <= args.turns <= 128 and 2 <= args.lines <= 8192 and 1 <= args.max_tokens <= 2048
            and args.clients == sorted(set(args.clients))):
        parser.error("invalid model, port, timeout, workload or ordered client counts")
    try:
        report = benchmark(args)
    except (OSError, http.client.HTTPException, threading.BrokenBarrierError, KeyError,
            IndexError, TypeError, OverflowError, RecursionError, UnicodeError, json.JSONDecodeError) as exc:
        raise SystemExit("Server or protocol failure: " + type(exc).__name__) from None
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        temp = Path(directory) / "report.json"
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(args.output)


if __name__ == "__main__":
    main()
