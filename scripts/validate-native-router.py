#!/usr/bin/env python3
"""Exercise native model routing and residency using real synthetic inference.

The fixtures are untrained dense Qwen3 models with deliberately different output
projections. This verifies HTTP, ownership and accounting behaviour, not model
quality, physical-GPU performance or learned task selection.
"""
from __future__ import annotations

import argparse
import contextlib
import concurrent.futures
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time


ROOT = Path(__file__).resolve().parents[1]
KEY = "nextora-router-validation-only"
TEMPLATE = "{% for m in messages %}{{ m.role }}:{{ m.content }}{% endfor %}assistant:"
SHORT_TEMPLATE = "{% for m in messages %}{{ m.content }}{% endfor %}"


def check(value: bool, message: str) -> None:
    if not value:
        raise AssertionError(message)


def make_fixture(destination: Path, output: str, *, context: int = 32768,
                 layers: int = 1, template: str = TEMPLATE) -> dict:
    """Transform only the committed, known F32 dense synthetic checkpoint."""
    source = ROOT / "tests/fixtures/tiny-qwen3.gguf"
    raw = source.read_bytes()
    check(raw[:8] == b"GGUF" + struct.pack("<I", 3), "fixture is not GGUF v3")
    count, metadata_count = struct.unpack_from("<QQ", raw, 8)
    position = 24

    def string() -> str:
        nonlocal position
        length, = struct.unpack_from("<Q", raw, position)
        position += 8
        text = raw[position:position + length].decode()
        position += length
        return text

    def packed(text: str) -> bytes:
        value = text.encode()
        return struct.pack("<Q", len(value)) + value

    def value(kind: int):
        nonlocal position
        if kind == 8:
            return string()
        if kind == 9:
            child, length = struct.unpack_from("<IQ", raw, position)
            position += 12
            return [value(child) for _ in range(length)]
        formats = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
                   6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
        format_string = "<" + formats[kind]
        result, = struct.unpack_from(format_string, raw, position)
        position += struct.calcsize(format_string)
        return result

    entries = []
    architecture = None
    for _ in range(metadata_count):
        start = position
        key = string()
        kind, = struct.unpack_from("<I", raw, position)
        position += 4
        item = value(kind)
        if key == "general.architecture":
            architecture = item
        if key == "qwen3.block_count":
            check(kind == 4 and item == 1, "fixture must initially contain one layer")
            entries.append(packed(key) + struct.pack("<II", 4, layers))
        elif key == "qwen3.context_length":
            entries.append(packed(key) + struct.pack("<II", 4, context))
        else:
            entries.append(raw[start:position])
    check(architecture == "qwen3", "only the dense qwen3 synthetic fixture is allowed")
    entries.append(packed("tokenizer.chat_template") + struct.pack("<I", 8)
                   + packed(template))
    descriptions = []
    for _ in range(count):
        name = string()
        dimensions, = struct.unpack_from("<I", raw, position)
        position += 4
        shape = struct.unpack_from("<" + "Q" * dimensions, raw, position)
        position += dimensions * 8
        kind, offset = struct.unpack_from("<IQ", raw, position)
        position += 12
        check(kind == 0, "only F32 synthetic tensors may be rewritten")
        descriptions.append((name, shape, offset))
    data_start = (position + 31) // 32 * 32
    payload = bytearray()
    rewritten = []
    check(len(output) == 1 and ord(output) < 128, "output must be one ASCII byte")
    for name, shape, offset in descriptions:
        size = math.prod(shape) * 4
        values = raw[data_start + offset:data_start + offset + size]
        check(len(values) == size, "truncated synthetic tensor " + name)
        if name == "output.weight":
            width, vocabulary = shape
            values = b"".join(struct.pack("<" + "f" * width,
                                         *([1.0 if row == ord(output) else 0.0] * width))
                              for row in range(vocabulary))
        names = [name.replace("blk.0.", f"blk.{layer}.", 1)
                 for layer in range(layers)] if name.startswith("blk.0.") else [name]
        for tensor_name in names:
            rewritten.append(packed(tensor_name) + struct.pack("<I", len(shape))
                             + struct.pack("<" + "Q" * len(shape), *shape)
                             + struct.pack("<IQ", 0, len(payload)))
            payload.extend(values)
            payload.extend(bytes(-len(payload) % 32))
    header = b"GGUF" + struct.pack("<IQQ", 3, len(rewritten), len(entries))
    header += b"".join(entries) + b"".join(rewritten)
    result = header + bytes(-len(header) % 32) + payload
    destination.write_bytes(result)
    return {"id": destination.name, "output": output, "layers": layers,
            "declared_context_tokens": context, "bytes": len(result),
            "sha256": hashlib.sha256(result).hexdigest(),
            "source_sha256": hashlib.sha256(raw).hexdigest()}


def body(model: str, **changes) -> dict:
    result = {"model": model, "messages": [{"role": "user", "content": "hello"}],
              "max_tokens": 4, "temperature": 0,
              "chat_template_kwargs": {"enable_thinking": False}}
    result.update(changes)
    return result


class Service:
    def __init__(self, port: int, process: subprocess.Popen):
        self.port = port
        self.process = process

    def request(self, path: str, document: dict | None = None, *,
                auth: bool = True, timeout: float = 30) -> tuple[int, dict, str]:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        headers = {"Authorization": "Bearer " + KEY} if auth else {}
        payload = None
        if document is not None:
            headers["Content-Type"] = "application/json"
            payload = json.dumps(document)
        try:
            connection.request("POST" if document is not None else "GET", path, payload, headers)
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), response.read().decode()
        finally:
            connection.close()

    def json(self, path: str, document: dict | None = None, **options) -> tuple[int, dict]:
        status, _, raw = self.request(path, document, **options)
        return status, json.loads(raw)

    def wait_for(self, predicate, *, seconds: float = 15) -> dict:
        deadline = time.monotonic() + seconds
        latest = None
        while time.monotonic() < deadline:
            check(self.process.poll() is None, "router process exited")
            status, latest = self.json("/v1/status")
            if status == 200 and predicate(latest):
                return latest
            time.sleep(.01)
        raise AssertionError("expected router state was not observed: " + json.dumps(latest))


class Job:
    """A live request whose socket can be cancelled independently of a reader."""
    def __init__(self, service: Service, document: dict):
        self.started_at = time.monotonic()
        self.finished_at = None
        self.done = threading.Event()
        self.raw = bytearray()
        self.error = None
        self.socket = socket.create_connection(("127.0.0.1", service.port), timeout=5)
        self.socket.settimeout(60)
        payload = json.dumps(document).encode()
        headers = (f"POST /v1/chat/completions HTTP/1.1\r\n"
                   f"Host: 127.0.0.1:{service.port}\r\nAuthorization: Bearer {KEY}\r\n"
                   f"Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n"
                   "Connection: close\r\n\r\n").encode()
        self.socket.sendall(headers + payload)

        def read():
            try:
                while chunk := self.socket.recv(65536):
                    self.raw.extend(chunk)
            except OSError as error:
                self.error = str(error)
            finally:
                self.finished_at = time.monotonic()
                self.done.set()
        self.thread = threading.Thread(target=read, daemon=True)
        self.thread.start()

    def cancel(self) -> None:
        with contextlib.suppress(OSError):
            self.socket.shutdown(socket.SHUT_RDWR)
        self.socket.close()
        self.thread.join(5)

    def status(self) -> int | None:
        parts = bytes(self.raw).split(b"\r\n", 1)[0].split()
        return int(parts[1]) if len(parts) > 1 else None


@contextlib.contextmanager
def server(binary: Path, directory: Path, configuration: dict, *, backend: str,
           parallel: int = 2, queue_timeout: int = 5, max_queued: int = 8):
    configuration_path = directory / "router.json"
    configuration_path.write_text(json.dumps(configuration, indent=2) + "\n")
    with socket.socket() as temporary_socket:
        temporary_socket.bind(("127.0.0.1", 0))
        port = temporary_socket.getsockname()[1]
    command = [str(binary), "--threads", "2", "serve", "--models-dir", str(directory),
               "--router-config", str(configuration_path), "--backend", backend,
               "--ctx", "32768", "--max-tokens", "16384", "--parallel", str(parallel),
               "--max-queued", str(max_queued), "--queue-timeout-secs", str(queue_timeout),
               "--ram-margin-mib", "0", "--expert-ram-mib", "0", "--port", str(port),
               "--api-key", KEY]
    if backend == "vulkan":
        command += ["--allow-software-vulkan"]
    with tempfile.TemporaryFile() as log:
        environment = os.environ.copy()
        if backend == "vulkan":
            # Bound llvmpipe worker fan-out in software-driver validation. This
            # does not alter hardware Vulkan execution or the shader equations.
            environment.setdefault("LP_NUM_THREADS", "2")
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=log, env=environment)
        service = Service(port, process)
        try:
            deadline = time.monotonic() + 60
            while True:
                check(process.poll() is None, "router exited during startup")
                try:
                    if service.request("/v1/status")[0] == 200:
                        break
                except (OSError, http.client.HTTPException):
                    pass
                check(time.monotonic() < deadline, "router startup timed out")
                time.sleep(.025)
            yield service
        except BaseException:
            log.seek(0)
            print(log.read().decode(errors="replace"), file=sys.stderr)
            raise
        finally:
            process.terminate()
            try:
                process.wait(10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(10)


def configuration(*, resident: int = 3, parallel: int = 2, **changes) -> dict:
    value = {
        "version": 1, "ram_budget_mib": 1536, "vram_budget_mib": 512,
        "max_resident_models": resident, "max_loading": 1, "max_waiters": 8,
        "idle_timeout_secs": 300,
        "models": [{"id": name, "parallel": parallel}
                   for name in ("a.gguf", "b.gguf", "c.gguf", "failure.gguf")],
        "aliases": {"small": ["a.gguf", "b.gguf"], "writer": ["b.gguf"],
                    "a.gguf": ["b.gguf"]},
        "default_model": "a.gguf",
    }
    value.update(changes)
    return value


def router_status(service: Service) -> dict:
    status, result = service.json("/api/router/status")
    check(status == 200, "router status failed: " + json.dumps(result))
    return result


def model_states(snapshot: dict) -> dict:
    return {item["id"]: item for item in snapshot["models"]}


def response(service: Service, model: str, expected: str, **changes) -> dict:
    status, result = service.json("/v1/chat/completions", body(model, **changes))
    check(status == 200, f"generation for {model} failed: {result}")
    check(result["choices"][0]["message"]["content"] == expected,
          f"wrong model output for {model}: {result}")
    check(result["usage"]["completion_tokens"] == changes.get("max_tokens", 4),
          "incorrect token usage: " + json.dumps(result))
    return result


def stream_events(raw: str) -> list[dict]:
    data = [line[6:] for line in raw.splitlines() if line.startswith("data: ")]
    check(data and data[-1] == "[DONE]", "stream did not terminate normally")
    check(data.count("[DONE]") == 1, "stream repeated its completion marker")
    return [json.loads(item) for item in data[:-1]]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_basic(binary: Path, directory: Path, backend: str, checks: list[str]) -> dict:
    config = configuration(resident=4)
    for model in config["models"]:
        model.update(ctx=256, max_tokens=32)
    with server(binary, directory, config, backend=backend, queue_timeout=30) as service:
        check(service.request("/api/router/status", auth=False)[0] == 401,
              "router status accepted an unauthenticated request")
        check(service.request("/api/router/preload", {"model": "a.gguf"}, auth=False)[0] == 401,
              "router mutation accepted an unauthenticated request")
        checks.append("Router status and preload require Bearer authentication")
        initial = router_status(service)
        check(initial["schema"] == "nextora.router.v1", "unexpected router schema")
        check(initial["resident_models"] == 0 and initial["loading"] == 0,
              "startup unexpectedly loaded models")
        check(all(item["state"] == "unloaded" and item["loads"] == 0
                  for item in initial["models"]), "startup model state is not cold")
        check(service.request("/health")[0] == 200, "all-cold router is not healthy")
        status, models = service.json("/v1/models")
        check(status == 200 and {item["id"] for item in models["data"]}
              == {item["id"] for item in config["models"]}, "incorrect model catalogue")
        checks.append("All-cold startup is healthy and exposes every registered exact model ID")

        for path in ("/api/config", "/api/tuning/start", "/api/hub/download"):
            check(service.request(path, {})[0] == 409,
                  "single-model mutation was not blocked in router mode: " + path)
        checks.append("Conflicting global configuration, tuning and Hub mutations return 409")
        absent = body("a.gguf")
        absent.pop("model")
        check(service.request("/v1/chat/completions", absent)[0] == 400,
              "missing model was silently assigned")
        check(service.request("/v1/chat/completions", body("unregistered"))[0] in (400, 404),
              "unknown model did not return a client error")
        check(service.request("/v1/chat/completions", body("../a.gguf"))[0] in (400, 404),
              "request path traversal was accepted")
        checks.append("Missing, unknown and path-traversal model selections fail without loading")

        result_a = response(service, "a.gguf", "AAAA")
        result_b = response(service, "b.gguf", "BBBB")
        check(result_a["model"] == "a.gguf" and result_b["model"] == "b.gguf",
              "exact requests reported the wrong concrete model")
        status = router_status(service)
        check(status["resident_models"] == 2
              and all(model_states(status)[name]["state"] == "ready"
                      for name in ("a.gguf", "b.gguf")),
              "two models did not remain resident together")
        checks.append("Two distinguishable models load lazily and remain resident; exact IDs override colliding aliases")

        alias = response(service, "writer", "BBBB")
        automatic = response(service, "auto", "AAAA")
        check(alias["model"] == "b.gguf" and automatic["model"] == "a.gguf",
              "alias/default did not identify the actual executing model")
        route = alias.get("routing", {})
        check(route.get("requested_model") == "writer"
              and route.get("selected_model") == "b.gguf",
              "alias route metadata is missing or incorrect: " + json.dumps(alias))
        checks.append("Task aliases and explicit auto default select concrete IDs and report routing")
        code, preview = service.json("/api/context", body("writer"))
        check(code == 200 and preview["model"] == "b.gguf"
              and preview["prompt_tokens"] > 0, "alias context preview used the wrong model")
        checks.append("Context preview uses the resolved model's template and tokenizer")

        code, headers, raw = service.request("/v1/chat/completions", body("writer", stream=True))
        chunks = stream_events(raw)
        text = "".join(item["choices"][0]["delta"].get("content", "")
                       for item in chunks if item.get("choices"))
        check(code == 200 and text == "BBBB"
              and headers.get("Content-Type", "").startswith("text/event-stream"),
              "alias SSE output is incorrect")
        check({item["model"] for item in chunks} == {"b.gguf"}
              and len({item["id"] for item in chunks}) == 1,
              "SSE changed model or response identity")
        checks.append("Alias streaming retains one concrete model and response identity through DONE")

        original = response(service, "a.gguf", "AAAA", cache_salt="router-isolation")
        followup = [{"role": "user", "content": "hello"},
                    {"role": "assistant", "content": "AAAA"},
                    {"role": "user", "content": "next"}]
        other = response(service, "b.gguf", "BBBB", messages=followup,
                         cache_salt="router-isolation")
        reused = response(service, "a.gguf", "AAAA", messages=followup,
                          cache_salt="router-isolation")
        check(other["usage"]["prompt_tokens_details"]["cached_tokens"] == 0,
              "a different model reused another model's prefix state")
        check(reused["usage"]["prompt_tokens_details"]["cached_tokens"]
              == original["usage"]["prompt_tokens"] + 3,
              "same-model executed prefix did not remain reusable")
        checks.append("Identical cache namespaces isolate model state while preserving same-model prefix reuse")

        for prefix in ("/api/router/", "/api/models/"):
            load_path = prefix + ("preload" if prefix == "/api/router/" else "load")
            code, loaded = service.json(load_path, {"model": "c.gguf"})
            check(code == 200 and model_states(router_status(service))["c.gguf"]["state"] == "ready",
                  "explicit preload did not produce a ready model: " + json.dumps(loaded))
            code, unloaded = service.json(prefix + "unload", {"model": "c.gguf"})
            check(code == 200 and model_states(router_status(service))["c.gguf"]["state"] == "unloaded",
                  "explicit unload retained the model: " + json.dumps(unloaded))
        checks.append("Router preload/unload and legacy model-load aliases manage idle residency")

        before = model_states(router_status(service))["c.gguf"]["loads"]
        barrier = threading.Barrier(4)

        def cold_request(_):
            barrier.wait(10)
            return response(service, "c.gguf", "CCCC")

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            replies = list(executor.map(cold_request, range(4)))
        after = model_states(router_status(service))["c.gguf"]
        check(all(item["model"] == "c.gguf" for item in replies)
              and after["loads"] == before + 1,
              "concurrent cold requests created duplicate successful loads")
        checks.append("Four concurrent first-use requests complete with exactly one successful cold load")

        failure = directory / "failure.gguf"
        hidden = failure.with_suffix(".unavailable")
        failure.rename(hidden)
        try:
            code, error = service.json("/v1/chat/completions", body("failure.gguf"))
            check(code in (400, 503), "missing checkpoint did not return a load error: " + json.dumps(error))
            current = router_status(service)
            check(model_states(current)["failure.gguf"]["loads"] == 0,
                  "failed model was published as successfully loaded")
            response(service, "a.gguf", "AAAA")
            response(service, "b.gguf", "BBBB")
        finally:
            hidden.rename(failure)
        checks.append("A checkpoint becoming unavailable fails independently while other resident models still execute")

        final = service.wait_for(lambda data: data["admission"]["active"] == 0
                                 and data["admission"]["queued"] == 0
                                 and data["router"]["waiters"] == 0)
        memory = final["router"]["memory"]
        check(memory["host_reserved_bytes"] <= memory["host_budget_bytes"],
              "aggregate host reservation exceeded its cap")
        check(memory["device_reserved_bytes"] <= memory["device_budget_bytes"],
              "aggregate device reservation exceeded its cap")
        checks.append("Completed requests release waiting credits and aggregate reservations stay within both budgets")
        return final["router"]


def validate_eviction(binary: Path, directory: Path, backend: str, checks: list[str]) -> None:
    config = configuration(resident=2, parallel=1)
    with server(binary, directory, config, backend=backend, parallel=2,
                queue_timeout=30) as service:
        response(service, "a.gguf", "AAAA")
        response(service, "b.gguf", "BBBB")
        response(service, "a.gguf", "AAAA")
        response(service, "c.gguf", "CCCC")
        snapshot = router_status(service)
        states = model_states(snapshot)
        check(snapshot["resident_models"] == 2 and states["a.gguf"]["state"] == "ready"
              and states["c.gguf"]["state"] == "ready" and states["b.gguf"]["state"] == "unloaded",
              "residency pressure did not evict the least-recently-used idle model")
        checks.append("Residency pressure evicts the least-recently-used idle model and respects the resident cap")

        jobs = []
        try:
            active = Job(service, body("a.gguf", max_tokens=16384, stream=True))
            jobs.append(active)
            service.wait_for(lambda data: data["admission"]["active"] == 1)
            check(service.request("/api/router/unload", {"model": "a.gguf"})[0] == 409,
                  "explicit unload interrupted a busy model")
            response(service, "b.gguf", "BBBB")
            states = model_states(router_status(service))
            check(states["a.gguf"]["state"] == "ready" and states["a.gguf"]["active_leases"] == 1
                  and states["c.gguf"]["state"] == "unloaded",
                  "automatic eviction did not protect the active model lease")
            checks.append("Explicit unload refuses a busy model and automatic eviction preserves its active stream")

            waiting = Job(service, body("a.gguf", max_tokens=4, stream=True))
            jobs.append(waiting)
            service.wait_for(lambda data: model_states(data["router"])["a.gguf"]["waiters"] >= 1)
            response(service, "b.gguf", "BBBB")
            waiting.cancel()
            service.wait_for(lambda data: data["router"]["waiters"] == 0
                             and data["admission"]["active"] == 1)
            checks.append("A per-model waiting request does not occupy another model's execution slot and cancellation releases it")
        finally:
            for job in jobs:
                job.cancel()
        service.wait_for(lambda data: data["router"]["active_leases"] == 0
                         and data["router"]["waiters"] == 0
                         and data["admission"]["active"] == 0)
        checks.append("Cancelling the active stream releases its model lease and generation permit")


def validate_deadline(binary: Path, directory: Path, backend: str, checks: list[str]) -> None:
    warm_slot_wait = backend == "vulkan"
    resident_names = ("b.gguf", "c.gguf") if warm_slot_wait else ("a.gguf", "b.gguf")
    config = configuration(resident=2, parallel=1)
    with server(binary, directory, config, backend=backend, parallel=1,
                queue_timeout=10) as service:
        # Preload before timing; shader creation and first-use setup are unrelated
        # to the particular capacity/admission deadline being measured below.
        for name in resident_names:
            for _ in range(3):
                code, detail = service.json("/api/router/preload", {"model": name})
                check(code in (200, 504), "deadline fixture preload failed: " + json.dumps(detail))
                if code == 200:
                    break
            service.wait_for(lambda data, model=name:
                             model_states(data["router"])[model]["state"] == "ready", seconds=60)
        if warm_slot_wait:
            response(service, "b.gguf", "BBBB")
            response(service, "c.gguf", "CCCC")
            warm_snapshot = router_status(service)
            warm_c = model_states(warm_snapshot)["c.gguf"]
        jobs = []
        try:
            first = Job(service, body(resident_names[0], max_tokens=16384, stream=True))
            jobs.append(first)
            service.wait_for(lambda data: data["admission"]["active"] == 1)
            second = Job(service, body(resident_names[1], max_tokens=16384, stream=True))
            jobs.append(second)
            service.wait_for(lambda data: data["admission"]["queued"] == 1
                             and data["router"]["active_leases"] == 2)
            waiting = Job(service, body("c.gguf", max_tokens=4, stream=True))
            jobs.append(waiting)
            if warm_slot_wait:
                service.wait_for(lambda data:
                                 model_states(data["router"])["c.gguf"]["state"] == "ready"
                                 and model_states(data["router"])["c.gguf"]["active_leases"] == 1
                                 and model_states(data["router"])["c.gguf"]["waiters"] == 1
                                 and data["admission"]["active"] == 1
                                 and data["admission"]["queued"] == 1)
            else:
                service.wait_for(lambda data: model_states(data["router"])["c.gguf"]["state"] == "waiting_capacity")
            # Consume half of C's one deadline in its first waiting phase. CPU
            # then releases A so cold C can load and queue behind B. Vulkan keeps
            # B active and cancels the first, globally queued C: the second C
            # moves from its model-slot wait to global admission without waiting
            # for a cold load or cancellation of an inflight GPU operation.
            remaining = waiting.started_at + 5.0 - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
            if warm_slot_wait:
                check(second.status() is None, "C's lease holder must still be globally queued")
                second.cancel()
                transitioned = service.wait_for(lambda data:
                                              model_states(data["router"])["c.gguf"]["state"] == "ready"
                                              and model_states(data["router"])["c.gguf"]["active_leases"] == 1
                                              and model_states(data["router"])["c.gguf"]["waiters"] == 0
                                              and model_states(data["router"])["b.gguf"]["active_leases"] == 1
                                              and data["admission"]["active"] == 1
                                              and data["admission"]["queued"] == 1
                                              and not waiting.done.is_set())["router"]
                check(waiting.status() is None, "timed C completed before entering global admission")
                current_c = model_states(transitioned)["c.gguf"]
                check(current_c["loads"] == warm_c["loads"]
                      and current_c["load_attempts"] == warm_c["load_attempts"]
                      and transitioned["resident_models"] == warm_snapshot["resident_models"] == 2
                      and transitioned["loading"] == 0,
                      "the warm model-slot deadline case unexpectedly changed model residency")
            else:
                first.cancel()
                service.wait_for(lambda data: model_states(data["router"])["c.gguf"]["state"] == "ready"
                                 and data["admission"]["queued"] == 1)
            check(waiting.done.wait(12), "routed request did not finish at its waiting deadline")
            check(waiting.finished_at is not None, "routed request completion timestamp is absent")
            elapsed = waiting.finished_at - waiting.started_at
            check(waiting.status() == 504 and 9.0 <= elapsed < 13.0,
                  f"deadline restarted before global generation admission: status={waiting.status()}, elapsed={elapsed}")
            checks.append("One deadline spans a warm model-slot wait and global generation admission"
                          if warm_slot_wait else
                          "One deadline spans cold capacity waiting, loading and global generation admission")
            service.wait_for(lambda data: data["router"]["waiters"] == 0
                             and data["admission"]["queued"] == 0)
            checks.append("A timed-out routed request releases both registry and generation queue credits")
        finally:
            for job in jobs:
                job.cancel()
        service.wait_for(lambda data: data["router"]["active_leases"] == 0
                         and data["admission"]["active"] == 0)


def validate_budget(binary: Path, directory: Path, backend: str, checks: list[str]) -> None:
    with server(binary, directory, configuration(ram_budget_mib=1), backend=backend,
                queue_timeout=5) as service:
        status, detail = service.json("/v1/chat/completions", body("a.gguf"))
        check(status == 503, "host reservation overcommit was not rejected: " + json.dumps(detail))
        snapshot = service.wait_for(lambda data: data["router"]["loading"] == 0
                                    and data["router"]["waiters"] == 0)["router"]
        check(snapshot["resident_models"] == 0
              and snapshot["memory"]["host_reserved_bytes"] == 0
              and snapshot["memory"]["device_reserved_bytes"] == 0,
              "failed admission leaked reservations")
        checks.append("A model exceeding the shared RAM budget is rejected before residency without leaking reservations")


def validate_memory_eviction(binary: Path, directory: Path, backend: str,
                             checks: list[str], measured: dict) -> None:
    states = model_states(measured)
    reservations = [states[name]["host_reservation_bytes"] for name in ("a.gguf", "b.gguf")]
    mib = 1024 * 1024
    budget_mib = (max(reservations) + mib - 1) // mib
    check(0 < max(reservations) <= budget_mib * mib < sum(reservations),
          "measured host budget must fit either model individually, but not both")
    config = configuration(resident=3, ram_budget_mib=budget_mib)
    for model in config["models"]:
        model.update(ctx=256, max_tokens=32)
    with server(binary, directory, config, backend=backend, queue_timeout=30) as service:
        response(service, "a.gguf", "AAAA")
        response(service, "b.gguf", "BBBB")
        snapshot = router_status(service)
        current = model_states(snapshot)
        memory = snapshot["memory"]
        check(snapshot["resident_models"] == 1
              and current["a.gguf"]["state"] == "unloaded"
              and current["b.gguf"]["state"] == "ready"
              and snapshot["evictions"] >= 1,
              "aggregate host pressure did not evict the idle model despite spare resident slots")
        check(memory["host_reserved_bytes"] <= memory["host_budget_bytes"]
              and memory["device_reserved_bytes"] <= memory["device_budget_bytes"],
              "memory-pressure retry exceeded a shared reservation cap")
        checks.append("Aggregate RAM pressure evicts an idle model with spare resident slots and retries within both budgets")


def validate_cold_waiters(binary: Path, directory: Path, backend: str, checks: list[str]) -> None:
    config = configuration(resident=1, parallel=1, max_waiters=2)
    with server(binary, directory, config, backend=backend, parallel=1,
                queue_timeout=30) as service:
        response(service, "a.gguf", "AAAA")
        jobs = []
        try:
            active = Job(service, body("a.gguf", max_tokens=16384, stream=True))
            jobs.append(active)
            service.wait_for(lambda data: data["admission"]["active"] == 1)
            first = Job(service, body("b.gguf", max_tokens=4, stream=True))
            jobs.append(first)
            service.wait_for(lambda data: model_states(data["router"])["b.gguf"]["state"] == "waiting_capacity")
            second = Job(service, body("b.gguf", max_tokens=4, stream=True))
            jobs.append(second)
            service.wait_for(lambda data: data["router"]["waiters"] == 2)
            code, detail = service.json("/v1/chat/completions", body("c.gguf"))
            check(code == 429, "full cold-load waiter queue accepted another request: " + json.dumps(detail))
            checks.append("Cold-load waiters are separately bounded and overflow returns 429")
            first.cancel()
            service.wait_for(lambda data: data["router"]["waiters"] == 1
                             and model_states(data["router"])["b.gguf"]["waiters"] == 1)
            active.cancel()
            check(second.done.wait(15) and second.status() == 200,
                  "cancelling one coalesced waiter cancelled another request")
            payload = bytes(second.raw).split(b"\r\n\r\n", 1)[1].decode()
            chunks = stream_events(payload)
            text = "".join(item["choices"][0]["delta"].get("content", "")
                           for item in chunks if item.get("choices"))
            state = router_status(service)
            check(text == "BBBB" and model_states(state)["b.gguf"]["loads"] == 1
                  and model_states(state)["b.gguf"]["coalesced_waiters"] >= 1,
                  "the surviving coalesced client did not execute exactly one loaded model")
            checks.append("Cancelling one coalesced cold client preserves the surviving client and one successful load")
            service.wait_for(lambda data: data["router"]["active_leases"] == 0
                             and data["router"]["waiters"] == 0)

            busy = Job(service, body("b.gguf", max_tokens=16384, stream=True))
            jobs.append(busy)
            service.wait_for(lambda data: data["admission"]["active"] == 1)
            abandoned = Job(service, body("c.gguf", max_tokens=4, stream=True))
            jobs.append(abandoned)
            service.wait_for(lambda data: model_states(data["router"])["c.gguf"]["state"] == "waiting_capacity")
            abandoned.cancel()
            snapshot = service.wait_for(lambda data: data["router"]["waiters"] == 0
                                        and data["router"]["loading"] == 0)["router"]
            check(snapshot["waiter_bytes"] == 0 and model_states(snapshot)["c.gguf"]["loads"] == 0
                  and snapshot["abandoned_loads"] >= 1,
                  "a cold plan with no remaining clients retained its waiter or loading credits")
            checks.append("Cancelling the final client before capacity is available abandons the unused load plan")
        finally:
            for job in jobs:
                job.cancel()
        service.wait_for(lambda data: data["router"]["active_leases"] == 0
                         and data["router"]["waiters"] == 0
                         and data["admission"]["active"] == 0)


def validate_invalid_configuration(binary: Path, directory: Path, checks: list[str]) -> None:
    variants = []
    wrong_alias = configuration(aliases={"bad": ["not-registered.gguf"]})
    variants.append(("unregistered alias target", wrong_alias))
    traversal = configuration(models=[{"id": "../a.gguf"}])
    traversal["aliases"] = {}
    traversal.pop("default_model")
    variants.append(("path traversal", traversal))
    variants.append(("zero RAM budget", configuration(ram_budget_mib=0)))
    variants.append(("unsupported schema version", configuration(version=2)))
    variants.append(("unknown configuration option", configuration(unknown_option=True)))
    duplicate = configuration()
    duplicate["models"].append(dict(duplicate["models"][0]))
    variants.append(("duplicate model IDs", duplicate))
    for label, config in variants:
        path = directory / "invalid-router.json"
        path.write_text(json.dumps(config))
        command = [str(binary), "serve", "--models-dir", str(directory),
                   "--router-config", str(path), "--backend", "cpu", "--port", "0",
                   "--parallel", "2", "--ctx", "32768", "--max-tokens", "16384",
                   "--ram-margin-mib", "0"]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=20)
        check(result.returncode != 0, "router accepted " + label)
    checks.append("Invalid registry versions, aliases, traversal, duplicate IDs, zero budgets and unknown fields fail at startup")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "vulkan"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    binary = args.binary.resolve()
    check(binary.is_file(), "native binary does not exist")
    started = time.monotonic()
    checks = []
    fixtures = []
    snapshot = None
    failure = None
    scratch_path = None
    try:
        with tempfile.TemporaryDirectory(prefix="nextora-native-router-") as temporary:
            directory = Path(temporary)
            scratch_path = temporary
            scheduled_layers = 1 if args.backend == "vulkan" else 4
            for name, token, layers in (("a.gguf", "A", scheduled_layers),
                                       ("b.gguf", "B", scheduled_layers),
                                       ("c.gguf", "C", scheduled_layers), ("failure.gguf", "D", 1)):
                fixtures.append(make_fixture(directory / name, token, layers=layers,
                                             template=SHORT_TEMPLATE if args.backend == "vulkan" else TEMPLATE))
            print("Checking registry configuration", flush=True)
            validate_invalid_configuration(binary, directory, checks)
            print("Checking exact/alias requests, streams, cache isolation and cold loading", flush=True)
            snapshot = validate_basic(binary, directory, args.backend, checks)
            print("Checking aggregate RAM-pressure eviction with spare residency slots", flush=True)
            validate_memory_eviction(binary, directory, args.backend, checks, snapshot)
            print("Checking LRU eviction and active request ownership", flush=True)
            validate_eviction(binary, directory, args.backend, checks)
            print("Checking bounded cold waiters and shared-load cancellation", flush=True)
            validate_cold_waiters(binary, directory, args.backend, checks)
            print("Checking one deadline across model-slot and generation admission" if args.backend == "vulkan"
                  else "Checking one deadline across loading and generation admission", flush=True)
            validate_deadline(binary, directory, args.backend, checks)
            print("Checking aggregate memory rejection and rollback", flush=True)
            validate_budget(binary, directory, args.backend, checks)
    except BaseException as error:
        failure = f"{type(error).__name__}: {error}"
        raise
    finally:
        report = {
            "schema": "nextora.validation.router.v1",
            "status": "failed" if failure else "passed", "failure": failure,
            "checks_passed": len(checks), "checks": checks,
            "backend": args.backend, "binary_sha256": sha256(binary),
            "fixtures": fixtures, "resident_snapshot": snapshot,
            "elapsed_seconds": time.monotonic() - started,
            "pretrained_model_quality_tested": False,
            "learned_routing_tested": False,
            "physical_gpu_performance_tested": False,
            "scope": "Actual local HTTP/SSE and native dense Qwen3 execution; synthetic fixtures only",
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(report, indent=2)
        if scratch_path:
            serialized = serialized.replace(scratch_path, "<synthetic-model-directory>")
            serialized = serialized.replace(scratch_path.replace("\\", "\\\\"), "<synthetic-model-directory>")
        args.output.write_text(serialized + "\n")
        print(serialized)


if __name__ == "__main__":
    main()
