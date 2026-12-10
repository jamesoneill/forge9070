#!/usr/bin/env python3
"""Inspect and measure a complete local qwen4exp text checkpoint at fixed token occupancy."""
import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile


class InvalidEvidence(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise InvalidEvidence(message)


def count(value):
    require(type(value) is int and value > 0, "invalid count")
    return value


def positive(value):
    require(type(value) in (int, float) and math.isfinite(value) and value > 0, "invalid timing")
    return value


def sha256_stream(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def shard_paths(first):
    match = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.gguf", first.name)
    if not match:
        return [first]
    prefix, ordinal, total = match.groups()
    require(ordinal == "00001" and 1 <= int(total) <= 1024, "supply the first GGUF shard")
    return [first.with_name(f"{prefix}-{i:05}-of-{total}.gguf") for i in range(1, int(total) + 1)]


def snapshot(files):
    result = []
    for path in files:
        stat = path.stat()
        require(path.is_file() and stat.st_size > 0, "input must be a nonempty file")
        result.append((stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns))
    require(len({item[:2] for item in result}) == len(files), "inputs must be distinct")
    return result


def protect(output, files):
    require(output.suffix.lower() == ".json" and not output.is_symlink(), "choose a regular JSON output")
    if output.exists():
        require(output.is_file() and not any(output.samefile(f) for f in files),
                "output must be separate from every input")


def execute(args, action, ctx, *extra, prompt=None):
    cmd = [str(args.binary), action, "--model", str(args.model), "--ctx", str(ctx), *extra]
    result = subprocess.run(cmd, input=prompt, capture_output=True, timeout=args.timeout_seconds)
    require(result.returncode == 0, f"{action} exited {result.returncode}")
    doc = json.loads(result.stdout)
    require(isinstance(doc, dict) and doc["engine"] == "nextora-native", "unexpected native report")
    return doc


def check_fit(doc, args, ctx, requests, size):
    require(doc["schema"] == "nextora.model_fit.v1" and doc["architecture"] == "qwen4exp"
            and doc["native_text_architecture_supported"] is True and args.backend in doc["native_backends"]
            and doc["model_file_name"] == args.model.name
            and doc["hypothetical_file_quantizations"]["current_mapped_file_bytes"] == size
            and count(doc["requested_context_tokens"]) == ctx and count(doc["active_request_slots"]) == requests
            and count(doc["gpu"]["nominal_capacity_bytes"]) == args.target_vram_mib * 1024**2,
            "model-fit evidence does not match the workload")
    field = "host_gpu_state_reserve_plan" if args.backend == "vulkan" else "host_cpu_state_reserve_plan"
    plan = doc[field]
    require(plan["status"] == "planned" and count(plan["details"]["state_slots"]) == requests,
            "state reservation unavailable")
    return {"state_reserve_bytes": count(plan["details"]["state_reserve_bytes"]),
            "advisory_gpu_ceiling_bytes": count(doc["gpu"]["advisory_nextora_owned_allocation_ceiling_bytes"])}


def check_backend(runtime, backend):
    policy, execution = runtime["backend_selection"], runtime["execution"]
    expected = "vulkan_hybrid" if backend == "hybrid" else backend
    require(policy["requested"] == policy["selected"] == backend and policy["automatic"] is False
            and execution["backend"] == expected, "unexpected backend or fallback")
    if backend == "hybrid":
        stats = execution["statistics"]
        require(stats["software"] is False and count(stats["gpu_projection_calls"]) > 0,
                "missing hardware projection evidence")
    if backend == "vulkan":
        adapter = execution["adapter"]
        name = adapter["name"]
        require(isinstance(name, str) and name.strip() and adapter["software"] is False
                and adapter["type"] != "CPU"
                and not any(x in name.lower() for x in ("llvmpipe", "lavapipe", "swiftshader")),
                "software or unknown Vulkan adapter")
        return {k: adapter[k] for k in ("name", "vendor_id", "device_id", "vulkan_version", "type")}
    return None


def check_bench(doc, args, ctx, requests, shards, size):
    runtime = doc["runtime"]
    require(doc["model_config"]["architecture"] == "qwen4exp" and Path(doc["model"]) == args.model
            and [Path(p) for p in runtime["shards"]] == shards
            and count(doc["model_file_bytes"]) == count(runtime["mapped_weight_bytes"]) == size,
            "checkpoint identity changed")
    prompt = count(doc["prompt_tokens_per_request"])
    steps = count(doc["decode_steps_per_request"])
    require(prompt == count(doc["bench_prompt_tokens"]) and steps == args.decode_steps
            and prompt + steps == ctx == count(doc["model_config"]["context_length"])
            and count(doc["concurrent_requests"]) == count(runtime["host_memory_plan"]["state_slots"]) == requests
            and count(doc["repetitions"]) == args.reps and count(doc["warmup_iterations_excluded"]) == args.warmup,
            "unexpected workload or context occupancy")
    adapter = check_backend(runtime, args.backend)
    require(doc["identical_greedy_checksums"] is True and len(doc["samples"]) == args.reps,
            "invalid repetition evidence")
    checksums, prefill, decode, times = set(), [], [], []
    for sample in doc["samples"]:
        values, durations = sample["greedy_checksum"], sample["request_decode_completion_seconds"]
        require(isinstance(values, list) and isinstance(durations, list) and len(values) == len(durations) == requests,
                "missing per-request evidence")
        for value in values:
            require(type(value) is int and 0 <= value < 2**64, "invalid checksum")
            checksums.add(value)
        prefill.append(prompt * requests / positive(sample["prefill_seconds"]))
        decode.append(steps * requests / positive(sample["decode_seconds"]))
        times.extend(positive(t) for t in durations)
    require(len(checksums) == 1, "inconsistent greedy checksums")
    rates = {"median_aggregate_prefill_tokens_per_second": statistics.median(prefill),
             "median_aggregate_decode_steps_per_second": statistics.median(decode),
             "p95_request_decode_completion_seconds": sorted(times)[math.ceil(.95 * len(times)) - 1]}
    for key, computed in rates.items():
        require(math.isclose(positive(doc[key]), computed, rel_tol=1e-8), "invalid timing summary")
    identity = {"backend": runtime["execution"]["backend"], "adapter": adapter,
                "engine_version": doc["engine_version"], "worker_threads": count(doc["worker_threads"])}
    return identity, {"prompt_tokens_per_request": prompt, "decode_steps_per_request": steps,
                      "final_tokens_per_request": prompt + steps, "greedy_checksum_hex": f"{checksums.pop():016x}",
                      "state_reserve_bytes": count(runtime["host_memory_plan"]["state_reserve_bytes"]), **rates}


def sweep(args, shards, stamps, prompt, report):
    report["phase"] = "inspect"
    inspect = execute(args, "inspect", args.contexts[0])
    require(inspect["config"]["architecture"] == "qwen4exp" and inspect["qwen38"]["text_only"] is True,
            "expected the native qwen4exp text architecture")
    require(count(inspect["config"]["context_length"]) == args.contexts[0]
            and count(inspect["config"]["training_context_length"]) >= max(args.contexts),
            "unsupported checkpoint context")
    size = sum(stamp[2] for stamp in stamps[2:])
    require(Path(inspect["model"]) == args.model and [Path(p) for p in inspect["shards"]] == shards
            and count(inspect["weight_file_bytes"]) == size, "unexpected GGUF shard set")
    report["inspect"] = {"architecture": "qwen4exp", "training_context": inspect["config"]["training_context_length"],
                         "mapped_bytes": size}
    report["phase"] = "fingerprint"
    report["executable_sha256"] = sha256_stream(args.binary)
    report["checkpoint"] = [{"ordinal": i, "bytes": stamps[i + 1][2], "sha256": sha256_stream(path)}
                            for i, path in enumerate(shards, 1)]
    for ctx in args.contexts:
        checksum = None
        for n in args.requests:
            report["phase"] = f"model-fit ctx={ctx} requests={n}"
            fit = execute(args, "model-fit", ctx, "--requests", str(n), "--target-vram-mib", str(args.target_vram_mib))
            plan = check_fit(fit, args, ctx, n, size)
            report["phase"] = f"bench ctx={ctx} requests={n}"
            result = execute(args, "bench", ctx, "--backend", args.backend, "--requests", str(n),
                             "--prompt", "-", "--bench-prompt-tokens", str(ctx - args.decode_steps),
                             "--decode-steps", str(args.decode_steps), "--reps", str(args.reps),
                             "--warmup", str(args.warmup), prompt=prompt)
            identity, metrics = check_bench(result, args, ctx, n, shards, size)
            require(report.setdefault("runtime", identity) == identity, "runtime or adapter changed")
            require(checksum is None or checksum == metrics["greedy_checksum_hex"], "greedy result changed with concurrency")
            checksum = metrics["greedy_checksum_hex"]
            report["runs"].append({"ctx": ctx, "requests": n, "model_fit": plan, **metrics})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True, help="Local GGUF or first shard")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prompt-file", type=Path, required=True)
    p.add_argument("--backend", choices=("cpu", "vulkan", "hybrid"), default="vulkan")
    p.add_argument("--contexts", type=int, nargs="+", default=[4096, 32768])
    p.add_argument("--requests", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--decode-steps", type=int, default=128)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--target-vram-mib", type=int, default=16384)
    p.add_argument("--timeout-seconds", type=int, default=3600)
    args = p.parse_args()
    if not (args.contexts == sorted(set(args.contexts)) and 128 <= min(args.contexts)
            and max(args.contexts) <= 1048576 and args.requests == sorted(set(args.requests))
            and 1 <= min(args.requests) <= max(args.requests) <= 4
            and 1 <= args.decode_steps < min(args.contexts) and args.decode_steps <= 4096
            and 1 <= args.reps <= 100 and 1 <= args.warmup <= 20
            and 1 <= args.target_vram_mib < 2**44 and 1 <= args.timeout_seconds <= 86400):
        p.error("invalid benchmark settings or unordered matrix")
    try:
        args.binary, args.model = args.binary.resolve(strict=True), args.model.absolute()
        shards = shard_paths(args.model)
        files = [args.binary, args.prompt_file, *shards]
        stamps = snapshot(files)
        protect(args.output, files)
        with args.prompt_file.open("rb") as source:
            prompt = source.read(128 * 1024 + 1)
        require(len(prompt) <= 128 * 1024 and prompt.decode("utf-8").strip(), "expected nonempty UTF-8 text up to 128 KiB")
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    report = {"schema": "nextora.qwen4-benchmark.v2", "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
              "backend_requested": args.backend, "target_vram_mib": args.target_vram_mib, "repetitions": args.reps,
              "warmup": args.warmup, "prompt_sha256": hashlib.sha256(prompt).hexdigest(), "passed": False,
              "scope": "qwen4exp fixed-step text execution only", "quality_verified": False, "runs": []}
    try:
        sweep(args, shards, stamps, prompt, report)
        report["phase"] = "verify-inputs"
        require(snapshot(files) == stamps, "input changed during measurement")
        report.update(passed=True, phase="complete")
    except InvalidEvidence as exc:
        report["error"] = str(exc)
    except subprocess.TimeoutExpired:
        report["error"] = "native command timed out"
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        report["error"] = "invalid native response or input: " + type(exc).__name__
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        temp = Path(directory) / "report.json"
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        protect(args.output, files)
        temp.replace(args.output)
    print(json.dumps({"passed": report["passed"], "phase": report["phase"], "measurements": len(report["runs"])}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
