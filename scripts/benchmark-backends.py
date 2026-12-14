#!/usr/bin/env python3
"""Compare native Nextora and optional, separately built llama.cpp backends.

External tools never load or serve a Nextora model. Only matched external
ROCm/Vulkan synthetic workloads produce ratios; native generation is greedy.
See docs/PERFORMANCE-LAB.md for provenance and interpretation.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import tempfile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive(value, name):
    require(not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and value > 0, "invalid " + name)
    return float(value)


def fingerprint(path):
    path = Path(path).resolve(strict=True)
    require(path.is_file() and path.stat().st_size > 0, "empty/non-file input: " + str(path))
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    after = path.stat()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
            "input changed while hashing: " + path.name)
    return {"filename": path.name, "bytes": after.st_size, "sha256": digest.hexdigest()}, after


def model_shards(path):
    match = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.gguf", path.name)
    if not match:
        return [path]
    prefix, index, count = match.groups()
    count = int(count)
    require(int(index) == 1 and 1 <= count <= 1024, "select the first standard GGUF shard")
    shards = [path.with_name(f"{prefix}-{i:05}-of-{count:05}.gguf").resolve(strict=True)
              for i in range(1, count + 1)]
    require(len(set(shards)) == count, "GGUF shards alias one another")
    for i, left in enumerate(shards):
        require(not any(os.path.samefile(left, right) for right in shards[:i]),
                "GGUF shards alias one another")
    return shards


def protect_output(output, inputs):
    require(not output.exists() and not output.is_symlink(),
            "report already exists; choose a new output filename")
    for path in inputs:
        require(output.resolve() != path.resolve(), "report aliases an input")


def save_new_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=".nextora-lab-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        # Atomic publication on the same filesystem, without replacing a writer.
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def run_json(command, timeout, input_text=None):
    # Binary stdin preserves the same UTF-8 bytes on Windows and Linux.
    result = subprocess.run(command, input=input_text.encode("utf-8") if input_text is not None else None,
                            capture_output=True, timeout=timeout, check=False)
    require(result.returncode == 0,
            Path(command[0]).name + " failed: " + result.stderr[-3000:].decode("utf-8", errors="replace"))
    require(len(result.stdout) <= 16 * 1024 * 1024, "oversized benchmark response")
    def reject_constant(value):
        raise ValueError("non-finite JSON constant " + value)
    return json.loads(result.stdout, parse_constant=reject_constant)


def validate_native(raw, backend, steps, reps, ctx, threads, requests=1):
    require(isinstance(raw, dict) and raw.get("engine") == "nextora-native",
            "unexpected native engine")
    require(raw.get("identical_greedy_checksums") is True, "native determinism gate failed")
    require(type(requests) is int and 1 <= requests <= 4 and type(raw.get("concurrent_requests")) is int
            and raw["concurrent_requests"] == requests and raw.get("repetitions") == reps,
            "native workload changed")
    require(raw.get("decode_steps_per_request") == steps, "native decode length changed")
    require(raw.get("model_config", {}).get("context_length") == ctx, "native context changed")
    require(raw.get("worker_threads") == threads, "native thread count changed")
    execution = raw.get("runtime", {}).get("execution", {})
    require(execution.get("backend") == backend, "native backend changed")
    samples = raw.get("samples", [])
    require(isinstance(samples, list) and len(samples) == reps, "missing native samples")
    checksums = [sample.get("greedy_checksum") for sample in samples]
    require(all(isinstance(x, list) and len(x) == requests
                and all(type(v) is int and 0 <= v < 2**64 and v == x[0] for v in x) for x in checksums)
            and all(x == checksums[0] for x in checksums), "native checksums disagree")
    rates = {}
    for phase in ("prefill", "decode"):
        field = "aggregate_prefill_tokens_per_second" if phase == "prefill" else "aggregate_decode_steps_per_second"
        values = [positive(sample.get(field), "native " + field) for sample in samples]
        rates[phase] = {"samples_tokens_per_second": values, "median_tokens_per_second": statistics.median(values)}
    prompt_tokens = raw.get("prompt_tokens_per_request")
    require(type(prompt_tokens) is int and prompt_tokens > 0, "invalid native prompt length")
    return {"engine": "nextora-native", "backend": backend, "prompt_tokens": prompt_tokens,
            "greedy_checksum": checksums[0][0], "rates": rates,
            "adapter": execution.get("adapter"), "raw": raw}


def validate_llama(raw, backend, device, phase, prompt_tokens, steps, reps, threads, batch, ubatch,
                   flash_attention="off"):
    require(isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], dict),
            "expected exactly one llama-bench workload")
    row = raw[0]
    expected = {"n_prompt": prompt_tokens if phase == "prefill" else 0,
                "n_gen": 0 if phase == "prefill" else steps,
                "n_depth": 0 if phase == "prefill" else prompt_tokens,
                "n_threads": threads, "n_batch": batch, "n_ubatch": ubatch,
                "type_k": "f32", "type_v": "f32", "n_gpu_layers": 999}
    for key, value in expected.items():
        require(row.get(key) == value, "llama-bench changed " + key)
    require(row.get("flash_attn") == {"off": 0, "on": 1}[flash_attention],
            "llama-bench changed requested Flash Attention mode")
    for key in ("no_kv_offload", "n_cpu_moe", "embeddings", "no_op_offload"):
        require(row.get(key) == 0, "llama-bench changed the requested execution mode: " + key)
    require(row.get("devices") == device, "llama-bench did not report the explicitly selected device")
    enabled = str(row.get("backends", "")).lower()
    require(("vulkan" in enabled) if backend == "vulkan" else ("hip" in enabled or "rocm" in enabled),
            "llama-bench does not report the requested backend")
    require(isinstance(row.get("build_commit"), str) and re.fullmatch(r"[0-9a-fA-F]{7,40}", row["build_commit"]),
            "llama-bench build commit missing")
    require(isinstance(row.get("gpu_info"), str) and bool(row["gpu_info"]), "llama-bench GPU identity missing")
    require(not any(word in row["gpu_info"].lower() for word in ("llvmpipe", "lavapipe", "swiftshader")),
            "external GPU baselines must use hardware")
    rates = row.get("samples_ts", [])
    require(isinstance(rates, list) and len(rates) == reps, "missing llama-bench timing samples")
    rates = [positive(value, "llama sample") for value in rates]
    durations = row.get("samples_ns", [])
    require(isinstance(durations, list) and len(durations) == reps, "missing llama timing durations")
    token_count = prompt_tokens if phase == "prefill" else steps
    for rate, duration in zip(rates, durations):
        expected_rate = token_count * 1e9 / positive(duration, "llama duration")
        require(abs(rate - expected_rate) <= max(0.02, expected_rate * 0.002),
                "llama rate and duration disagree")
    return {"engine": "llama.cpp", "backend": backend, "phase": phase,
            "median_tokens_per_second": statistics.median(rates), "samples_tokens_per_second": rates,
            "raw": row}


MATCH_FIELDS = ("build_commit", "model_type", "model_size", "model_n_params", "gpu_info", "cpu_info",
                "n_prompt", "n_gen", "n_depth", "n_batch", "n_ubatch", "n_threads",
                "type_k", "type_v", "n_gpu_layers", "n_cpu_moe", "flash_attn",
                "no_kv_offload", "split_mode", "tensor_split", "tensor_buft_overrides",
                "cpu_mask", "cpu_strict", "poll", "no_host", "repack", "fit_target", "fit_min_ctx",
                "main_gpu", "load_mode", "lazy_mode", "embeddings", "no_op_offload")


def compare_external(runs):
    comparisons = []
    for phase in ("prefill", "decode"):
        left = [r for r in runs if r["backend"] == "vulkan" and r["phase"] == phase]
        right = [r for r in runs if r["backend"] == "rocm" and r["phase"] == phase]
        if not left or not right:
            continue
        reasons = []
        if sorted(r["round"] for r in left) != sorted(r["round"] for r in right):
            reasons.append("backend rounds differ")
        baseline = left[0]["raw"]
        for key in MATCH_FIELDS:
            rows = left + right
            if any(key not in r["raw"] for r in rows):
                reasons.append("missing comparable field: " + key)
            elif any(r["raw"][key] != baseline[key] for r in rows):
                reasons.append("mismatched comparable field: " + key)
        vulkan = statistics.median([v for r in left for v in r["samples_tokens_per_second"]])
        rocm = statistics.median([v for r in right for v in r["samples_tokens_per_second"]])
        comparisons.append({"phase": phase, "eligible": not reasons, "reasons": reasons,
                            "rocm_over_vulkan_rate_ratio": rocm / vulkan if not reasons else None,
                            "vulkan_median_tokens_per_second": vulkan,
                            "rocm_median_tokens_per_second": rocm,
                            "same_physical_device_verified": False,
                            "output_quality_verified": False})
    return comparisons


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--nextora", type=Path)
    parser.add_argument("--nextora-backend", choices=("cpu", "vulkan"), default="vulkan")
    parser.add_argument("--nextora-device", type=int)
    parser.add_argument("--allow-software-vulkan", action="store_true", help="native correctness tests only")
    parser.add_argument("--llama-vulkan", type=Path)
    parser.add_argument("--llama-vulkan-device", default="Vulkan0")
    parser.add_argument("--llama-rocm", type=Path)
    parser.add_argument("--llama-rocm-device", default="ROCm0")
    parser.add_argument("--prompt-file", type=Path, help="required for native runs; text is never saved in the report")
    parser.add_argument("--prompt-tokens", type=int, default=512, help="external-only prompt size; native uses actual token count")
    parser.add_argument("--ctx", type=int, default=4096)
    parser.add_argument("--decode-steps", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--ubatch", type=int, default=512)
    parser.add_argument("--external-flash-attention", choices=("off", "on"), default="off")
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=2, help="rotates external backend order each round")
    parser.add_argument("--timeout-seconds", type=int, default=3600)
    parser.add_argument("--model-revision", default="unreported", help="optional source revision; SHA256 is always recorded")
    parser.add_argument("--driver-note", default="unreported", help="installed driver/ROCm version for the test record")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    require(any((args.nextora, args.llama_vulkan, args.llama_rocm)), "select at least one benchmark binary")
    require(3 <= args.reps <= 100 and 1 <= args.rounds <= 10, "reps must be 3..100; rounds 1..10")
    require(1 <= args.threads <= 1024 and 1 <= args.ubatch <= args.batch <= 65536, "invalid thread/batch sizes")
    require(1 <= args.timeout_seconds <= 86400 and 1 <= args.decode_steps < args.ctx <= 1048576,
            "invalid timeout/context/decode sizes")
    require(1 <= args.prompt_tokens <= 1048576, "invalid prompt size")
    require(not args.nextora or args.prompt_file, "--nextora requires --prompt-file")
    require(args.nextora_device is None or args.nextora_device >= 0, "device index cannot be negative")
    require(args.nextora_backend != "cpu" or (args.nextora_device is None and not args.allow_software_vulkan),
            "Vulkan device options conflict with native CPU")
    require(re.fullmatch(r"Vulkan\d+", args.llama_vulkan_device) is not None, "choose one explicit Vulkan device")
    require(re.fullmatch(r"(?:ROCm|HIP)\d+", args.llama_rocm_device) is not None, "choose one explicit HIP/ROCm device")
    return args


def main(argv=None):
    args = parse_args(argv)
    model = args.model.resolve(strict=True)
    shards = model_shards(model)
    binaries = {name: path.resolve(strict=True) for name, path in
                (("nextora", args.nextora), ("vulkan", args.llama_vulkan), ("rocm", args.llama_rocm)) if path}
    inputs = shards + list(binaries.values()) + ([args.prompt_file.resolve(strict=True)] if args.prompt_file else [])
    protect_output(args.output, inputs)
    snapshots, identities = {}, {}
    for path in inputs:
        identities[path], snapshots[path] = fingerprint(path)
    prompt = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else None
    require(prompt is None or 0 < len(prompt.encode("utf-8")) <= 1024 * 1024, "prompt must be 1 byte..1 MiB")
    report = {"schema": "nextora.performance_lab.v1", "created_utc": datetime.now(timezone.utc).isoformat(),
              "host": {"os": platform.system(), "release": platform.release(), "architecture": platform.machine()},
              "model": {"shards": [identities[path] for path in shards], "source_revision": args.model_revision},
              "executables": {name: identities[path] for name, path in binaries.items()},
              "driver_note": args.driver_note, "driver_note_independently_verified": False,
              "native": None, "external_runs": [], "run_order": [],
              "native_vs_llama_rate_ratio": None,
              "comparison_scope": "Only matched llama-bench ROCm/Vulkan workloads yield ratios. Native uses raw text and greedy sampling; llama-bench uses synthetic tokens without sampling.",
              "pretrained_quality_verified": False, "prompt_text_exported": False, "no_telemetry_upload": True}
    prompt_tokens = args.prompt_tokens
    if args.nextora:
        report["prompt_sha256"] = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        command = [str(binaries["nextora"]), "bench", "--model", str(model), "--backend", args.nextora_backend,
                   "--prompt", "-", "--ctx", str(args.ctx), "--decode-steps", str(args.decode_steps),
                   "--threads", str(args.threads), "--reps", str(args.reps), "--warmup", "1", "--requests", "1"]
        if args.nextora_device is not None:
            command += ["--device", str(args.nextora_device)]
        if args.allow_software_vulkan:
            command.append("--allow-software-vulkan")
        print("Running native Nextora (load and warmup excluded)", file=sys.stderr)
        raw = run_json(command, args.timeout_seconds, prompt)
        report["native"] = validate_native(raw, args.nextora_backend, args.decode_steps, args.reps, args.ctx, args.threads)
        actual_shards = [Path(path).resolve(strict=True) for path in raw["runtime"]["shards"]]
        require(set(actual_shards) == set(shards), "native resolved an unexpected shard set")
        prompt_tokens = report["native"]["prompt_tokens"]
        report["run_order"].append("nextora")
    require(prompt_tokens + args.decode_steps <= args.ctx, "prompt plus decode exceeds context")
    report["workload"] = {"prompt_tokens": prompt_tokens, "decode_steps": args.decode_steps,
                          "native_context_capacity": args.ctx, "llama_decode_depth": prompt_tokens,
                          "threads": args.threads, "kv_precision": "f32", "reps": args.reps,
                          "external_rounds": args.rounds, "batch": args.batch, "ubatch": args.ubatch,
                          "external_flash_attention": args.external_flash_attention}
    external = [backend for backend in ("vulkan", "rocm") if backend in binaries]
    for round_index in range(args.rounds):
        order = external[round_index % len(external):] + external[:round_index % len(external)] if external else []
        for backend in order:
            device = getattr(args, "llama_" + backend + "_device")
            for phase in ("prefill", "decode"):
                command = [str(binaries[backend]), "-m", str(model), "-dev", device, "-ngl", "999",
                           "-ctk", "f32", "-ctv", "f32", "-fa", args.external_flash_attention, "-t", str(args.threads),
                           "-b", str(args.batch), "-ub", str(args.ubatch), "-r", str(args.reps), "-o", "json",
                           "-p", str(prompt_tokens if phase == "prefill" else 0),
                           "-n", str(args.decode_steps if phase == "decode" else 0),
                           "-d", str(prompt_tokens if phase == "decode" else 0)]
                print(f"Running external llama.cpp {backend}, {phase}, round {round_index + 1}", file=sys.stderr)
                raw = run_json(command, args.timeout_seconds)
                record = validate_llama(raw, backend, device, phase, prompt_tokens, args.decode_steps,
                                        args.reps, args.threads, args.batch, args.ubatch,
                                        args.external_flash_attention)
                record["round"] = round_index + 1
                report["external_runs"].append(record)
                report["run_order"].append(f"{backend}:{phase}:{round_index + 1}")
    for path, before in snapshots.items():
        after = path.stat()
        require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
                "input changed during benchmark: " + path.name)
    report["external_comparison"] = compare_external(report["external_runs"])
    save_new_report(args.output, report)
    print(json.dumps({"report": str(args.output), "external_comparison": report["external_comparison"]}, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, subprocess.TimeoutExpired) as error:
        raise SystemExit(str(error)) from error
