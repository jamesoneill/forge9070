#!/usr/bin/env python3
"""Compare two Nextora performance-lab reports for Windows and WSL2 on RX 9070 XT."""
import argparse
import importlib.util
import json
import math
from pathlib import Path, PureWindowsPath
import re
import statistics

spec = importlib.util.spec_from_file_location("lab", Path(__file__).with_name("benchmark-backends.py"))
lab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lab)
require = lab.require

NATIVE_FIELDS = ("prompt_tokens", "decode_steps", "native_context_capacity", "threads", "kv_precision", "reps")
PHASES = ("prefill", "decode")


def digest(value):
    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "missing or invalid SHA-256")
    return value


def radeon(name):
    require(isinstance(name, str) and re.search(r"\bRX\s*9070\s*XT\b", name, re.I)
            and not re.search("software|llvmpipe|lavapipe|swiftshader|cpu", name, re.I),
            "expected hardware RX 9070 XT")


def rocm(report):
    """Only include complete, validated synthetic ROCm measurements for this host."""
    rows = [r for r in report["external_runs"] if r["backend"] == "rocm"]
    if not rows:
        require("rocm" not in report["executables"], "missing requested ROCm samples")
        return None
    digest(report["executables"]["rocm"]["sha256"])
    w = report["workload"]
    rounds = w["external_rounds"]
    require(type(rounds) is int and 1 <= rounds <= 10 and len(rows) == rounds * 2,
            "incomplete ROCm measurements")
    samples = {phase: [] for phase in PHASES}
    first = rows[0]["raw"]
    device = first["devices"]
    require(re.fullmatch(r"(?:ROCm|HIP)\d+", device), "wrong ROCm device")
    expected = {(i, p) for i in range(1, rounds + 1) for p in PHASES}
    for row in rows:
        phase, raw = row["phase"], row["raw"]
        key = row["round"], phase
        require(key in expected and row["engine"] == "llama.cpp", "wrong or duplicate ROCm run")
        expected.remove(key)
        radeon(raw["gpu_info"])
        for field in ("build_commit", "gpu_info", "model_type", "model_size", "model_n_params"):
            require(raw[field] == first[field], "changed ROCm " + field)
        validated = lab.validate_llama([raw], "rocm", device, phase, w["prompt_tokens"], w["decode_steps"],
                                       w["reps"], w["threads"], w["batch"], w["ubatch"],
                                       w["external_flash_attention"])
        samples[phase].extend(validated["samples_tokens_per_second"])
    return {"engine": "llama.cpp", "backend": "rocm", "build_commit": first["build_commit"],
            "device": device, "rounds": rounds, "gpu_info": first["gpu_info"],
            "median_tokens_per_second": {p: statistics.median(samples[p]) for p in PHASES}}


def inspect(report, host):
    require(report["schema"] == "nextora.performance_lab.v1", "wrong report schema")
    os_info = report["host"]
    if host == "windows":
        require(os_info["os"] == "Windows", "expected native Windows")
    else:
        require(os_info["os"] == "Linux" and re.search(r"\bWSL2\b", os_info["release"], re.I),
                "expected a Linux kernel release identifying WSL2")
    require(os_info["architecture"].lower() in ("x86_64", "amd64"), "expected x86-64")
    w = {field: report["workload"][field] for field in NATIVE_FIELDS}
    require(w["kv_precision"] == "f32" and all(type(v) is int and v > 0 for k, v in w.items()
            if k != "kv_precision") and 3 <= w["reps"] <= 100 and w["threads"] <= 1024
            and w["prompt_tokens"] + w["decode_steps"] <= w["native_context_capacity"] <= 1048576,
            "invalid native workload")
    requests = report["workload"].get("concurrent_requests", 1)
    target = report["workload"].get("bench_prompt_tokens")
    require(type(requests) is int and 1 <= requests <= 4, "invalid concurrency")
    require(target is None or (type(target) is int and target == w["prompt_tokens"]), "invalid prompt occupancy")
    w.update(concurrent_requests=requests, bench_prompt_tokens=target)
    native = report["native"]
    require(isinstance(native, dict), "missing native run")
    raw = native["raw"]
    validated = lab.validate_native(raw, "vulkan", w["decode_steps"], w["reps"],
                                    w["native_context_capacity"], w["threads"], requests)
    require(native == validated and validated["prompt_tokens"] == w["prompt_tokens"],
            "inconsistent native report")
    require(raw["warmup_iterations_excluded"] == 1 and raw["bench_prompt_tokens"] == target
            and 0 <= validated["greedy_checksum"] < 2**64, "unexpected native benchmark mode")
    runtime = raw["runtime"]
    adapter = validated["adapter"]
    require(isinstance(adapter, dict) and adapter["software"] is False and adapter["vendor_id"] == 0x1002
            and adapter["type"] != "CPU" and type(adapter["device_id"]) is int and adapter["device_id"] > 0,
            "missing hardware AMD Vulkan adapter")
    radeon(adapter["name"])
    require(adapter["kv_precision"] == runtime["kv_precision"] == "F32"
            and adapter["fast_math"] is False, "expected standard F32 Vulkan KV and default math")
    shards = report["model"]["shards"]
    names = [s["filename"] for s in shards]
    require(names and len(set(names)) == len(names) and
            names == [PureWindowsPath(name).name for name in runtime["shards"]]
            and names[0] == PureWindowsPath(raw["model"]).name, "wrong native shard list")
    require(all(type(s["bytes"]) is int and s["bytes"] > 0 for s in shards)
            and sum(s["bytes"] for s in shards) == raw["model_file_bytes"], "wrong mapped model size")
    require(isinstance(raw["engine_version"], str) and raw["engine_version"], "missing engine version")
    for sample in raw["samples"]:
        for phase, units in (("prefill", "tokens"), ("decode", "steps")):
            count = w["prompt_tokens" if phase == "prefill" else "decode_steps"]
            expected = count * requests / lab.positive(sample[phase + "_seconds"], phase + " duration")
            rate = sample[f"aggregate_{phase}_{units}_per_second"]
            require(math.isclose(rate, expected, rel_tol=1e-8), "inconsistent native " + phase + " rate")
    identity = {"workload": w, "prompt_sha256": digest(report["prompt_sha256"]),
                "model_shards": [{"sha256": digest(s["sha256"]), "bytes": s["bytes"]} for s in shards],
                "engine_version": raw["engine_version"], "model_config": raw["model_config"],
                "device_id": adapter["device_id"], "kv_placement": adapter["kv_placement"],
                "greedy_checksum_hex": f'{validated["greedy_checksum"]:016x}'}
    details = {"host": os_info, "adapter": adapter["name"], "vulkan_version": adapter["vulkan_version"],
               "driver_note": report["driver_note"], "binary_sha256": digest(report["executables"]["nextora"]["sha256"])}
    if "driver_version_raw" in adapter:
        details["driver_version_raw"] = adapter["driver_version_raw"]
    return identity, details, validated["rates"]


def compare(windows, wsl2):
    identity, left, a = inspect(windows, "windows")
    other, right, b = inspect(wsl2, "wsl2")
    for key in identity:
        require(identity[key] == other[key], "unmatched " + key)
    phases = {}
    for phase in PHASES:
        x, y = (rates[phase]["median_tokens_per_second"] for rates in (a, b))
        phases[phase] = {"unit": "tokens/s" if phase == "prefill" else "steps/s",
                         "windows_median": x, "wsl2_median": y,
                         "wsl2_over_windows": lab.positive(y / x, "rate ratio")}
    return {"schema": "nextora.radeon_hosts.v1", "matched": identity,
            "windows": left, "wsl2": right, "native_vulkan": phases,
            "separate_llama_cpp_rocm_synthetic": {"windows": rocm(windows), "wsl2": rocm(wsl2)},
            "same_physical_device_verified": False, "same_source_revision_verified": False,
            "output_quality_verified": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("windows", "wsl2", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args(argv)
    paths = (args.windows, args.wsl2)
    lab.protect_output(args.output, paths)
    try:
        result = compare(*(json.loads(path.read_text(encoding="utf-8")) for path in paths))
        lab.save_new_report(args.output, result)
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f"incomplete or malformed evidence: {exc}") from exc
    print(args.output)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        raise SystemExit(str(error)) from error
