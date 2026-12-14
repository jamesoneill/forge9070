#!/usr/bin/env python3
"""Capture an occupied-context Vulkan grid or compare its two host reports offline."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("radeon", ROOT / "scripts/compare-radeon-hosts.py")
radeon = importlib.util.module_from_spec(spec)
spec.loader.exec_module(radeon)
lab, require = radeon.lab, radeon.require
CONTEXTS = (4096, 8192, 16384, 32768, 65536)
SLOTS = (1, 4)
SCHEMA = "nextora.radeon_grid.v1"
FIXTURE_SHA256 = "a5c3df3b15a2d24017176a8d5ff742c5d8ca537aef599933bf2d6147392deba7"


def adapter_identity(raw, device):
    execution = raw["runtime"]["execution"]
    adapter = execution["adapter"]
    radeon.radeon(adapter["name"])
    require(execution["backend"] == "vulkan" and adapter["software"] is False
            and adapter["type"] == "DISCRETE_GPU" and adapter["vendor_id"] == 0x1002
            and type(adapter["index"]) is int and adapter["index"] == device
            and type(adapter["device_id"]) is int and adapter["device_id"] > 0
            and type(adapter["driver_version_raw"]) is int and 0 < adapter["driver_version_raw"] < 2**32
            and adapter["fast_math"] is False and adapter["kv_precision"] == "F32",
            "expected the selected physical Radeon Vulkan device with driver evidence")
    return {k: adapter[k] for k in ("index", "device_id", "name", "driver_version_raw", "vulkan_version")}


def preflight(binary, fixture, device, timeout):
    raw = lab.run_json([str(binary), "generate", "--model", str(fixture), "--backend", "vulkan",
                        "--device", str(device), "--ctx", "32", "--prompt", "A",
                        "--max-tokens", "4", "--json"], timeout)
    require(raw["engine"] == "nextora-native" and Path(raw["model"]).resolve() == fixture
            and raw["text"] == "AAAA" and raw["generated_tokens"] == 4
            and raw["token_ids"] == [65] * 4
            and all(type(v) is int for v in raw["token_ids"]), "synthetic known-answer check failed")
    return adapter_identity(raw, device)


def host_kind(host):
    if host["os"] == "Windows":
        return "windows"
    require(host["os"] == "Linux" and re.search(r"\bWSL2\b", host["release"], re.I),
            "expected native Windows or WSL2")
    return "wsl2"


def add_rocm_baseline(report, args, executable, model, fingerprint):
    # llama-bench has a synthetic, single-stream workload. Never copy this
    # result to multi-request cells or divide it by a native benchmark.
    w = report["workload"]
    require(w["concurrent_requests"] == 1, "ROCm baseline requires one stream")
    w.update(external_rounds=1, batch=512, ubatch=512, external_flash_attention="off")
    report["executables"]["rocm"] = fingerprint
    tokens, steps = w["prompt_tokens"], w["decode_steps"]
    for phase in radeon.PHASES:
        cmd = [str(executable), "-m", str(model), "-dev", args.llama_rocm_device, "-ngl", "999",
               "-ctk", "f32", "-ctv", "f32", "-fa", "off", "-t", str(w["threads"]),
               "-b", "512", "-ub", "512", "-r", str(w["reps"]), "-o", "json",
               "-p", str(tokens if phase == "prefill" else 0),
               "-n", str(steps if phase == "decode" else 0),
               "-d", str(tokens if phase == "decode" else 0)]
        raw = lab.run_json(cmd, args.timeout)
        record = lab.validate_llama(raw, "rocm", args.llama_rocm_device, phase,
                                    tokens, steps, w["reps"], w["threads"], 512, 512)
        record["round"] = 1
        report["external_runs"].append(record)


def validate_grid(grid, expected_host):
    require(grid["schema"] == SCHEMA and grid["known_answer"] == "AAAA", "missing known answer")
    proof = grid["preflight_adapter"]
    require(grid["fixture_sha256"] == FIXTURE_SHA256, "unexpected fixture digest")
    require(isinstance(grid["runs"], list) and len(grid["runs"]) == len(CONTEXTS)*len(SLOTS),
            "incomplete sweep")
    fixed, rows, answers = None, {}, {}
    baselines = set()
    for report in grid["runs"]:
        identity, details, _ = radeon.inspect(report, expected_host)
        w = identity["workload"]
        ctx, slots = w["native_context_capacity"], w["concurrent_requests"]
        require(ctx in CONTEXTS and slots in SLOTS and (ctx, slots) not in rows
                and w["bench_prompt_tokens"] == ctx-w["decode_steps"], "unexpected grid cell")
        require(adapter_identity(report["native"]["raw"], proof["index"]) == proof,
                "selected adapter or driver changed after preflight")
        require(answers.setdefault(ctx, identity["greedy_checksum_hex"]) == identity["greedy_checksum_hex"],
                "greedy answer changed across concurrency levels")
        # Context capacity changes in this sweep. The checkpoint's other model
        # properties must agree across every invocation of the same binary.
        geometry = {k: v for k, v in identity["model_config"].items() if k != "context_length"}
        shared = (details, identity["model_shards"], identity["prompt_sha256"], identity["engine_version"],
                  identity["kv_placement"], geometry, w["decode_steps"], w["threads"], w["reps"])
        if fixed is None:
            fixed = shared
        require(shared == fixed, "mixed host, model or workload evidence")
        external = radeon.rocm(report)
        if slots == 1:
            baselines.add(None if external is None else (
                external["device"], external["gpu_info"], external["build_commit"],
                report["executables"]["rocm"]["sha256"]))
        else:
            require(external is None, "unexpected external multi-request timing")
        rows[ctx, slots] = report
    require(len(baselines) == 1, "partial or inconsistent ROCm baseline")
    return rows


def capture(args):
    host = dict(os=platform.system(), release=platform.release(), architecture=platform.machine())
    kind = host_kind(host)
    binary, model, prompt_file = (p.resolve(strict=True) for p in (args.binary, args.model, args.prompt_file))
    fixture = (ROOT/"tests/fixtures/tiny-qwen3moe.gguf").resolve(strict=True)
    shards = lab.model_shards(model)
    files = [binary, fixture, prompt_file, *shards]
    rocm = args.llama_rocm.resolve(strict=True) if args.llama_rocm else None
    if rocm:
        files.append(rocm)
    lab.protect_output(args.output, files)
    require(prompt_file.stat().st_size <= 1024**2, "prompt file too large")
    snapshot = {p: lab.fingerprint(p) for p in files}
    fingerprint = lambda path: snapshot[path][0]
    prompt = prompt_file.read_text(encoding="utf-8")
    require(prompt.strip(), "empty prompt")
    require(fingerprint(fixture)["sha256"] == FIXTURE_SHA256, "known-answer fixture changed")
    proof = preflight(binary, fixture, args.device, args.timeout)
    grid = dict(schema=SCHEMA, fixture_sha256=fingerprint(fixture)["sha256"], known_answer="AAAA",
                preflight_adapter=proof, runs=[])
    for ctx in CONTEXTS:
        for slots in SLOTS:
            occupancy = ctx - args.decode_steps
            cmd = [str(binary), "bench", "--model", str(model), "--backend", "vulkan", "--prompt", "-",
                   "--ctx", str(ctx), "--bench-prompt-tokens", str(occupancy), "--device", str(args.device),
                   "--threads", str(args.threads), "--decode-steps", str(args.decode_steps),
                   "--warmup", "1", "--requests", str(slots), "--reps", str(args.reps)]
            raw = lab.run_json(cmd, args.timeout, prompt)
            require(adapter_identity(raw, args.device) == proof, "Vulkan device changed")
            require([Path(p).resolve(strict=True) for p in raw["runtime"]["shards"]] == shards,
                    "unexpected shard paths")
            native = lab.validate_native(raw, "vulkan", args.decode_steps, args.reps, ctx, args.threads, slots)
            report = dict(schema="nextora.performance_lab.v1", host=host, native=native, external_runs=[],
                          driver_note=args.driver_note, executables={"nextora": fingerprint(binary)},
                          model={"shards": [fingerprint(p) for p in shards]},
                          prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                          workload=dict(prompt_tokens=occupancy, bench_prompt_tokens=occupancy,
                                        concurrent_requests=slots, decode_steps=args.decode_steps,
                                        native_context_capacity=ctx, threads=args.threads, reps=args.reps,
                                        kv_precision="f32"))
            radeon.inspect(report, kind)
            if rocm and slots == 1:
                add_rocm_baseline(report, args, rocm, model, fingerprint(rocm))
                radeon.rocm(report)
            grid["runs"].append(report)
            print(f"Validated {kind} ctx={ctx} requests={slots}", flush=True)
    for path, (_, before) in snapshot.items():
        after = path.stat()
        require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
                == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns), "input changed during capture")
    validate_grid(grid, kind)
    return grid


def compare(left, right):
    a, b = validate_grid(left, "windows"), validate_grid(right, "wsl2")
    return dict(schema="nextora.radeon_grid_comparison.v1",
                runs=[radeon.compare(a[key], b[key]) for key in sorted(a)])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("capture")
    for name in ("binary", "model", "prompt-file", "output"):
        run.add_argument("--"+name, type=Path, required=True)
    run.add_argument("--driver-note", required=True)
    run.add_argument("--device", type=int, required=True)
    run.add_argument("--llama-rocm", type=Path, help="optional separate llama-bench HIP baseline")
    run.add_argument("--llama-rocm-device", default="ROCm0")
    run.add_argument("--threads", type=int, default=4)
    run.add_argument("--reps", type=int, default=3)
    run.add_argument("--decode-steps", type=int, default=128)
    run.add_argument("--timeout", type=int, default=3600)
    diff = sub.add_parser("compare")
    for name in ("windows", "wsl2", "output"):
        diff.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "capture":
        require(1 <= args.threads <= 1024 and 3 <= args.reps <= 100 and args.device >= 0
                and 1 <= args.decode_steps < min(CONTEXTS) and 1 <= args.timeout <= 86400
                and args.driver_note.strip() and re.fullmatch(r"(?:ROCm|HIP)\d+", args.llama_rocm_device),
                "invalid capture settings")
        result = capture(args)
    else:
        lab.protect_output(args.output, [args.windows, args.wsl2])
        result = compare(*(json.loads(p.read_text(encoding="utf-8")) for p in (args.windows, args.wsl2)))
    lab.save_new_report(args.output, result)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError, ValueError,
            OSError, subprocess.TimeoutExpired) as exc:
        raise SystemExit(f"Grid rejected: {exc}") from exc
