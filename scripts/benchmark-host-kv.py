#!/usr/bin/env python3
"""Compare CPU host KV formats at full context using a deterministic synthetic code seed."""
import argparse
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

FORMATS = ("f32", "q8", "q4", "q3")
SEED = b"def clamp(value, low, high):\n    return min(high, max(low, value))\n# Test the boundary cases.\n"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def positive_int(n):
    require(type(n) is int and n > 0, "invalid count")
    return n


def positive(x):
    require(type(x) in (int, float) and math.isfinite(x) and x > 0, "invalid timing or rate")
    return x


def validate(report, args, ctx, requests, fmt):
    runtime = report["runtime"]
    plan, config = runtime["host_memory_plan"], report["model_config"]
    require(report["engine"] == "nextora-native" and runtime["execution"]["backend"] == "cpu"
            and runtime["kv_precision"] == fmt.upper() and plan["host_kv_format"] == fmt,
            "wrong engine, backend or host KV format")
    require(Path(report["model"]).samefile(args.model) and config["architecture"] in ("qwen3", "qwen3moe"),
            "unexpected checkpoint or architecture")
    require(positive_int(plan["state_slots"]) == positive_int(report["concurrent_requests"]) == requests
            and positive_int(report["repetitions"]) == args.reps
            and positive_int(report["warmup_iterations_excluded"]) == args.warmup, "workload mismatch")
    prompt = positive_int(report["prompt_tokens_per_request"])
    steps = positive_int(report["decode_steps_per_request"])
    require(steps == args.decode_steps and positive_int(report["bench_prompt_tokens"]) == prompt
            and prompt + steps == ctx == positive_int(config["context_length"]),
            "measured occupancy differs from requested context")
    samples = report["samples"]
    require(report["identical_greedy_checksums"] is True and isinstance(samples, list)
            and len(samples) == args.reps, "invalid repeatability evidence")
    checksums, prefill, decode, completions = set(), [], [], []
    for sample in samples:
        values = sample["greedy_checksum"]
        times = sample["request_decode_completion_seconds"]
        require(isinstance(values, list) and isinstance(times, list)
                and len(values) == len(times) == requests, "missing request samples")
        for value in values:
            require(type(value) is int and 0 <= value < 2**64, "invalid checksum")
            checksums.add(value)
        prefill.append(positive(sample["prefill_seconds"]))
        decode.append(positive(sample["decode_seconds"]))
        completions.extend(positive(x) for x in times)
    require(len(checksums) == 1, "greedy checksum changed across repetitions or requests")
    rates = {
        "median_aggregate_prefill_tokens_per_second": statistics.median(prompt * requests / t for t in prefill),
        "median_aggregate_decode_steps_per_second": statistics.median(steps * requests / t for t in decode),
        "p95_request_decode_completion_seconds": sorted(completions)[math.ceil(.95 * len(completions)) - 1],
    }
    for field, computed in rates.items():
        require(math.isclose(positive(report[field]), computed, rel_tol=1e-8), "timing summary mismatch")
    identity = {"engine_version": report["engine_version"], "worker_threads": positive_int(report["worker_threads"]),
                "model_file_bytes": positive_int(report["model_file_bytes"]), "architecture": config["architecture"]}
    record = {"host_kv": fmt, "context": ctx, "requests": requests, "prompt_tokens_per_request": prompt,
              "decode_steps_per_request": steps, "final_tokens_per_request": prompt + steps,
              "state_reserve_bytes": positive_int(plan["state_reserve_bytes"]),
              "greedy_checksum_hex": f"{checksums.pop():016x}",
              "median_prefill_seconds": statistics.median(prefill),
              "median_decode_seconds": statistics.median(decode), **rates}
    return identity, record


def measure(args, ctx, requests, fmt):
    cmd = [str(args.binary), "bench", "--model", str(args.model), "--backend", "cpu", "--host-kv", fmt,
           "--ctx", str(ctx), "--prompt", "-", "--bench-prompt-tokens", str(ctx - args.decode_steps),
           "--requests", str(requests), "--decode-steps", str(args.decode_steps),
           "--reps", str(args.reps), "--warmup", str(args.warmup)]
    label = f"{fmt} context={ctx} requests={requests}"
    print(label, file=sys.stderr, flush=True)
    try:
        result = subprocess.run(cmd, input=SEED, capture_output=True, timeout=args.timeout_seconds, check=True)
        return validate(json.loads(result.stdout), args, ctx, requests, fmt)
    except subprocess.TimeoutExpired:
        raise SystemExit(f"{label} timed out") from None
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"{label} exited {exc.returncode}: " + exc.stderr[-1024:].decode(errors="replace")) from None
    except (KeyError, TypeError, ValueError, OSError, OverflowError) as exc:
        raise SystemExit(f"{label} invalid benchmark: {exc}") from None


def sweep(args):
    identity, records, checksums = None, [], {}
    started = time.monotonic()
    for ctx in args.contexts:
        for requests in args.requests:
            for fmt in FORMATS:
                current, row = measure(args, ctx, requests, fmt)
                if identity is None:
                    identity = current
                require(current == identity, "runtime, worker count or model changed between runs")
                key = (ctx, fmt)
                checksum = row["greedy_checksum_hex"]
                require(checksums.setdefault(key, checksum) == checksum, "greedy result differs across client counts")
                if fmt == "f32":
                    baseline = row
                row["greedy_drift_vs_f32"] = checksum != baseline["greedy_checksum_hex"]
                row["state_reserve_bytes_saved_vs_f32"] = baseline["state_reserve_bytes"] - row["state_reserve_bytes"]
                for phase, unit in (("prefill", "tokens"), ("decode", "steps")):
                    name = f"median_aggregate_{phase}_{unit}_per_second"
                    row[f"{phase}_rate_ratio_vs_f32"] = row[name] / baseline[name]
                records.append(row)
    return {"schema": "nextora.host_kv.v1", "engine": "nextora-native", "backend": "cpu",
            "runtime": identity, "repetitions": args.reps, "warmup_iterations_excluded": args.warmup,
            "seed": "clamp-python-v1", "runs": records, "elapsed_seconds": time.monotonic() - started,
            "drift_cases": sum(row["greedy_drift_vs_f32"] for row in records),
            "scope": "Fixed decode steps through EOS. Reserves are planned bytes. Checksum drift is not a quality score."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contexts", type=int, nargs="+", default=[4096, 16384, 32768])
    parser.add_argument("--requests", type=int, nargs="+", choices=(1, 2, 4), default=[1, 2, 4])
    parser.add_argument("--decode-steps", type=int, default=64)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--timeout-seconds", type=int, default=3600, help="per native invocation")
    args = parser.parse_args()
    if not (1 <= args.decode_steps < min(args.contexts) and max(args.contexts) <= 1048576
            and args.contexts == sorted(set(args.contexts)) and args.requests == sorted(set(args.requests))
            and 1 <= args.reps <= 100 and 1 <= args.warmup <= 20 and 1 <= args.timeout_seconds <= 86400):
        parser.error("invalid workload or duplicate/unordered matrix dimensions")
    if not args.binary.is_file() or not args.model.is_file() or not args.model.stat().st_size:
        parser.error("expected an executable and a nonempty local checkpoint")
    args.binary, args.model = args.binary.resolve(), args.model.resolve()
    if args.output.suffix.lower() != ".json" or args.output.is_symlink() or (args.output.exists() and
            (not args.output.is_file() or any(args.output.samefile(f) for f in (args.binary, args.model)))):
        parser.error("choose a JSON destination separate from the binary and checkpoint")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        report = sweep(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        temp = Path(directory) / "report.json"
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(args.output)
    print(json.dumps({"runs": len(report["runs"]), "drift_cases": report["drift_cases"]}))


if __name__ == "__main__":
    main()
