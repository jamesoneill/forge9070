#!/usr/bin/env python3
"""Validate native DSpark CLI behavior using only checked-in, untrained fixtures.

Requires an executable built with experimental-dspark (normally --all-features).
The default gate runs 16 CPU scenarios. --gpu adds four actual Vulkan scenarios;
set NEXTORA_VULKAN_TEST=1 and select the intended ICD first. No model download,
network request, external inference package or performance claim is involved.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures"
SERIAL = "serial_target_with_taps_no_rejected_token_execution"
CPU_BLOCK = "serial_target_reference_with_taps"
GPU_BLOCK = "vulkan_recorded_token_block_with_taps"


class ValidationError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", delete=False,
            prefix=path.name + ".", suffix=".tmp", dir=path.parent,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def validate_generation(
    document: dict, *, maximum: int, target: str, draft: str,
    mode: str, baseline: bool, sampled: bool = False,
) -> None:
    require(document["engine"] == "nextora-native", "unexpected inference engine")
    require(document["experimental"] is True, "missing experimental disclosure")
    require(document["method"] == "dspark_qwen3_vanilla", "CLI did not run the learned drafter")
    require(document["target_backend"] == target, "target silently changed backend")
    require(document["runtime"]["backend_selection"]["selected"] == target, "runtime backend differs from command report")
    require(document["runtime"]["execution"]["backend"] == target, "execution is not on the selected target backend")
    if target == "vulkan":
        memory = document["runtime"]["execution"]["memory"]
        require(memory["queue_submissions"] > 0 and memory["compute_dispatches"] > 0
                and memory["resident_weight_payload_bytes"] > 0, "resident target did not report actual GPU work")
    require(document["target_verification"] == mode, "reported verification mode is incorrect")
    require(document["draft_execution"]["backend"] == draft, "draft silently changed backend")
    require(document["draft_execution"]["cpu_projection_fallbacks"] == 0, "draft used an undisclosed CPU projection fallback")
    require(document["hardware_performance_verified"] is False, "fixture run claims unverified hardware performance")
    require(document["pretrained_target_and_draft_pair_parity_verified"] is False,
            "untrained fixture run claims pretrained target-pair parity")
    generation = document["generation"]
    ids = generation["token_ids"]
    require(isinstance(ids, list) and all(type(token) is int and 0 <= token < document["config"]["vocab_size"] for token in ids),
            "invalid generated token IDs")
    require(len(ids) == document["generated_tokens"] <= maximum, "output limit/count is inconsistent")
    reason = generation["finish_reason"]
    require(reason in ("length", "stop"), "unexpected finish reason")
    require((reason == "length" and len(ids) == maximum) or (reason == "stop" and len(ids) < maximum),
            "finish reason does not describe generated length")
    require(document["prompt_tokens"] == 4, "fixture prompt tokenization changed")
    require(not {256, 258}.intersection(ids), "EOS was emitted in generated token IDs")
    initialized = document["prompt_tokens"] + len(ids) - (1 if reason == "length" else 0)
    require(generation["draft_cache_initialized_tokens"] == initialized, "draft cache is not the executed target prefix")
    statistics = generation["statistics"]
    require(statistics["target_steps"] - statistics["rolled_back_target_tokens"] == initialized - document["prompt_tokens"],
            "target executed/rolled-back counters disagree with committed cache")
    require(generation["draft_cache_capacity_bytes"] > 0, "draft cache capacity is missing")
    if mode == SERIAL:
        require(statistics["verification_blocks"] == 0 and statistics["rolled_back_target_tokens"] == 0,
                "serial verification reports block execution/rollback")
    else:
        require(statistics["verification_blocks"] > 0, "block verification did not execute a block")
    for field in ("prefill_seconds", "decode_seconds"):
        require(math.isfinite(generation[field]) and generation[field] >= 0, f"invalid {field}")
    plan = document["draft_memory_plan"]
    require(plan["total_draft_reserve_bytes"] + document["draft_upload_host_staging_bytes"] <= plan["budget_bytes"],
            "draft exceeded its declared total RAM budget")
    require(document["target_verification_host_reserve_bytes"] > 0, "target verification host reserve is missing")
    require(document["sampling"]["parameters"]["temperature"] > 0 if sampled
            else document["sampling"]["parameters"]["temperature"] == 0, "wrong sampling mode")
    if sampled:
        require("min(1,p/q)" in document["sampling"]["acceptance"], "sampling does not report p/q acceptance")
    else:
        require(document["sampling"]["acceptance"] == "exact_greedy", "greedy acceptance mode is wrong")
    if baseline:
        reference = document["baseline"]
        require(reference["greedy_tokens_equal"] is True, "ordinary greedy baseline differs")
        require(reference["token_ids"] == ids and reference["finish_reason"] == reason,
                "baseline equality flag does not match its recorded output")
    else:
        require(document["baseline"] is None, "unrequested or stochastic run claims a greedy baseline")
    if draft == "native_resident_vulkan":
        gpu = document["draft_execution"]
        shared = gpu["shared_device"]
        target_memory = document["runtime"]["execution"]["memory"]
        require(gpu["backbone_submissions"] == statistics["draft_blocks"] > 0,
                "resident draft did not submit every learned backbone")
        require(gpu["head_submissions"] == gpu["backbone_submissions"] * document["config"]["block_size"],
                "resident draft did not compute every fixed-block Markov/confidence row")
        require(gpu["context_append_submissions"] == initialized,
                "resident context append count differs from committed target rows")
        require(gpu["memory_plan"]["kv_payload_bytes"] == generation["draft_cache_capacity_bytes"],
                "resident KV payload report is inconsistent")
        require(shared["allocation_budget_bytes"] == target_memory["allocation_budget_bytes"],
                "target and draft do not report the same device allocation budget")
        require(shared["live_allocation_bytes"] >= gpu["memory_plan"]["weight_payload_bytes"] + target_memory["resident_weight_payload_bytes"],
                "shared device accounting omits target or draft weights")
        require(shared["high_water_allocation_bytes"] <= shared["allocation_budget_bytes"],
                "device allocation high-water exceeds its hard cap")
        require(shared["host_high_water_allocation_bytes"] <= shared["host_allocation_budget_bytes"],
                "device host transfers exceed the hard RAM cap")
        require(shared["queue_submissions"] >= gpu["backbone_submissions"] + gpu["head_submissions"] + gpu["context_append_submissions"],
                "shared device counters omit draft compute submissions")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", action="store_true", help="Also execute four explicit Vulkan scenarios")
    args = parser.parse_args()
    binary, output = args.binary.resolve(), args.output.resolve()
    if not binary.is_file():
        parser.error(f"Build the all-features native executable first: {binary}")
    names = [
        "tiny-dspark.gguf", "tiny-dspark-bf16.gguf", "tiny-dspark-f16.gguf",
        "tiny-dspark-target.gguf", "tiny-dspark-sampling-target.gguf",
    ]
    fixture_paths = [FIXTURES / name for name in names]
    if not all(path.is_file() for path in fixture_paths):
        parser.error("Missing committed DSpark fixtures; run scripts/make_dspark_fixture.py")
    if output in {binary, Path(__file__).resolve(), *(path.resolve() for path in fixture_paths)}:
        parser.error("--output must not overwrite the executable, validator or a fixture")
    if args.gpu and os.environ.get("NEXTORA_VULKAN_TEST") != "1":
        parser.error("--gpu requires explicit NEXTORA_VULKAN_TEST=1 and the intended Vulkan driver")
    started = time.monotonic()
    initial_hashes = {path.name: sha256(path) for path in fixture_paths}
    checks: list[str] = []
    executions: list[dict] = []
    report = {
        "schema": "nextora.dspark_cli_validation.v1",
        "status": "running",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.system(),
        "binary_sha256": sha256(binary),
        "fixture_sha256": initial_hashes,
        "gpu_requested": args.gpu,
        "network_used": False,
        "physical_gpu_performance_verified": False,
        "pretrained_target_pair_quality_verified": False,
        "scope": "Actual CLI execution over original untrained fixtures; numerical/seed/state/selection contracts, not trained-model quality or speed.",
        "checks": checks,
        "executions": executions,
        "skipped": [] if args.gpu else ["Explicit resident Vulkan CLI scenarios; rerun with --gpu and NEXTORA_VULKAN_TEST=1"],
    }

    def execute(name: str, arguments: list[str], error: str | None = None) -> dict | None:
        command = [str(binary), "--threads", "2", *arguments]
        begin = time.monotonic()
        item: dict = {"case": name, "command": command, "expected_success": error is None}
        executions.append(item)
        try:
            result = subprocess.run(command, cwd=ROOT, capture_output=True, timeout=180)
        except subprocess.TimeoutExpired as failure:
            item.update({"elapsed_seconds": time.monotonic() - begin, "timed_out": True})
            raise ValidationError(f"{name}: executable exceeded 180 seconds") from failure
        stdout = result.stdout.decode("utf-8")
        stderr = result.stderr.decode("utf-8", errors="replace")
        item.update({"exit_code": result.returncode, "elapsed_seconds": time.monotonic() - begin,
                     "stderr": stderr})
        if error is not None:
            item["stdout"] = stdout
            require(result.returncode != 0, f"{name}: invalid request unexpectedly succeeded")
            require(error.lower() in stderr.lower(), f"{name}: wrong failure reason: {stderr}")
            require(not stdout.strip(), f"{name}: invalid request printed a success report")
            checks.append(name)
            return None
        require(result.returncode == 0, f"{name}: executable failed: {stderr}\n{stdout}")
        try:
            document = json.loads(stdout)
        except json.JSONDecodeError as failure:
            item["stdout"] = stdout
            raise ValidationError(f"{name}: stdout was not one JSON document") from failure
        item["report"] = document
        return document

    def command(*, target: str = "tiny-dspark-target.gguf", draft: str = "tiny-dspark.gguf",
                backend: str = "cpu", draft_backend: str = "cpu", verification: str = "serial",
                maximum: int = 11, prompt: str = "ABZA", baseline: bool = True,
                extra: tuple[str, ...] = ()) -> list[str]:
        arguments = [
            "dspark-generate", "--model", str(FIXTURES / target), "--draft", str(FIXTURES / draft),
            "--backend", backend, "--draft-backend", draft_backend, "--verification", verification,
            "--ctx", "32", "--prompt", prompt, "--max-tokens", str(maximum),
            "--draft-ram-mib", "64", "--ram-margin-mib", "0", "--expert-ram-mib", "0",
        ]
        if backend == "vulkan":
            arguments += ["--allow-software-vulkan", "--vram-mib", "128"]
        if baseline:
            arguments += ["--verify-baseline"]
        return arguments + list(extra)

    def generation(name: str, *, backend: str = "cpu", draft_backend: str = "cpu",
                   verification: str = "serial", maximum: int = 11,
                   baseline: bool = True, sampled: bool = False, **kwargs) -> dict:
        document = execute(name, command(backend=backend, draft_backend=draft_backend,
            verification=verification, maximum=maximum, baseline=baseline, **kwargs))
        assert document is not None  # execute already checks the successful JSON result.
        native_draft = "native_resident_vulkan" if (draft_backend == "vulkan" or
            (draft_backend == "auto" and backend == "vulkan")) else "native_cpu_reference"
        mode = SERIAL if verification == "serial" else (GPU_BLOCK if backend == "vulkan" else CPU_BLOCK)
        validate_generation(document, maximum=maximum, target=backend, draft=native_draft,
            mode=mode, baseline=baseline, sampled=sampled)
        checks.append(name)
        return document

    try:
        capabilities = execute("feature_capabilities", ["capabilities"])
        require(capabilities["experimental_dspark"]["compiled"] is True, "binary lacks experimental-dspark")
        require("resident_vulkan" in capabilities["experimental_dspark"]["draft_backends"],
                "binary does not advertise the implemented resident draft path")
        checks.append("feature_capabilities")
        serial = generation("cpu_greedy_serial")
        block = generation("cpu_greedy_block", verification="block")
        require(serial["generation"]["token_ids"] == block["generation"]["token_ids"] == [65] * 11,
                "CPU serial/block greedy fixture output differs")
        require(block["generation"]["statistics"]["rolled_back_target_tokens"] > 0,
                "untrained draft did not exercise target block rollback")
        for dtype, verification in [("bf16", "block"), ("f16", "serial")]:
            result = generation(f"cpu_{dtype}_draft", draft=f"tiny-dspark-{dtype}.gguf",
                                verification=verification, maximum=7)
            require(result["generation"]["token_ids"] == [65] * 7, f"{dtype} changes target greedy output")
        pruned = generation("cpu_confidence_prunes_all", verification="block",
                            extra=("--confidence-threshold", "1"))
        require(pruned["generation"]["statistics"]["proposed_tokens"] == 0
                and pruned["generation"]["statistics"]["confidence_pruned_tokens"] > 0,
                "threshold-one fixture did not use the ordinary-target path")
        adaptive = generation("cpu_adaptive_confidence", verification="block", maximum=17,
                              extra=("--confidence-policy", "adaptive"))
        policy = adaptive["confidence_policy"]
        require(policy["policy"] == "adaptive" and policy["rounds"] > 0, "adaptive policy never ran")
        require(policy["calibration"]["observations"] > 0 and len(policy["measured_lengths"]) > 0,
                "adaptive policy lacks observed confidence/cost measurements")
        sampled_options = dict(target="tiny-dspark-sampling-target.gguf", prompt="AAAA", maximum=16,
            baseline=False, sampled=True, extra=("--temperature", "1.3", "--top-p", "0.92",
                                                "--top-k", "19", "--seed", "12345"))
        sampled = generation("cpu_sampled_serial", **sampled_options)
        repeated = generation("cpu_sampled_repeat", **sampled_options)
        sampled_block = generation("cpu_sampled_block", verification="block", **sampled_options)
        require(sampled["generation"]["token_ids"] == repeated["generation"]["token_ids"]
                == sampled_block["generation"]["token_ids"], "fixed-policy seeded sampling differs across repeat/serial/block")
        require(sampled["generation"]["finish_reason"] == repeated["generation"]["finish_reason"]
                == sampled_block["generation"]["finish_reason"], "seeded sampling finish reasons differ")
        require(len(set(sampled["generation"]["token_ids"])) > 1
                and sampled["generation"]["statistics"]["rejection_events"] > 0,
                "sampling fixture did not exercise a nontrivial distribution and rejection")
        execute("reject_nonfinite_temperature", command(baseline=False, extra=("--temperature", "NaN")), "temperature")
        execute("reject_zero_top_p", command(baseline=False, extra=("--top-p", "0")), "top-p")
        execute("reject_sampled_greedy_baseline", command(extra=("--temperature", "1")), "requires --temperature 0")
        execute("reject_gpu_draft_cpu_target", command(draft_backend="vulkan"), "resident Vulkan draft requires")
        execute("reject_adaptive_serial", command(extra=("--confidence-policy", "adaptive")), "adaptive confidence requires")
        too_small = command()
        too_small[too_small.index("--draft-ram-mib") + 1] = "0"
        execute("reject_insufficient_draft_ram", too_small, "draft needs")

        if args.gpu:
            mixed = generation("gpu_target_cpu_draft_greedy", backend="vulkan",
                               draft_backend="cpu", verification="block", maximum=5)
            resident = generation("gpu_target_resident_draft_greedy", backend="vulkan",
                                  draft_backend="auto", verification="block", maximum=5)
            require(mixed["generation"]["token_ids"] == resident["generation"]["token_ids"] == [65] * 5,
                    "CPU/GPU drafts change resident target greedy output")
            gpu_options = dict(backend="vulkan", draft_backend="vulkan", verification="block",
                target="tiny-dspark-sampling-target.gguf", prompt="AAAA", maximum=8,
                baseline=False, sampled=True, extra=("--temperature", "1.3", "--top-p", "0.92",
                                                    "--top-k", "19", "--seed", "12345"))
            first_gpu = generation("gpu_sampled_fixed_policy", **gpu_options)
            next_gpu = generation("gpu_sampled_repeat", **gpu_options)
            require(first_gpu["generation"]["token_ids"] == next_gpu["generation"]["token_ids"]
                    and first_gpu["generation"]["finish_reason"] == next_gpu["generation"]["finish_reason"],
                    "resident seeded sampling is not repeatable on identical numerical execution")
            require(len(set(first_gpu["generation"]["token_ids"])) > 1,
                    "resident stochastic fixture produced a degenerate output")

        require(initial_hashes == {path.name: sha256(path) for path in fixture_paths},
                "fixture changed during validation")
        require(report["binary_sha256"] == sha256(binary), "executable changed during validation")
        report["status"] = "passed"
    except (ValidationError, KeyError, TypeError, ValueError, OSError) as failure:
        report["status"] = "failed"
        report["error"] = f"{type(failure).__name__}: {failure}"
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        report["checks_passed"] = len(checks)
        report["executions_count"] = len(executions)
        save(output, report)
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ("executions", "fixture_sha256")}, indent=2))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
