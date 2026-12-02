#!/usr/bin/env python3
"""Validate mixed-architecture managed CPU serving with committed fixtures.

HTTP comparisons exercise routing, deterministic serialization, independent
contexts/caches, eviction and ownership. The Rust managed-runtime tests provide
the ordinary-CPU numerical oracle. These untrained checkpoints do not establish
pretrained-model quality, learned routing quality or physical-GPU performance.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]


def helper(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import validation helper " + filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ROUTER = helper("nextora_managed_models_router_helpers", "validate-native-router.py")
FIXTURES = helper("nextora_managed_models_fixture_helpers", "native-fixtures.py")
check = ROUTER.check

DENSE = "dense.gguf"
MOE = "moe.gguf"
SPARE = "dense-spare.gguf"
MINICPM = "minicpm5.gguf"


def configuration(minicpm: bool = False, *, only: str | None = None) -> dict:
    models = [
        {"id": DENSE, "ctx": 256, "max_tokens": 4, "parallel": 1},
        {"id": MOE, "ctx": 2048, "max_tokens": 6, "parallel": 1},
        {"id": SPARE, "ctx": 384, "max_tokens": 3, "parallel": 1},
    ]
    aliases = {"dense_task": [DENSE], "moe_task": [MOE]}
    if minicpm or only == MINICPM:
        models.append({"id": MINICPM, "ctx": 512, "max_tokens": 4, "parallel": 1})
        aliases["minicpm_task"] = [MINICPM]
    if only is not None:
        models = [model for model in models if model["id"] == only]
        aliases = {name: targets for name, targets in aliases.items() if targets == [only]}
    return {
        "version": 1, "ram_budget_mib": 1024, "vram_budget_mib": 0,
        "max_resident_models": 2, "max_loading": 1, "max_waiters": 8,
        "idle_timeout_secs": 300, "models": models, "aliases": aliases,
        "default_model": only or MOE,
    }


def copy_fixtures(directory: Path) -> list[dict]:
    results = []
    for destination, original, architecture in (
        (DENSE, "tiny-qwen3.gguf", "qwen3"),
        (MOE, "tiny-qwen3moe.gguf", "qwen3moe"),
        (SPARE, "tiny-qwen3.gguf", "qwen3"),
        (MINICPM, "tiny-minicpm5.gguf", "minicpm5_moe"),
    ):
        source = ROOT / "tests" / "fixtures" / original
        target = directory / destination
        FIXTURES.fixture_copy(source, target, False)
        results.append({
            "id": destination, "architecture": architecture,
            "source": "tests/fixtures/" + original,
            "source_sha256": ROUTER.sha256(source), "sha256": ROUTER.sha256(target),
            "bytes": target.stat().st_size, "declared_context_tokens": 4096,
            "transformation": "Declared context changed to 4096; weights, tokenizer and existing template preserved",
        })
    return results


def completed(service) -> dict:
    result = service.wait_for(lambda value: value["admission"]["active"] == 0
                              and value["admission"]["queued"] == 0
                              and value["router"]["active_leases"] == 0
                              and value["router"]["waiters"] == 0
                              and value["router"]["loading"] == 0)
    return result["router"]


def unload_all(service, ids: list[str]) -> dict:
    completed(service)
    for model in ids:
        code, result = service.json("/api/router/unload", {"model": model})
        check(code == 200, "idle model unload failed: " + json.dumps(result))
    result = completed(service)
    check(result["resident_models"] == 0 and result["memory"]["resident_models"] == 0,
          "unload retained a managed runtime: " + json.dumps(result))
    check(result["memory"]["host_reserved_bytes"] == 0
          and result["memory"]["device_reserved_bytes"] == 0,
          "unload retained model/state reservations: " + json.dumps(result))
    check(result["waiter_bytes"] == 0
          and all(model["idle_sequences"] == 0 for model in result["models"]),
          "unload retained waiting bodies or cached sequence ownership")
    return result


def generate(service, requested: str, concrete: str, **changes) -> dict:
    document = ROUTER.body(requested, max_tokens=2)
    document.update(changes)
    code, result = service.json("/v1/chat/completions", document)
    check(code == 200, f"generation for {requested} failed: {result}")
    check(result["model"] == concrete, "wrong concrete model: " + json.dumps(result))
    check(result.get("routing", {}).get("execution_backend") == "cpu",
          "managed CPU request selected another backend")
    check(result["usage"]["prompt_tokens"] > 0
          and 0 <= result["usage"]["completion_tokens"] <= document["max_tokens"],
          "invalid model-specific token usage")
    check(isinstance(result["choices"][0]["message"].get("content"), str),
          "chat response did not serialize text content")
    return result


def fingerprint(result: dict) -> dict:
    """Exclude request IDs, timing, routing metadata and cache-hit accounting."""
    return {"message": result["choices"][0]["message"],
            "finish_reason": result["choices"][0]["finish_reason"],
            "prompt_tokens": result["usage"]["prompt_tokens"],
            "completion_tokens": result["usage"]["completion_tokens"]}


def reject_startup(binary: Path, directory: Path, model: str, arguments: list[str],
                   expected: str) -> dict:
    path = directory / "rejected-router.json"
    path.write_text(json.dumps(configuration(only=model)), encoding="utf-8")
    command = [str(binary), "serve", "--models-dir", str(directory),
               "--router-config", str(path), "--port", "0", "--parallel", "1",
               "--ctx", "4096", "--max-tokens", "8", "--ram-margin-mib", "0"] + arguments
    environment = os.environ.copy()
    # The expected policy diagnostic must not depend on an installed GPU ICD.
    # The Rust unit additionally proves no probe occurs using a panicking probe.
    invalid_icd = str(directory / "no-vulkan-driver-installed.json")
    environment["VK_DRIVER_FILES"] = invalid_icd
    environment["VK_ICD_FILENAMES"] = invalid_icd
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=20, env=environment)
    diagnostic = result.stdout + result.stderr
    check(result.returncode != 0, "incompatible managed policy started a server")
    check(expected in diagnostic,
          f"wrong policy rejection; expected {expected!r}: {diagnostic}")
    return {"model": model, "arguments": arguments, "returncode": result.returncode,
            "expected_diagnostic": expected, "diagnostic": diagnostic[-1500:]}


def validate_policy(binary: Path, directory: Path, minicpm: bool,
                    checks: list[str]) -> list[dict]:
    rejected = []
    for args in (["--backend", "vulkan"],
                 ["--backend", "auto", "--device", "0"],
                 ["--backend", "auto", "--vram-mib", "128"],
                 ["--backend", "auto", "--allow-software-vulkan"]):
        rejected.append(reject_startup(binary, directory, MOE, args,
                                       "managed qwen3moe residency requires CPU"))
    checks.append("Managed MoE rejects Vulkan and binding Auto GPU settings before driver-dependent loading")
    rejected.append(reject_startup(binary, directory, MOE,
                                   ["--backend", "cpu", "--expert-ram-mib", "64"],
                                   "no owned expert cache"))
    checks.append("Managed CPU MoE rejects an unreserved positive owned expert-cache budget")
    if minicpm:
        rejected.append(reject_startup(binary, directory, MINICPM,
                                       ["--backend", "vulkan"],
                                       "managed minicpm5_moe residency requires CPU"))
        checks.append("Enabled managed MiniCPM5 also rejects explicit Vulkan")
    else:
        rejected.append(reject_startup(binary, directory, MINICPM,
                                       ["--backend", "cpu"], "experimental-minicpm5"))
        checks.append("Default build positively rejects MiniCPM5 admission because its feature is disabled")
    return rejected


def validate_mixed(binary: Path, directory: Path, minicpm: bool,
                   checks: list[str]) -> dict:
    config = configuration(minicpm)
    ids = [model["id"] for model in config["models"]]
    expected_arch = {DENSE: "qwen3", MOE: "qwen3moe", SPARE: "qwen3"}
    if minicpm:
        expected_arch[MINICPM] = "minicpm5_moe"
    observations = {}
    with ROUTER.server(binary, directory, config, backend="cpu", parallel=2,
                       queue_timeout=30) as service:
        cold = ROUTER.router_status(service)
        check(cold["resident_models"] == 0, "mixed registry loaded models at startup")
        code, catalogue = service.json("/v1/models")
        check(code == 200 and {m["id"]: m["architecture"] for m in catalogue["data"]} == expected_arch,
              "mixed registry catalogue lost architecture identity")
        checks.append("Mixed registry exposes checked dense/MoE architectures while all models are initially unloaded")

        dense = generate(service, DENSE, DENSE)
        moe = generate(service, MOE, MOE)
        check(dense["choices"][0]["message"]["content"] == "AA"
              and moe["choices"][0]["message"]["content"] == "AA",
              "committed Qwen fixtures changed their expected greedy output")
        state = completed(service)
        models = ROUTER.model_states(state)
        check(state["resident_models"] == 2
              and all(models[name]["state"] == "ready" for name in (DENSE, MOE)),
              "dense and MoE models did not remain resident together")
        check(state["memory"]["shared_device"] is None
              and state["memory"]["device_reserved_bytes"] == 0,
              "mixed CPU registry allocated a shared GPU")
        observations["dense"] = fingerprint(dense)
        observations["moe"] = fingerprint(moe)
        observations["resident_memory"] = state["memory"]
        checks.append("Dense Qwen3 and Qwen3 MoE execute together with retained CPU residency and no device reservation")

        for alias, concrete, original in (("dense_task", DENSE, dense), ("moe_task", MOE, moe)):
            alias_result = generate(service, alias, concrete)
            check(fingerprint(alias_result) == fingerprint(original),
                  "alias changed deterministic response or model-specific prompt accounting")
            check(alias_result["routing"]["requested_model"] == alias
                  and alias_result["routing"]["selected_model"] == concrete,
                  "alias response omitted concrete routing identity")
        checks.append("Dense and MoE aliases preserve deterministic output and disclose the concrete executing model")

        code, headers, raw = service.request("/v1/chat/completions",
                                            ROUTER.body("moe_task", max_tokens=2, stream=True))
        chunks = ROUTER.stream_events(raw)
        content = "".join(chunk["choices"][0]["delta"].get("content", "")
                          for chunk in chunks if chunk.get("choices"))
        check(code == 200 and headers.get("Content-Type", "").startswith("text/event-stream")
              and content == moe["choices"][0]["message"]["content"],
              "MoE streaming disagrees with its JSON response")
        check({chunk["model"] for chunk in chunks} == {MOE}
              and len({chunk["id"] for chunk in chunks}) == 1,
              "MoE SSE changed concrete model or response identity")
        checks.append("MoE SSE preserves JSON output and one concrete response identity through DONE")

        for model, expected_context, default_output in ((DENSE, 256, 4), (MOE, 2048, 6)):
            document = ROUTER.body(model)
            document.pop("max_tokens")
            code, preview = service.json("/api/context", document)
            check(code == 200 and preview["model"] == model
                  and preview["context"] == expected_context
                  and preview["reserved_output_tokens"] == default_output,
                  "model-specific context/output defaults leaked: " + json.dumps(preview))
            code, default = service.json("/v1/chat/completions", document)
            check(code == 200 and default["usage"]["completion_tokens"] == default_output,
                  "generation did not use the selected model's output default")
        long_document = ROUTER.body(DENSE, max_tokens=2,
                                    messages=[{"role": "user", "content": "padding " * 80}])
        check(service.json("/api/context", long_document)[0] == 400,
              "small dense context accepted an oversized prompt")
        long_document["model"] = MOE
        code, preview = service.json("/api/context", long_document)
        check(code == 200 and preview["context"] == 2048 and preview["prompt_tokens"] > 256,
              "larger MoE context inherited the small dense context restriction")
        checks.append("Each model retains its own output defaults and context admission")

        salt = "mixed-model-cache-isolation"
        thinking = {"enable_thinking": True}
        original = generate(service, DENSE, DENSE, cache_salt=salt, chat_template_kwargs=thinking)
        followup = [{"role": "user", "content": "hello"},
                    {"role": "assistant", "content": original["choices"][0]["message"]["content"]},
                    {"role": "user", "content": "next"}]
        other = generate(service, MOE, MOE, messages=followup, cache_salt=salt,
                         chat_template_kwargs=thinking)
        same = generate(service, DENSE, DENSE, messages=followup, cache_salt=salt,
                        chat_template_kwargs=thinking)
        check(other["usage"]["prompt_tokens_details"]["cached_tokens"] == 0,
              "MoE reused another architecture's cached prefix")
        check(same["usage"]["prompt_tokens_details"]["cached_tokens"]
              == original["usage"]["prompt_tokens"] + 1,
              "same-model executed prefix was not retained")
        checks.append("Identical cache salts isolate dense/MoE state while preserving valid same-model reuse")

        unload_all(service, ids)
        generate(service, DENSE, DENSE)
        initial_moe = generate(service, MOE, MOE, cache_salt="reload")
        generate(service, DENSE, DENSE)
        before = ROUTER.model_states(completed(service))[MOE]["loads"]
        generate(service, SPARE, SPARE)
        evicted = ROUTER.model_states(completed(service))
        check(evicted[MOE]["state"] == "unloaded" and evicted[DENSE]["state"] == "ready"
              and evicted[SPARE]["state"] == "ready", "capacity eviction did not remove the idle MoE model")
        reloaded = generate(service, "moe_task", MOE, cache_salt="reload")
        check(ROUTER.model_states(completed(service))[MOE]["loads"] == before + 1,
              "evicted MoE did not complete exactly one reload")
        check(fingerprint(reloaded) == fingerprint(initial_moe)
              and reloaded["usage"]["prompt_tokens_details"]["cached_tokens"] == 0,
              "MoE reload changed output or retained a released sequence cache")
        checks.append("Capacity eviction and alias reload preserve MoE output while recreating its released cache")

        if minicpm:
            unload_all(service, ids)
            dense = generate(service, DENSE, DENSE)
            mini = generate(service, MINICPM, MINICPM)
            alias = generate(service, "minicpm_task", MINICPM)
            state = completed(service)
            models = ROUTER.model_states(state)
            check(state["resident_models"] == 2
                  and all(models[name]["state"] == "ready" for name in (DENSE, MINICPM)),
                  "MiniCPM5 and dense models did not remain resident together")
            check(fingerprint(alias) == fingerprint(mini), "MiniCPM5 alias changed its response")
            code, preview = service.json("/api/context", ROUTER.body("minicpm_task", max_tokens=2))
            check(code == 200 and preview["model"] == MINICPM and preview["context"] == 512
                  and preview["prompt_tokens"] == mini["usage"]["prompt_tokens"],
                  "MiniCPM5 embedded template/tokenizer accounting was not model-specific")
            observations["minicpm5"] = fingerprint(mini)
            completed(service)
            check(service.json("/api/router/unload", {"model": MINICPM})[0] == 200,
                  "idle MiniCPM5 unload failed")
            again = generate(service, MINICPM, MINICPM)
            check(fingerprint(again) == fingerprint(mini)
                  and again["usage"]["prompt_tokens_details"]["cached_tokens"] == 0,
                  "MiniCPM5 reload changed response or retained its released cache")
            checks.append("Enabled MiniCPM5 executes its embedded template with aliases, co-residency and consistent reload")

        state = completed(service)
        check(state["memory"]["host_reserved_bytes"]
              == sum(model["host_reservation_bytes"] for model in state["models"])
              <= state["memory"]["host_budget_bytes"], "mixed registry host reservations disagree")
        check(state["memory"]["expert_cache_policy"] == "mapped_experts_no_owned_cache",
              "managed CPU expert-cache policy is not observable")
        observations["released_snapshot"] = unload_all(service, ids)
        checks.append("Explicit unload releases every resident runtime, cached sequence, waiter and host/device reservation")
    return observations


def validate_auto_cpu(binary: Path, directory: Path, checks: list[str]) -> None:
    with ROUTER.server(binary, directory, configuration(only=MOE), backend="auto",
                       parallel=1, queue_timeout=30) as service:
        result = generate(service, "auto", MOE)
        check(result["choices"][0]["message"]["content"] == "AA", "Auto CPU MoE changed fixture output")
        state = completed(service)
        check(state["memory"]["shared_device"] is None
              and state["memory"]["device_reserved_bytes"] == 0,
              "managed Auto CPU-only model created GPU state")
        unload_all(service, [MOE])
    checks.append("Managed Auto selects CPU for MoE, serves the configured default and releases all reservations")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-minicpm5", action="store_true",
                        help="Fail unless the binary compiles and exercises MiniCPM5")
    args = parser.parse_args()
    binary = args.binary.resolve()
    check(binary.is_file(), "native binary does not exist")
    started = time.monotonic()
    checks: list[str] = []
    fixtures, rejections, observations = [], [], {}
    minicpm = None
    minicpm_outcome = "not_checked"
    scratch_path = None
    failure = None
    try:
        result = subprocess.run([str(binary), "capabilities"], cwd=ROOT, check=True,
                                capture_output=True, text=True, encoding="utf-8", timeout=20)
        capabilities = json.loads(result.stdout)
        check(capabilities.get("engine") == "nextora-native", "binary is not the native Nextora engine")
        minicpm = capabilities.get("experimental_minicpm5", {}).get("compiled")
        check(isinstance(minicpm, bool), "binary omits the explicit MiniCPM5 compilation capability")
        check(not args.require_minicpm5 or minicpm, "--require-minicpm5 requested but the binary lacks experimental-minicpm5")
        checks.append("Native binary exposes an explicit MiniCPM5 feature capability and satisfies requested feature requirements")
        with tempfile.TemporaryDirectory(prefix="nextora-managed-models-") as temporary:
            scratch_path = temporary
            directory = Path(temporary)
            fixtures = copy_fixtures(directory)
            print("Checking managed architecture and backend admission", flush=True)
            rejections = validate_policy(binary, directory, minicpm, checks)
            if not minicpm:
                minicpm_outcome = "disabled_admission_rejection_verified"
            print("Checking mixed CPU models, aliases, contexts, caches and residency", flush=True)
            observations = validate_mixed(binary, directory, minicpm, checks)
            if minicpm:
                minicpm_outcome = "compiled_mixed_http_execution_verified"
            print("Checking automatic CPU selection for managed MoE", flush=True)
            validate_auto_cpu(binary, directory, checks)
    except BaseException as error:
        failure = f"{type(error).__name__}: {error}"
        raise
    finally:
        report = {
            "schema": "nextora.validation.managed_router_models.v1",
            "status": "failed" if failure else "passed", "failure": failure,
            "checks_passed": len(checks), "checks": checks, "checks_skipped": 0,
            "backend": "cpu", "binary_sha256": ROUTER.sha256(binary),
            "validator_sha256": ROUTER.sha256(Path(__file__).resolve()),
            "helper_sha256": {
                name: ROUTER.sha256(ROOT / "scripts" / name)
                for name in ("validate-native-router.py", "native-fixtures.py")
            },
            "minicpm5": {"compiled": minicpm, "required": args.require_minicpm5,
                         "outcome": minicpm_outcome},
            "fixtures": fixtures, "policy_rejections": rejections,
            "observations": observations, "elapsed_seconds": time.monotonic() - started,
            "pretrained_model_quality_tested": False,
            "physical_gpu_performance_tested": False,
            "scope": "Real local HTTP/SSE over committed untrained dense Qwen3/Qwen3 MoE and enabled MiniCPM5 fixtures; Rust tests provide the ordinary-CPU numerical oracle",
        }
        serialized = json.dumps(report, indent=2)
        if scratch_path:
            serialized = serialized.replace(scratch_path, "<synthetic-model-directory>")
            serialized = serialized.replace(scratch_path.replace("\\", "\\\\"), "<synthetic-model-directory>")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
        print(serialized)


if __name__ == "__main__":
    main()
