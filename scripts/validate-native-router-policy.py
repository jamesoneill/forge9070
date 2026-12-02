#!/usr/bin/env python3
"""Exercise route previews, alias admission and independent waiting-body limits.

Uses the actual native HTTP service and original untrained Qwen3 fixtures. These
checks establish selection and accounting behavior, not learned routing accuracy,
pretrained language quality or physical GPU performance.
"""
from __future__ import annotations

import argparse
import http.client
import importlib.util
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "nextora_router_policy_helpers", ROOT / "scripts/validate-native-router.py")
assert SPEC is not None and SPEC.loader is not None
R = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = R
SPEC.loader.exec_module(R)
check = R.check


def preview(service, model: str, **limits) -> dict:
    status, result = service.json("/api/router/resolve", {"model": model, **limits})
    check(status == 200, f"route preview failed: {status} {result}")
    check(result["schema"] == "nextora.router.route.v1"
          and result["snapshot_only"] is True
          and result["reservation_performed"] is False
          and result["prompt_fit_checked"] is False,
          "preview overstates its admission/tokenization scope")
    return result


def accounting(snapshot: dict) -> dict:
    return {
        "resident": snapshot["resident_models"], "loading": snapshot["loading"],
        "waiters": snapshot["waiters"], "waiter_bytes": snapshot["waiter_bytes"],
        "active_leases": snapshot["active_leases"],
        "host": snapshot["memory"]["host_reserved_bytes"],
        "device": snapshot["memory"]["device_reserved_bytes"],
        "models": {m["id"]: [m["state"], m["load_attempts"], m["loads"]]
                   for m in snapshot["models"]},
    }


def quiet(service) -> dict:
    return service.wait_for(lambda value: value["admission"]["active"] == 0
                            and value["admission"]["queued"] == 0
                            and value["router"]["active_leases"] == 0
                            and value["router"]["waiters"] == 0)


def configuration(**changes) -> dict:
    config = R.configuration(resident=4, parallel=1)
    for model in config["models"]:
        model.update(ctx=256, max_tokens=8)
    config["models"][0]["max_tokens"] = 4
    config["aliases"].update(recovery=["failure.gguf", "c.gguf"],
                             failed_only=["failure.gguf"])
    config.update(changes)
    return config


def validate_preview_and_limits(binary: Path, directory: Path, backend: str,
                                checks: list[str]) -> None:
    with R.server(binary, directory, configuration(), backend=backend,
                  queue_timeout=30) as service:
        initial = accounting(R.router_status(service))
        check(service.request("/api/router/resolve", {"model": "small"}, auth=False)[0] == 401,
              "preview accepted an unauthenticated request")
        for headers, expected in [
            ({"Origin": "https://unrelated.invalid", "Content-Type": "application/json"}, 403),
            ({"Content-Type": "text/plain"}, 400),
        ]:
            connection = http.client.HTTPConnection("127.0.0.1", service.port, timeout=5)
            try:
                connection.request("POST", "/api/router/resolve", '{"model":"small"}',
                                   {"Authorization": "Bearer " + R.KEY, **headers})
                response = connection.getresponse()
                check(response.status == expected, "preview bypassed transport/origin validation")
                response.read()
            finally:
                connection.close()
        checks.append("Route preview retains Bearer, Origin and JSON transport enforcement")

        invalid = [[], {"model": "small", "prompt": "ignored"}, {"model": None},
                   {"model": ""}, {"model": "small", "max_tokens": None},
                   {"model": "small", "max_tokens": 0},
                   {"model": "small", "max_tokens": -1},
                   {"model": "small", "max_tokens": 1.5},
                   {"model": "small", "max_tokens": "4"},
                   {"model": "small", "max_tokens": 4, "max_completion_tokens": 5}]
        for document in invalid:
            check(service.request("/api/router/resolve", document)[0] == 400,
                  "invalid preview was accepted: " + json.dumps(document))
        check(service.request("/api/router/resolve", {"model": "missing"})[0] == 404,
              "unknown preview destination was accepted")
        checks.append("Malformed preview fields and conflicting token limits fail without loading")

        ordinary = preview(service, "small")
        check(ordinary["routable"] and ordinary["selected_model"] == "a.gguf"
              and ordinary["requested_output_tokens"] is None,
              "omitted output limit did not preserve configured-order selection")
        constrained = preview(service, "small", max_tokens=6)
        candidates = {item["model"]: item for item in constrained["candidates"]}
        check(constrained["selected_model"] == "b.gguf"
              and candidates["a.gguf"]["exclusion_reason"] == "output_limit_exceeded"
              and candidates["a.gguf"]["rank"] is None
              and candidates["b.gguf"]["rank"] == 1,
              "output cap preview did not explain the selected candidate")
        equivalent = preview(service, "small", max_completion_tokens=6)
        check(equivalent["selected_model"] == constrained["selected_model"],
              "token-limit spellings use different policies")
        check(accounting(R.router_status(service)) == initial,
              "route preview changed residency, waiting credits or reservations")
        checks.append("Cold route previews explain output exclusions and leave all resource counters unchanged")

        for model in ("small", "a.gguf"):
            result = preview(service, model, max_tokens=9)
            check(result["routable"] is False and result["selected_model"] is None
                  and result["selection_error"]["status"] == 400,
                  "an impossible output limit was presented as routable")
            check(service.request("/v1/chat/completions", R.body(model, max_tokens=9))[0] == 400,
                  "generation accepted an impossible model output limit")
        check(accounting(R.router_status(service)) == initial,
              "rejected output limits triggered model loading")
        checks.append("Impossible alias and exact-ID limits fail before loading; colliding aliases never redirect exact IDs")

        result = R.response(service, "small", "BBBBBB", max_tokens=6)
        states = R.model_states(R.router_status(service))
        check(result["model"] == "b.gguf" and states["a.gguf"]["load_attempts"] == 0
              and states["b.gguf"]["loads"] == 1,
              "output-aware alias loaded an ineligible model")
        checks.append("A cold alias loads only the model that can satisfy its explicit output limit")

        check(service.request("/api/router/unload", {"model": "b.gguf"})[0] == 200,
              "could not reset the omitted-limit scenario")
        request = R.body("small")
        del request["max_tokens"]
        status, result = service.json("/v1/chat/completions", request)
        check(status == 200 and result["model"] == "a.gguf"
              and result["usage"]["completion_tokens"] == 4,
              "omitted limit was replaced with the preliminary parser's1024 default")
        checks.append("Omitted output limits use the selected model's actual default")

        request = R.body("small", max_completion_tokens=6)
        del request["max_tokens"]
        status, result = service.json("/v1/chat/completions", request)
        check(status == 200 and result["model"] == "b.gguf"
              and result["choices"][0]["message"]["content"] == "BBBBBB",
              "max_completion_tokens did not govern actual alias acquisition")
        status, context = service.json("/api/context", request)
        check(status == 200 and context["model"] == "b.gguf"
              and context["reserved_output_tokens"] == 6,
              "context preview did not use the same selection constraints")
        before = accounting(R.router_status(service))
        check(service.request("/v1/chat/completions",
                              R.body("c.gguf", max_tokens=4, max_completion_tokens=5))[0] == 400,
              "disagreeing limit fields were accepted")
        check(accounting(R.router_status(service)) == before,
              "invalid token fields changed model accounting")
        checks.append("Both token-limit spellings drive chat/context selection; disagreement fails before loading")

        hidden = directory / "failure.unavailable"
        (directory / "failure.gguf").rename(hidden)
        try:
            check(service.request("/v1/chat/completions", R.body("failure.gguf"))[0] == 503,
                  "unavailable source did not enter a failed state")
            report = preview(service, "recovery", max_tokens=4)
            check(report["selected_model"] == "c.gguf"
                  and any(item["model"] == "failure.gguf"
                          and item["exclusion_reason"] == "retry_cooldown"
                          for item in report["candidates"]),
                  "alias did not avoid a currently unavailable model")
            unavailable = preview(service, "failed_only")
            check(not unavailable["routable"]
                  and unavailable["selection_error"]["status"] == 503,
                  "all-unavailable alias did not explain its temporary error")
            check(service.request("/v1/chat/completions", R.body("failure.gguf"))[0] == 503,
                  "explicit failed ID was silently redirected")
            R.response(service, "recovery", "CCCC")
        finally:
            hidden.rename(directory / "failure.gguf")
        checks.append("Aliases avoid active failure cooldowns; explicit failed IDs retain their errors")
        quiet(service)


def busy_limits(backend: str) -> tuple[int, int]:
    # Standard Vulkan attention dispatches one workgroup per context position.
    # Match the proven router fixture bounds so llvmpipe supports the graph;
    # state/unfinished-request assertions below still establish actual overlap.
    return (32768, 16384) if backend == "vulkan" else (131072, 65536)


def busy_configuration(backend: str, **changes) -> dict:
    config = R.configuration(resident=4, parallel=1)
    context, output = busy_limits(backend)
    for model in config["models"]:
        model.update(ctx=context, max_tokens=output)
    config.update(changes)
    return config


def validate_busy_selection(binary: Path, directory: Path, backend: str,
                            checks: list[str]) -> None:
    config = busy_configuration(backend)
    with R.server(binary, directory, config, backend=backend,
                  parallel=2, queue_timeout=30) as service:
        R.response(service, "a.gguf", "AAAA")
        R.response(service, "b.gguf", "BBBB")
        jobs = []
        try:
            active = R.Job(service, R.body("a.gguf", max_tokens=busy_limits(backend)[1],
                                           stream=True))
            jobs.append(active)
            service.wait_for(lambda value: value["admission"]["active"] == 1
                             and R.model_states(value["router"])["a.gguf"]["active_leases"] == 1)
            waiting = R.Job(service, R.body("a.gguf", stream=True))
            jobs.append(waiting)
            service.wait_for(lambda value: R.model_states(value["router"])["a.gguf"]["waiters"] == 1)
            decision = preview(service, "small", max_tokens=4)
            candidates = {item["model"]: item for item in decision["candidates"]}
            check(decision["selected_model"] == "b.gguf"
                  and not candidates["a.gguf"]["can_admit_now"]
                  and candidates["b.gguf"]["can_admit_now"],
                  "idle destination did not outrank a saturated destination and its waiter")
            result = R.response(service, "small", "BBBB")
            check(result["model"] == "b.gguf" and not active.done.is_set()
                  and not waiting.done.is_set(),
                  "alias did not complete independently while the busy model remained occupied")
            checks.append("An alias executes on an idle model while its earlier destination and FIFO waiter remain busy")
        finally:
            for job in reversed(jobs):
                job.cancel()
        quiet(service)
        check(R.router_status(service)["waiter_bytes"] == 0,
              "cancelled per-model waiters retained body credits")
        checks.append("Alias traffic and cancelled exact-ID waiters release all admission credits")


def validate_waiting_budgets(binary: Path, directory: Path, backend: str,
                             checks: list[str]) -> None:
    for label, max_waiters, body_mib, padding in [("body", 8, 1, 700000),
                                                 ("count", 1, 8, 0)]:
        config = busy_configuration(backend, max_waiters=max_waiters,
                                    max_waiting_body_mib=body_mib)
        with R.server(binary, directory, config, backend=backend,
                      parallel=1, queue_timeout=30) as service:
            R.response(service, "a.gguf", "AAAA")
            jobs = []
            try:
                active = R.Job(service, R.body("a.gguf", max_tokens=busy_limits(backend)[1],
                                               stream=True))
                jobs.append(active)
                service.wait_for(lambda value: value["admission"]["active"] == 1)
                # User metadata increases the real buffered body without adding
                # prompt tokens or making the eventual model context invalid.
                document = R.body("a.gguf", stream=True, user="validation-" + "x" * padding)
                first = R.Job(service, document)
                jobs.append(first)
                snapshot = service.wait_for(lambda value: value["router"]["waiters"] == 1)["router"]
                check(snapshot["limits"]["max_waiter_bytes"] == body_mib * 1024 * 1024,
                      "explicit waiting-body limit was not applied")
                check(snapshot["waiter_bytes"] < body_mib * 1024 * 1024,
                      "first waiter exceeded the configured byte limit")
                if label == "body":
                    check(snapshot["waiters"] < max_waiters
                          and snapshot["waiter_bytes"] > 600000,
                          "body exhaustion setup also exhausted the count limit")
                status, _ = service.json("/v1/chat/completions", document)
                check(status == 429 and not active.done.is_set() and not first.done.is_set(),
                      f"{label} limit did not independently reject the additional waiter")
                first.cancel()
                cleared = service.wait_for(lambda value: value["router"]["waiters"] == 0
                                           and value["router"]["waiter_bytes"] == 0)["router"]
                check(cleared["active_leases"] == 1, "waiting cancellation changed the active model lease")
                replacement = R.Job(service, R.body("a.gguf", stream=True))
                jobs.append(replacement)
                service.wait_for(lambda value: value["router"]["waiters"] == 1)
                check(not replacement.done.is_set(), "released waiting credits could not be reused")
                replacement.cancel()
                service.wait_for(lambda value: value["router"]["waiters"] == 0
                                 and value["router"]["waiter_bytes"] == 0)
                checks.append(f"Independent waiting {label} budget rejects overflow and cancellation restores reusable credits")
            finally:
                for job in reversed(jobs):
                    job.cancel()
            quiet(service)


def validate_invalid_configuration(binary: Path, directory: Path,
                                   checks: list[str]) -> None:
    for limit in (0, -1, 32769, 1.5, "1"):
        path = directory / "invalid-router.json"
        path.write_text(json.dumps(configuration(max_waiting_body_mib=limit)))
        result = subprocess.run(
            [str(binary), "serve", "--models-dir", str(directory),
             "--router-config", str(path), "--backend", "cpu"],
            cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=15)
        semantic_limit = type(limit) is int and limit in (0, 32769)
        expected_error = ("max_waiting_body_mib" in result.stdout if semantic_limit else
                          "parse router config" in result.stdout
                          and ("invalid type" in result.stdout or "invalid value" in result.stdout)
                          and "usize" in result.stdout)
        check(result.returncode != 0 and expected_error,
              "invalid waiting-byte configuration was not rejected by the expected validation: "
              + result.stdout)
    checks.append("Waiting-body configuration rejects zero, overflow, negative and non-integer limits")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "vulkan"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    binary, output = args.binary.resolve(), args.output.resolve()
    check(binary.is_file(), "native executable does not exist")
    check(output not in {binary, Path(__file__).resolve()}, "output would overwrite an input")
    checks: list[str] = []
    started = time.monotonic()
    report = {"schema": "nextora.validation.router-policy.v1", "status": "running",
              "backend": args.backend, "platform": platform.system(),
              "binary_sha256": R.sha256(binary),
              "validator_sha256": R.sha256(Path(__file__).resolve()),
              "helper_sha256": R.sha256(ROOT / "scripts/validate-native-router.py"),
              "busy_context_tokens": busy_limits(args.backend)[0],
              "busy_output_tokens": busy_limits(args.backend)[1],
              "checks": checks,
              "pretrained_model_quality_tested": False, "learned_routing_tested": False,
              "physical_gpu_performance_tested": False, "network_used": False}
    temporary_path = None
    try:
        with tempfile.TemporaryDirectory(prefix="nextora-router-policy-") as temporary:
            temporary_path = temporary
            directory = Path(temporary)
            report["fixtures"] = [
                R.make_fixture(directory / name, token, context=busy_limits(args.backend)[0],
                               layers=1 if args.backend == "vulkan" else 4,
                               template=R.SHORT_TEMPLATE)
                for name, token in [("a.gguf", "A"), ("b.gguf", "B"),
                                    ("c.gguf", "C"), ("failure.gguf", "D")]]
            print("Checking preview, explicit output limits and failure cooldown", flush=True)
            validate_preview_and_limits(binary, directory, args.backend, checks)
            print("Checking available-model selection and waiter cleanup", flush=True)
            validate_busy_selection(binary, directory, args.backend, checks)
            print("Checking independent waiting count/body budgets", flush=True)
            validate_waiting_budgets(binary, directory, args.backend, checks)
            validate_invalid_configuration(binary, directory, checks)
            report["status"] = "passed"
    except BaseException as error:
        report.update(status="failed", failure=f"{type(error).__name__}: {error}")
        raise
    finally:
        report.update(checks_passed=len(checks), elapsed_seconds=time.monotonic() - started)
        text = json.dumps(report, indent=2, allow_nan=False)
        if temporary_path:
            text = text.replace(temporary_path, "<synthetic-model-directory>")
            text = text.replace(temporary_path.replace("\\", "\\\\"), "<synthetic-model-directory>")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n")
        print(text)


if __name__ == "__main__":
    main()
