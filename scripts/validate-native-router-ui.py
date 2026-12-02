#!/usr/bin/env python3
"""Exercise the embedded model-router controls in a real Chromium browser.

Runs only against an isolated authenticated loopback service with synthetic
dense Qwen3 checkpoints. No external network requests are allowed by the browser.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("native_router_validation", ROOT / "scripts/validate-native-router.py")
assert SPEC is not None and SPEC.loader is not None
router = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = router
SPEC.loader.exec_module(router)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chromium", type=Path, default=Path("/usr/bin/chromium"))
    parser.add_argument("--screenshots-dir", type=Path)
    args = parser.parse_args()
    binary = args.binary.resolve()
    started = time.monotonic()
    checks = []
    errors = []
    failure = None
    screenshots = []

    def check(name: str, condition: bool, detail=None) -> None:
        if not condition:
            raise AssertionError(name + (": " + json.dumps(detail) if detail is not None else ""))
        checks.append(name)

    def screenshot(page, name: str) -> None:
        if args.screenshots_dir:
            args.screenshots_dir.mkdir(parents=True, exist_ok=True)
            path = args.screenshots_dir / name
            page.screenshot(path=str(path), full_page=True)
            screenshots.append(name)

    try:
        from playwright.sync_api import sync_playwright

        with tempfile.TemporaryDirectory(prefix="nextora-router-ui-") as temporary:
            directory = Path(temporary)
            for name, token in (("a.gguf", "A"), ("b.gguf", "B"),
                                ("c.gguf", "C"), ("failure.gguf", "D")):
                router.make_fixture(directory / name, token, context=4096)
            config = router.configuration(resident=3)
            for model in config["models"]:
                model.update({"ctx": 4096, "max_tokens": 128})
            with router.server(binary, directory, config, backend="cpu", queue_timeout=30) as service:
                origin = f"http://127.0.0.1:{service.port}"
                with sync_playwright() as playwright:
                    browser = playwright.chromium.launch(executable_path=str(args.chromium), headless=True)
                    try:
                        context = browser.new_context(viewport={"width": 1440, "height": 1080},
                                                      reduced_motion="reduce")
                        context.route("**/*", lambda route: route.continue_()
                                      if route.request.url.startswith(origin + "/") else route.abort())
                        page = context.new_page()
                        page.set_default_timeout(20000)
                        page.on("pageerror", lambda error: errors.append(str(error)))
                        page.goto(origin + "/", wait_until="domcontentloaded")
                        page.locator("#auth-panel").wait_for(state="visible")
                        page.locator("#api-key").fill(router.KEY)
                        page.locator("#unlock").click()
                        page.locator("#auth-panel").wait_for(state="hidden")
                        page.locator("#router").wait_for(state="visible")
                        page.wait_for_function("() => document.querySelector('#chat-router-target').options.length >= 4")
                        check("Authenticated router panel and model/task selector are visible while all models are cold",
                              page.locator("#router-nav").is_visible()
                              and page.locator("#chat-router-field").is_visible()
                              and "0 resident" in page.locator("#router-summary").inner_text())
                        options = page.locator("#chat-router-target option").evaluate_all("items => items.map(item => ({value: item.value, label: item.textContent}))")
                        check("Exact model IDs override colliding aliases without duplicate or misleading options",
                              len({item["value"] for item in options}) == len(options)
                              and next(item for item in options if item["value"] == "a.gguf")["label"] == "a.gguf")
                        check("Conflicting single-model setup panels are hidden in router mode",
                              all(page.locator("#" + name).is_hidden()
                                  for name in ("tuning", "hub", "configuration")))
                        check("Router panel labels host reservations as planning rather than measured process memory",
                              "not process RAM measurements" in page.locator("#router-memory").inner_text())

                        def generate(selection: str | None, prompt: str, expected: str,
                                     request_model: str) -> None:
                            if selection is not None:
                                page.locator("#chat-router-target").select_option(selection)
                                page.wait_for_function("() => document.querySelector('#chat-log').childElementCount === 0")
                            page.locator("#chat-limit").fill("4")
                            page.locator("#chat-prompt").fill(prompt)
                            with page.expect_response(lambda response:
                                    urlsplit(response.url).path == "/v1/chat/completions"
                                    and response.request.method == "POST") as generated:
                                page.locator("#chat-send").click()
                            result = generated.value
                            router.check(result.status == 200, "browser generation failed")
                            document = result.request.post_data_json
                            router.check(document["model"] == request_model,
                                         "browser sent the wrong routing target: " + json.dumps(document))
                            page.wait_for_function("expected => { const replies = document.querySelectorAll('#chat-log .chat-message p'); return replies.length > 0 && replies[replies.length - 1].textContent === expected && document.querySelector('#chat-stop').hidden; }",
                                                   arg=expected)

                        generate("small", "hello", "AAAA", "small")
                        check("A task alias cold-loads its model and renders the exact streamed answer",
                              "a.gguf" in page.locator("#chat-model").inner_text()
                              and page.locator("#chat-log .chat-message").count() == 2)
                        generate("writer", "a different task", "BBBB", "writer")
                        check("Changing task selection clears the conversation and executes a different model",
                              "b.gguf" in page.locator("#chat-model").inner_text()
                              and "AAAA" not in page.locator("#chat-log").inner_text()
                              and page.locator("#chat-log .chat-message").count() == 2)
                        generate(None, "continue", "BBBB", "b.gguf")
                        check("A subsequent conversation turn keeps the resolved concrete model",
                              page.locator("#chat-log .chat-message").count() == 4)
                        page.locator("#chat-clear").click()
                        page.wait_for_function("() => document.querySelector('#chat-log').childElementCount === 0")
                        generate(None, "a fresh conversation", "BBBB", "writer")
                        check("Clear chat resets history and resolves the selected alias again",
                              page.locator("#chat-log .chat-message").count() == 2)

                        row = page.locator("#router-models .router-model").filter(has=page.locator("strong", has_text="c.gguf"))
                        with page.expect_response(lambda response:
                                urlsplit(response.url).path == "/api/router/preload"
                                and response.request.method == "POST") as loaded:
                            row.get_by_role("button", name="Preload", exact=True).click()
                        router.check(loaded.value.status == 200, "browser preload failed")
                        page.wait_for_function("() => document.querySelector('#router-summary').textContent.includes('3 resident')")
                        check("Preload control loads a third model and updates live residency counts",
                              router.model_states(router.router_status(service))["c.gguf"]["state"] == "ready"
                              and row.get_by_role("button", name="Preload", exact=True).is_disabled())
                        with page.expect_response(lambda response:
                                urlsplit(response.url).path == "/api/router/unload"
                                and response.request.method == "POST") as unloaded:
                            row.get_by_role("button", name="Unload", exact=True).click()
                        router.check(unloaded.value.status == 200, "browser unload failed")
                        page.wait_for_function("() => document.querySelector('#router-summary').textContent.includes('2 resident')")
                        check("Unload control releases idle residency and keeps the selected chat model usable",
                              router.model_states(router.router_status(service))["c.gguf"]["state"] == "unloaded"
                              and page.locator("#chat-router-target").input_value() == "writer")

                        desktop = page.evaluate("() => ({width: innerWidth, scroll: document.documentElement.scrollWidth})")
                        check("Desktop router layout has no horizontal overflow",
                              desktop["scroll"] <= desktop["width"] + 1, desktop)
                        screenshot(page, "native-router-desktop.png")
                        page.set_viewport_size({"width": 390, "height": 844})
                        page.locator("#router").scroll_into_view_if_needed()
                        mobile = page.evaluate("() => ({width: innerWidth, scroll: document.documentElement.scrollWidth})")
                        check("Mobile router layout has no horizontal overflow",
                              mobile["scroll"] <= mobile["width"] + 1, mobile)
                        screenshot(page, "native-router-mobile.png")
                        with page.expect_response(lambda response:
                                urlsplit(response.url).path == "/api/router/preload"
                                and response.request.method == "POST") as mobile_preload:
                            row.get_by_role("button", name="Preload", exact=True).click()
                        check("Mobile preload button performs the actual authenticated operation",
                              mobile_preload.value.status == 200)
                        page.locator("#chat-router-target").select_option("a.gguf")
                        speed_requests = []
                        page.on("request", lambda request: speed_requests.append(request.post_data_json)
                                if request.method == "POST"
                                and urlsplit(request.url).path == "/v1/chat/completions" else None)
                        page.locator("#speed-test summary").click()
                        page.locator("#speed-run").click()
                        page.wait_for_function("() => document.querySelectorAll('#speed-results li').length === 1")
                        measured = page.locator("#speed-results li").inner_text()
                        check("Speed comparison uses one concrete model, its output cap and the reported execution backend",
                              len(speed_requests) == 3
                              and {item["model"] for item in speed_requests} == {"a.gguf"}
                              and all(item["max_tokens"] == 128 for item in speed_requests)
                              and "a.gguf" in measured and "cpu" in measured
                              and "256 generated tokens" in measured, measured)
                        check("No uncaught JavaScript errors occurred", not errors, errors)
                        check("The API key is not stored in browser local or session storage",
                              page.evaluate("key => !JSON.stringify(localStorage).includes(key) && !JSON.stringify(sessionStorage).includes(key)", router.KEY))
                        page.reload(wait_until="domcontentloaded")
                        page.locator("#auth-panel").wait_for(state="visible")
                        check("Reload requires the in-memory API key again", page.locator("#api-key").input_value() == "")
                        context.close()
                    finally:
                        browser.close()
    except BaseException as error:
        failure = f"{type(error).__name__}: {error}"
        raise
    finally:
        report = {"schema": "nextora.validation.router-ui.v1",
                  "status": "failed" if failure else "passed", "failure": failure,
                  "checks_passed": len(checks), "checks": checks, "page_errors": errors,
                  "binary_sha256": router.sha256(binary), "backend": "cpu",
                  "browser": "Chromium", "viewports": [{"width": 1440, "height": 1080}, {"width": 390, "height": 844}],
                  "screenshots": screenshots, "elapsed_seconds": time.monotonic() - started,
                  "pretrained_model_quality_tested": False,
                  "scope": "Actual embedded browser controls, HTTP and synthetic dense Qwen3 generation"}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
