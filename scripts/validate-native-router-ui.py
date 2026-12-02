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
            extra_models = [f"tiny-{index:02d}.gguf" for index in range(31)]
            for name in extra_models:
                router.make_fixture(directory / name, "T",
                                    context=32768 if name == extra_models[-1] else 4096,
                                    layers=4 if name == extra_models[-1] else 1)
            config = router.configuration(resident=3)
            config["models"].extend({"id": name, "parallel": 1} for name in extra_models)
            config["aliases"]["archive"] = extra_models[-2:]
            narrow_id = extra_models[-4]
            config["aliases"]["roomy"] = [narrow_id, "b.gguf"]
            config["aliases"]["retry"] = [narrow_id, "failure.gguf"]
            for model in config["models"]:
                model.update({"ctx": 4096, "max_tokens": 128})
                if model["id"] == narrow_id:
                    model["max_tokens"] = 4
            config["models"][-1].update({"ctx": 32768, "max_tokens": 16384})
            with router.server(binary, directory, config, backend="cpu", queue_timeout=30) as service:
                origin = f"http://127.0.0.1:{service.port}"
                with sync_playwright() as playwright:
                    browser = playwright.chromium.launch(executable_path=str(args.chromium), headless=True)
                    try:
                        context = browser.new_context(viewport={"width": 1440, "height": 1080},
                                                      reduced_motion="reduce", locale="en-GB")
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

                        def visible_ids() -> list[str]:
                            return page.locator("#router-models .router-model").evaluate_all(
                                "items => items.map(item => item.dataset.modelId)")

                        def model_row(model_id: str):
                            return page.locator("#router-models .router-model").filter(
                                has=page.locator("strong", has_text=model_id))

                        def refresh_browser() -> None:
                            with page.expect_response(lambda response:
                                    urlsplit(response.url).path == "/v1/status") as refreshed:
                                # A programmatic click preserves the user's existing keyboard focus.
                                page.locator("#refresh-status").evaluate("button => button.click()")
                            router.check(refreshed.value.status == 200, "browser status refresh failed")

                        check("A 35-model registry renders at most 25 rows with explicit page controls",
                              len(config["models"]) == 35 and len(visible_ids()) == 25
                              and "35 registered" in page.locator("#router-summary").inner_text()
                              and page.locator("#router-page").inner_text() == "Page 1 of 2"
                              and page.locator("#router-previous").is_disabled())
                        selected_before_search = page.locator("#chat-router-target").input_value()
                        page.locator("#router-search").fill("ARCHIVE")
                        check("Model search includes task aliases without changing the selected chat target",
                              visible_ids() == extra_models[-2:]
                              and page.locator("#chat-router-target").input_value() == selected_before_search)
                        page.locator("#router-search").fill("a.gguf")
                        check("Search respects exact-ID precedence over a colliding task alias",
                              visible_ids() == ["a.gguf"])
                        a_row = model_row("a.gguf")
                        check("Model cards expose their configured context, output and request-slot limits",
                              "Context: 4,096 tokens" in a_row.inner_text()
                              and "Output limit: 128 tokens" in a_row.inner_text()
                              and "2 request slots" in a_row.inner_text())
                        page.locator("#router-search").fill("no-such-model")
                        check("An empty search explains how to recover without changing chat selection",
                              not visible_ids() and page.locator("#router-empty").is_visible()
                              and page.locator("#chat-router-target").input_value() == selected_before_search)
                        page.locator("#router-reset").click()
                        page.locator("#router-next").click()
                        check("The next page exposes the remaining models without exceeding the row bound",
                              len(visible_ids()) == 10 and extra_models[-1] in visible_ids()
                              and page.locator("#router-page").inner_text() == "Page 2 of 2"
                              and page.locator("#router-next").is_disabled())
                        later = model_row(extra_models[-2])
                        with page.expect_response(lambda response:
                                urlsplit(response.url).path == "/api/router/preload"
                                and response.request.method == "POST") as later_loaded:
                            later.get_by_role("button", name="Preload", exact=True).click()
                        router.check(later_loaded.value.status == 200, "later-page preload failed")
                        page.wait_for_function(
                            "id => [...document.querySelectorAll('#router-models .router-model')].find(row => row.dataset.modelId === id)?.querySelector('[data-action=unload]')?.disabled === false",
                            arg=extra_models[-2])
                        current = router.model_states(router.router_status(service))[extra_models[-2]]
                        check("A later-page preload performs actual loading and displays its memory reservations",
                              current["state"] == "ready" and current["host_reservation_bytes"] > 0
                              and f'{current["host_reservation_bytes"] / 1048576:.1f} MiB host'
                              in later.locator(".router-model-memory").inner_text()
                              and not later.locator(".router-model-plan").is_hidden()
                              and page.locator("#router-page").inner_text() == "Page 2 of 2")
                        later.get_by_role("button", name="Unload", exact=True).evaluate(
                            "button => { window.routerFocusProbe = button; button.focus(); }")
                        code, _ = service.json("/api/router/preload", {"model": extra_models[-3]})
                        router.check(code == 200, "focus-check companion preload failed")
                        refresh_browser()
                        page.wait_for_function(
                            "id => [...document.querySelectorAll('#router-models .router-model')].find(row => row.dataset.modelId === id)?.querySelector('[data-action=unload]')?.disabled === false",
                            arg=extra_models[-3])
                        check("A real status change preserves the current page, row node and keyboard focus",
                              page.evaluate("() => window.routerFocusProbe.isConnected && document.activeElement === window.routerFocusProbe")
                              and page.locator("#router-page").inner_text() == "Page 2 of 2")
                        code, _ = service.json("/api/router/unload", {"model": extra_models[-3]})
                        router.check(code == 200, "focus-check companion unload failed")
                        with page.expect_response(lambda response:
                                urlsplit(response.url).path == "/api/router/unload"
                                and response.request.method == "POST") as later_unloaded:
                            later.get_by_role("button", name="Unload", exact=True).click()
                        router.check(later_unloaded.value.status == 200, "later-page unload failed")
                        page.wait_for_function("() => document.querySelector('#router-summary').textContent.includes('0 resident')")
                        page.locator("#router-state").select_option("ready")
                        check("State filters track real residency and clamp the page after the result count changes",
                              not visible_ids() and page.locator("#router-empty").is_visible()
                              and page.locator("#router-pagination").is_hidden())
                        page.locator("#router-reset").click()

                        def generate(selection: str | None, prompt: str, expected: str,
                                     request_model: str, output_tokens: int = 4) -> None:
                            if selection is not None:
                                page.locator("#chat-router-target").select_option(selection)
                                page.wait_for_function("() => document.querySelector('#chat-log').childElementCount === 0")
                            page.locator("#chat-limit").fill(str(output_tokens))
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

                        refresh_browser()
                        page.locator("#router-state").select_option("ready")
                        page.wait_for_function(
                            "() => JSON.stringify([...document.querySelectorAll('#router-models .router-model')].map(row => row.dataset.modelId)) === JSON.stringify(['a.gguf', 'b.gguf'])")
                        check("Ready-state filtering lists actual resident models and retains chat affinity",
                              visible_ids() == ["a.gguf", "b.gguf"]
                              and page.locator("#chat-router-target").input_value() == "writer")
                        page.locator("#router-search").fill("writer")
                        model_row("b.gguf").get_by_role("button", name="Use in chat", exact=True).click()
                        check("Use in chat selects an exact filtered model and resets the previous conversation",
                              page.locator("#chat-router-target").input_value() == "b.gguf"
                              and page.locator("#chat-log .chat-message").count() == 0
                              and page.locator("#chat-prompt").evaluate("node => document.activeElement === node"))
                        generate(None, "use the selected model", "BBBB", "b.gguf")
                        check("The registry's chat action generates with the selected concrete model",
                              page.locator("#chat-log .chat-message").count() == 2
                              and "b.gguf" in page.locator("#chat-model").inner_text())
                        generate("writer", "restore task selection", "BBBB", "writer")
                        page.locator("#router-state").select_option("all")
                        page.locator("#router-search").fill(narrow_id)
                        with page.expect_response(lambda response:
                                urlsplit(response.url).path == "/api/router/preload"
                                and response.request.method == "POST") as narrow_loaded:
                            model_row(narrow_id).get_by_role("button", name="Preload", exact=True).click()
                        router.check(narrow_loaded.value.status == 200, "mixed-cap model preload failed")
                        page.locator("#chat-router-target").select_option("roomy")
                        check("An unresolved alias exposes its largest configured output limit",
                              page.locator("#chat-limit").get_attribute("max") == "128")
                        page.locator("#chat-limit").fill("4")
                        page.locator("#chat-prompt").fill("count this narrow model's context")
                        with page.expect_response(lambda response:
                                urlsplit(response.url).path == "/api/context"
                                and response.request.method == "POST") as counted:
                            page.locator("#chat-count").click()
                        router.check(counted.value.status == 200, "mixed-cap context count failed")
                        router.check(counted.value.json()["model"] == narrow_id,
                                     "mixed-cap context count selected the wrong concrete model")
                        page.wait_for_function(
                            "() => !document.querySelector('#chat-count').disabled && document.querySelector('#chat-context').textContent.includes('4 output reserved')")
                        context_kept = (page.locator("#chat-limit").get_attribute("max") == "4"
                                        and page.locator("#chat-log .chat-message").count() == 0
                                        and not page.locator("#chat-clear").is_disabled())
                        page.locator("#chat-clear").click()
                        page.wait_for_function(
                            "() => document.querySelector('#chat-context').textContent === '' && document.querySelector('#chat-limit').max === '128'")
                        context_reset = page.locator("#chat-log .chat-message").count() == 0
                        generate(None, "use the first compatible model", "TTTT", "roomy")
                        page.locator("#chat-limit").fill("6")
                        check("Context counts survive resolution while preview and conversation affinity enforce and reset model limits",
                              context_kept and context_reset
                              and narrow_id in page.locator("#chat-model").inner_text()
                              and page.locator("#chat-limit").get_attribute("max") == "4"
                              and not page.locator("#chat-limit").evaluate("node => node.checkValidity()"))
                        page.locator("#chat-clear").click()
                        page.wait_for_function("() => document.querySelector('#chat-log').childElementCount === 0")
                        generate(None, "use a model with more output capacity", "BBBBBB", "roomy", output_tokens=6)
                        check("Clearing affinity lets a larger output request choose an eligible alias destination",
                              page.locator("#chat-limit").get_attribute("max") == "128"
                              and "b.gguf" in page.locator("#chat-model").inner_text())
                        code, _ = service.json("/api/router/unload", {"model": narrow_id})
                        router.check(code == 200, "mixed-cap model unload failed")
                        refresh_browser()
                        page.wait_for_function("() => document.querySelector('#router-summary').textContent.includes('2 resident')")
                        page.locator("#chat-prompt").fill("a draft with an unavailable selection")
                        stale_states = page.locator("#chat-router-target").evaluate("""select => {
                            const option = new Option('Stale model', 'unregistered-model');
                            select.append(option);
                            const results = ['', 'unregistered-model'].map(value => {
                                select.value = value;
                                select.dispatchEvent(new Event('change', {bubbles: true}));
                                const limit = document.getElementById('chat-limit');
                                return ['chat-send', 'chat-count', 'speed-run', 'chat-limit']
                                    .every(id => document.getElementById(id).disabled)
                                    && !limit.hasAttribute('max') && limit.value === '';
                            });
                            select.value = 'writer';
                            select.dispatchEvent(new Event('change', {bubbles: true}));
                            option.remove();
                            return results;
                        }""")
                        check("Empty and stale unknown routing targets disable chat, context and benchmarking",
                              stale_states == [True, True])
                        page.locator("#router-search").fill("c.gguf")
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
                              and page.locator("#chat-router-target").input_value() == "writer"
                              and page.locator("#router-search").input_value() == "c.gguf")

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

                        busy_id = extra_models[-1]
                        active = waiting = None
                        try:
                            page.locator("#router-search").fill(busy_id)
                            active = router.Job(service, router.body(busy_id, max_tokens=16384, stream=True))
                            service.wait_for(lambda data: router.model_states(data["router"])[busy_id]["active_leases"] == 1)
                            waiting = router.Job(service, router.body(busy_id, max_tokens=4, stream=True))
                            service.wait_for(lambda data: router.model_states(data["router"])[busy_id]["waiters"] >= 1)
                            refresh_browser()
                            page.wait_for_function(
                                "id => [...document.querySelectorAll('#router-models .router-model')].find(row => row.dataset.modelId === id)?.querySelector('.router-model-status')?.textContent.includes('1 waiting')",
                                arg=busy_id)
                            busy_row = model_row(busy_id)
                            check("Real active and waiting requests are visible and protect the unload control",
                                  "1 active requests" in busy_row.locator(".router-model-status").inner_text()
                                  and busy_row.get_by_role("button", name="Unload", exact=True).is_disabled())
                            busy_row.get_by_role("button", name="Use in chat", exact=True).click()
                            page.locator("#chat-limit").fill("4")
                            page.locator("#chat-prompt").fill("wait for this busy model")
                            page.locator("#chat-send").click()
                            service.wait_for(lambda data: router.model_states(data["router"])[busy_id]["waiters"] >= 2)
                            page.locator("#router-search").fill("a.gguf")
                            page.wait_for_function("() => document.querySelector('#router-models [data-action=chat]').disabled")
                            check("Registry chat actions follow the chat selector's busy state",
                                  page.locator("#chat-router-target").is_disabled()
                                  and model_row("a.gguf").get_by_role("button", name="Use in chat", exact=True).is_disabled())
                            page.locator("#chat-stop").click()
                            page.locator("#chat-stop").wait_for(state="hidden")
                        finally:
                            if waiting:
                                waiting.cancel()
                            if active:
                                active.cancel()
                        service.wait_for(lambda data: data["router"]["active_leases"] == 0
                                         and data["router"]["waiters"] == 0)
                        refresh_browser()
                        page.wait_for_function("() => !document.querySelector('#router-models [data-action=chat]').disabled")
                        check("Cancelling a waiting browser request restores registry chat controls",
                              not model_row("a.gguf").get_by_role("button", name="Use in chat", exact=True).is_disabled())

                        # The startup registry freezes its source identities. Tampering with
                        # this isolated fixture exercises a genuine failed-load status.
                        target_before_failure = page.locator("#chat-router-target").input_value()
                        (directory / "failure.gguf").write_bytes(b"invalid fixture")
                        page.locator("#router-search").fill("failure.gguf")
                        with page.expect_response(lambda response:
                                urlsplit(response.url).path == "/api/router/preload"
                                and response.request.method == "POST") as failed_load:
                            model_row("failure.gguf").get_by_role("button", name="Preload", exact=True).click()
                        router.check(failed_load.value.status >= 400, "tampered fixture unexpectedly loaded")
                        page.wait_for_function(
                            "() => document.querySelector('#router-models .router-model-status')?.textContent.startsWith('failed')")
                        page.locator("#router-state").select_option("failed")
                        check("Failed model filters expose the real load error without changing chat selection",
                              visible_ids() == ["failure.gguf"]
                              and bool(model_row("failure.gguf").locator(".router-model-error").inner_text().strip())
                              and page.locator("#chat-router-target").input_value() == target_before_failure)
                        page.locator("#chat-router-target").select_option("retry")
                        page.locator("#chat-limit").fill("6")
                        retry_prompt = "show the server's availability result"
                        page.locator("#chat-prompt").fill(retry_prompt)
                        # Prepare the UI first, then re-arm the real failed-load
                        # cooldown immediately before submitting the browser request.
                        code, _ = service.json("/api/router/unload", {"model": "failure.gguf"})
                        router.check(code == 200, "could not reset failed model cooldown")
                        code, _ = service.json("/api/router/preload", {"model": "failure.gguf"})
                        router.check(code == 503, "could not re-arm failed model cooldown")
                        failed = router.model_states(router.router_status(service))["failure.gguf"]
                        router.check(failed["retry_after_seconds"] > 0, "failed model cooldown was not active")
                        with page.expect_response(lambda response:
                                urlsplit(response.url).path == "/v1/chat/completions"
                                and response.request.method == "POST") as unavailable:
                            page.locator("#chat-send").click()
                        page.locator("#chat-stop").wait_for(state="hidden")
                        check("Configured alias limits leave availability authoritative on the server and retain failed drafts",
                              unavailable.value.status == 503
                              and page.locator("#chat-limit").get_attribute("max") == "128"
                              and page.locator("#chat-prompt").input_value() == retry_prompt
                              and "cooldown" in page.locator("#chat-status").inner_text().lower()
                              and page.locator("#chat-log .chat-message").count() == 0)
                        page.locator("#router-reset").click()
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
