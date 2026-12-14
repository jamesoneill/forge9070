#!/usr/bin/env python3
"""Exercise bounded unload over HTTP against an actual local CPU router."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    binary = parser.parse_args().binary.resolve(strict=True)
    api = runpy.run_path(str(Path(__file__).with_name("validate-native-router.py")))
    check = api["check"]
    document = {"model": "a.gguf"}
    route = "/models/unload?wait=1"
    config = api["configuration"](resident=1, parallel=1, aliases={},
                                  models=[{"id": "a.gguf", "pinned": True}])
    with TemporaryDirectory(prefix="nextora-wait-") as tmp:
        directory = Path(tmp)
        api["make_fixture"](directory / "a.gguf", "A", layers=4)
        with api["server"](binary, directory, config, backend="cpu", queue_timeout=10) as service:
            job = api["Job"](service, api["body"]("a.gguf", max_tokens=16384, stream=True))
            try:
                service.wait_for(lambda state: state["admission"]["active"] == 1)
                check(service.request(route, document, auth=False)[0] == 401, "missing auth check")
                check(service.request("/api/router/unload", document)[0] == 409,
                      "legacy request should refuse a busy model")
                code, response = service.json("/api/models/unload?wait_ms=10", document)
                check(code == 504, f"expected a bounded timeout, got {code} {response}")
                check(service.request(route + "&wait=0", document)[0] == 400,
                      "conflicting query parameters accepted")
                check(service.request(route, {"model": "unknown"})[0] == 404,
                      "unexpected model matched")
                with ThreadPoolExecutor(max_workers=1) as pool:
                    pending = pool.submit(service.json, route, document)
                    try:
                        service.wait_for(lambda s: s["router"]["models"][0]["unload_pending"])
                        check(not pending.done(), "a live lease was interrupted")
                        check(service.request("/api/models/load", document)[0] == 409,
                              "new work admitted during unload")
                    finally:
                        job.cancel()
                    code, result = pending.result(timeout=15)
                    check(code == 200 and result["loaded"] is False, str(result))
                    snapshot = result["router"]
                    check(snapshot["models"][0]["state"] == "unloaded"
                          and snapshot["memory"]["host_reserved_bytes"] == 0
                          and snapshot["active_leases"] == 0, str(snapshot))
                    code, repeat = service.json("/api/router/unload?wait=1", document)
                    check(code == 200 and repeat["router"]["evictions"] == 1, str(repeat))
            finally:
                job.cancel()
    print("Bounded router unload passed on the synthetic CPU model.")


if __name__ == "__main__":
    main()
