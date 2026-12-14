# Wait for a model to unload

In [router mode](MODEL-ROUTER.md), send a JSON POST with the exact catalogue ID.
Use the service's bearer key if configured. For example, to wait up to 30 seconds
for current requests to finish, run

```sh
curl -i 'http://127.0.0.1:9070/models/unload?wait=1' \
  -H "Authorization: Bearer $NEXTORA_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"a.gguf"}'
```

The same options work on `/api/router/unload` and `/api/models/unload`.
Single-model service configuration is unchanged.

| Query | If the model is busy |
| --- | --- |
| Omitted, `?wait=0` or `?wait_ms=0` | Return HTTP 409 immediately. |
| `?wait=1` | Wait for up to 30 seconds. |
| `?wait_ms=2500` | Wait for up to 2.5 seconds. Integer values from 0 to 30000 are accepted. |

The service queue timeout also caps the wait. Use one option per request.
Invalid or repeated parameters return 400. An unknown ID or alias returns 404.

While `unload_pending` is true in `GET /api/router/status`, existing requests
keep their queue positions and leases. New requests targeting that model,
preloads and additional unloads receive 409. An alias can still select another
ready model. An expired wait returns 504. If the waiting client disconnects
or the deadline expires before eviction starts, the router cancels the wait
and resumes admission. No background unload remains scheduled by that call.

A successful response includes `"loaded": false` and the router snapshot.
An explicit unload may release a pinned model and is safe to repeat.
The deadline bounds the wait for the model to become idle. Once eviction starts,
the server finishes dropping idle sequences and model resources before replying.
When predictive prefetch is enabled, shutdown waits for the worker to finish
its bounded pending reads and exit. Those reads and driver teardown can extend the
response time beyond the idle deadline. Shared Vulkan device allocations and OS
file caches may remain. A later request can load the same ID again.

## Verification

```sh
cargo test --locked -p nextora-engine --lib unload
cargo build --locked --release -p nextora-engine
python scripts/test-wait-unload.py --binary target/release/nextora
```

The Rust tests exercise pending leases, queued clients, extra model references,
disconnects, timeouts and reservation cleanup. The HTTP test starts a local CPU
router with a temporary synthetic fixture and checks all three URL forms.
