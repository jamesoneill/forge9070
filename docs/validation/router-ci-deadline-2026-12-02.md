# Hosted router deadline-case correction — 2 December 2026

[CI133](https://github.com/jamesoneill/forge9070/actions/runs/46783414976)
tested commit `e26935da19d206f211dd243ec7b90097e0c71144`.
Source checks and the complete Windows job passed. Linux passed its unit,
CLI, API, browser and existing Vulkan regressions, plus the corrected managed
two-model GPU gate. The Vulkan HTTP harness then passed 22 checks before its
deadline scenario failed to observe the model entering the generation queue.

## Observed failure

The case gave a cold C request one ten-second waiting deadline and consumed
about five seconds while other models held the residency slots. The final
snapshot showed B active, C ready with no lease or waiter, and C's frozen
loader elapsed time of **11.874749341 seconds**. That timer includes capacity
waiting, admission and loading; it is not an isolated GPU-upload measurement.

The implementation permits an admitted shared load to complete after its
last waiter times out. The observed state is consistent with that contract.
The failed assertion required readiness and a global queue entry before the
deadline; no runtime guarantee bounds cold GPU loading to the remaining
five seconds. GPU uploads also share a queue with the active request.

## Revised proof

The CPU case retains cold capacity waiting, loading and global admission.
The Vulkan case now warms B and C before starting the timer, then:

1. Keeps a long B request active in the sole global generation slot.
2. Queues a first C request globally; that request holds C's sole model lease.
3. Starts a second C request and observes it waiting for C's model slot.
4. After five seconds, cancels the first, globally queued C request.
5. Observes the second C move into the global queue while it is still unfinished.
6. Requires its original ten-second deadline to expire, with completion measured
   by the socket reader in the existing 9–13-second window. A restarted deadline
   would instead expire near fifteen seconds.

The transition additionally requires unchanged C load attempts, load count and
two-model residency, plus no active loader. Cancelling a queued request removes
the dependency on an in-flight GPU submission finishing promptly.

All other CPU/Vulkan cold-loading, coalescing, memory-pressure eviction,
cancellation, ownership and rollback checks remain. Both harness modes still
contain 25 checks. This changes the test setup, not the production router,
allocator, deadlines or cancellation policy.

Revised validator SHA256:
`fbb4b5378af9554ef77bfb2862dc8de4880b20fc6661324c3b2205323f539a2a`.

The shared-device router CI step now runs directly after installing Vulkan,
before the longer existing GPU regressions. No gates or assertions are skipped.

## Validation provenance

The earlier [local record](router-2026-12-02.md) and JSON reports retain their
original tested source hashes and results. They are not relabelled as execution
of this revised harness. Read [PR #32](https://github.com/jamesoneill/forge9070/pull/32)
for the revised harness's execution result and the complete checks on the current
head. The production runtime remains the implementation first published in
`434e7e0361ebb502eb5483a506280e6532133843`.
