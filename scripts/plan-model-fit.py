#!/usr/bin/env python3
"""Compare GPU KV and expert capacity from a local Nextora model-fit --resident-grid report."""
import argparse
import json
from pathlib import Path

MIB = 1024**2


def require(condition, message):
    if not condition:
        raise ValueError(message)


def uint(value, low=0, high=2**64-1):
    require(type(value) is int and low <= value <= high, "invalid integer or byte range")
    return value


def scratch(grid, compact):
    """Per-slot storage from resident::new_sequence, excluding scores and KV."""
    emb, heads, kv, dim, vocab, ffn = (
        uint(grid[k], 1, 2**31-1) for k in ("embedding", "heads", "kv_heads", "head_dim", "vocab", "ffn")
    )
    count = uint(grid["experts"], 0, 65536)
    selected = uint(grid["selected"], int(count > 0), count)
    packed = uint(grid["packed_route_bytes"])
    require(heads % kv == 0 and bool(packed) == bool(count), "inconsistent projection geometry")
    require(type(grid["scaled_rope"]) is bool, "invalid RoPE flag")
    # Two scalars, residual/normalised/projected/hidden, Q/K/V/attention, logits.
    elements = 2 + 4*emb + 2*(heads+kv)*dim + vocab
    # Gate, up, output, route selection, router and probabilities.
    elements += max(selected, 1)*(2*ffn + emb + 2) + 2*max(count, 1)
    elements += 2*selected  # second packed selection for a routed graph
    if compact or grid["scaled_rope"]:
        elements += 32*dim
    return uint(4*elements + packed)


def plan(report, requests=(1, 4), extra_gpu_mib=0):
    require(report["schema"] == "nextora.model_fit.v1" and report["engine"] == "nextora-native",
            "expected a Nextora model-fit report")
    grid, gpu = report["resident_grid"], report["gpu"]
    require(isinstance(grid, dict) and report["architecture"] in ("qwen3", "qwen3moe"),
            "run model-fit --resident-grid on an ordinary Qwen3 or Qwen3 MoE GGUF")
    require(bool(uint(grid["experts"])) == (report["architecture"] == "qwen3moe"),
            "architecture and expert count disagree")
    require(0 < len(requests) <= 4 and len(set(requests)) == len(requests), "supply 1–4 distinct slot counts")
    for n in requests:
        uint(n, 1, 4)
    extra = uint(uint(extra_gpu_mib)*MIB)
    nominal = gpu["nominal_capacity_bytes"]
    budget = None
    if nominal is not None:
        # The native default is 70%. The adapter fit clamp already accounts
        # for its snapshot margin. Never subtract the same headroom twice.
        budget = min(uint(nominal, 1)*7//10, uint(gpu["advisory_nextora_owned_allocation_ceiling_bytes"]))
        if "fit_allocation_budget_bytes" in gpu:
            budget = min(budget, uint(gpu["fit_allocation_budget_bytes"]))
    host = report["host_gpu_state_reserve_plan"]
    require(host["status"] in ("planned", "not_available"), "invalid host plan")
    available = None
    if host["status"] == "planned":
        h = host["details"]
        slots = uint(h["state_slots"], 1, 4)
        state = uint(h["state_reserve_bytes"], 1)
        require(state % slots == 0 and h["ram_context_peak_bytes"] == 0 and
                h["ram_expert_bank_budget_bytes"] == 0, "expected unbanked GPU KV state")
        available = uint(h["available_bytes"]) - uint(h["os_margin_bytes"]) - uint(h["dense_page_allowance_bytes"])
        per_slot = state // slots
    expert_bytes = uint(grid["routed_expert_bytes"])
    require(bool(expert_bytes) == bool(grid["experts"]), "invalid expert payload")
    limit = uint(grid["training_context_tokens"], 1)
    require(isinstance(grid["rows"], list) and 0 < len(grid["rows"]) <= 12, "invalid grid")
    results, skipped, seen = [], [], set()
    for raw in grid["rows"]:
        ctx = uint(raw["configured_context_tokens"], 1, 1048576)
        if raw.get("status") == "outside_declared_context":
            require(ctx > limit, "context unexpectedly excluded")
            skipped.append(ctx)
            continue
        fmt = raw["kv_precision"]
        require(ctx <= limit and fmt in ("F32", "Q4_64") and raw["kv_placement"] == "gpu" and
                (ctx, fmt) not in seen, "invalid context, precision, placement or duplicate")
        seen.add((ctx, fmt))
        dense = uint(raw["resident_dense_weight_bytes"], 1)
        kv = uint(raw["kv_payload_bytes"], 1)
        overlap = uint(raw["kv_growth_overlap_bytes"])
        # Dense F32 allocates its entire history at creation.
        if fmt == "F32" and not grid["experts"]:
            overlap = 0
        attention = uint(raw["attention_scratch_bytes"], 1)
        work = scratch(grid, fmt == "Q4_64")
        for count in requests:
            # BackendArgs::selected currently refuses multiple compact states.
            if fmt == "Q4_64" and count != 1:
                results.append(dict(context=ctx, slots=count, kv_precision=fmt,
                                    status="unsupported", reason="compact_kv_requires_one_slot"))
                continue
            base = uint(dense + extra + count*(kv + overlap + attention + work))
            gpu_left = None if budget is None else budget - base
            ram_left = None if available is None else available - count*per_slot
            def ceiling(left):
                return None if left is None else min(expert_bytes, max(0, left))
            results.append(dict(context=ctx, slots=count, kv_precision=fmt, status="estimate", dense_bytes=dense,
                                kv_bytes=kv*count, growth_overlap_bytes=overlap*count,
                                attention_bytes=attention*count, working_bytes=work*count,
                                gpu_base_peak_bytes=base, gpu_balance_bytes=gpu_left,
                                host_balance_bytes=ram_left, gpu_expert_ceiling_bytes=ceiling(gpu_left),
                                host_expert_ceiling_bytes=ceiling(ram_left)))
    return dict(schema="nextora.resident_capacity.v1", gpu_owned_budget_bytes=budget,
                extra_gpu_bytes=extra, skipped_contexts=skipped, rows=results,
                allocation_verified=False, quality_verified=False,
                scope="Unbanked packed Qwen3, GPU KV, default math. Expert ceilings are independent upper bounds.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--requests", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--extra-gpu-mib", type=int, default=0, help="extra fixed per-model scratch allowance")
    args = parser.parse_args()
    try:
        with args.report.open("rb") as source:
            data = source.read(2*MIB + 1)
        require(len(data) <= 2*MIB, "oversized report")
        print(json.dumps(plan(json.loads(data), args.requests, args.extra_gpu_mib), indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
