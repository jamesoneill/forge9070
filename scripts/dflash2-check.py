#!/usr/bin/env python3
"""Compare a local DFlash2 config with Nextora inspect JSON. Optional greedy trace replay."""
import argparse
import json
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive(n):
    require(type(n) is int and 0 < n < 2**32, "invalid size")
    return n


def load(path):
    with path.open('rb') as source:
        raw = source.read(8 * 1024 * 1024 + 1)
    require(len(raw) <= 8 * 1024 * 1024, "metadata or trace over 8 MiB")
    doc = json.loads(raw)
    require(isinstance(doc, dict), "expected JSON object")
    return doc


def check(target, draft):
    require(target["engine"] == "nextora-native" and target["compute_submitted"] is False,
            "use a Nextora inspect report")
    c = target["config"]
    require(draft["architectures"] == ["DFlash2DraftModel"] and draft["is_causal"] is False,
            "expected noncausal DFlash2DraftModel")
    cfg = draft["dflash_config"]
    block = positive(cfg["block_size"])
    layers = cfg["target_layer_ids"]
    width, vocab, depth = (positive(c[k]) for k in ("embedding_length", "vocab_size", "block_count"))
    require(isinstance(layers, list) and 1 <= len(layers) <= 16
            and all(type(i) is int and 0 <= i < depth for i in layers)
            and layers == sorted(set(layers)), "invalid target tap layers")
    require(2 <= block <= 32, "verification requires 2..32 input rows")
    mask = cfg["mask_token_id"]
    require(type(mask) is int and 0 <= mask < vocab, "invalid mask token")
    require(positive(draft["num_attention_heads"]) % positive(draft["num_key_value_heads"]) == 0,
            "invalid grouped heads")
    for k in ("conv_group_size", "conv_kernel_size", "selector_rank", "selector_top_k"):
        positive(cfg[k])
    require(cfg["selector_top_k"] <= vocab, "selector exceeds vocabulary")
    require(isinstance(c["architecture"], str) and c["architecture"], "missing architecture")
    # Bounds match target_tap_block_bytes and check_block_size in the native engine.
    row = 4 * (vocab + (1 + len(layers)) * width)
    total = row * block + 4
    conflicts = []
    for key, expected in (("num_target_layers", depth), ("hidden_size", width), ("vocab_size", vocab)):
        if positive(draft[key]) != expected:
            conflicts.append(key)
    if positive(c["context_length"]) > positive(draft["max_position_embeddings"]):
        conflicts.append("draft_context")
    if total > 128 * 1024**2:
        conflicts.append("verification_output_over_128_MiB")
    if c["architecture"] != "qwen3":
        conflicts.append("native_taps_require_dense_qwen3")
    return {"schema": "nextora.dflash2-preflight.v1", "target": c["architecture"],
            "target_geometry_passed": not conflicts, "conflicts": conflicts,
            "verification_block_bytes": total, "tap_bytes_per_token": width * len(layers) * 4,
            "block_size": block, "vocab_size": vocab,
            "native_dflash2_execution": False, "tokenizer_parity_verified": False}


def replay(trace, report):
    """Verify one complete greedy continuation, excluding EOS. Keep only accepted proposal prefixes."""
    reference = trace["greedy"]
    blocks = trace["blocks"]
    token = lambda x: type(x) is int and 0 <= x < report["vocab_size"]
    require(isinstance(reference, list) and reference and all(map(token, reference)), "invalid baseline")
    require(isinstance(blocks, list) and blocks, "empty replay")
    consumed = accepted = proposed = rewind = fixes = 0
    for block in blocks:
        draft, actual = block["draft"], block["target"]
        require(type(block["offset"]) is int and block["offset"] == consumed, "wrong committed position")
        require(isinstance(draft, list) and isinstance(actual, list)
                and 1 <= len(draft) < report["block_size"] and len(actual) == len(draft)
                and all(map(token, draft)) and all(map(token, actual)), "invalid proposal rows")
        require(consumed + len(draft) <= len(reference), "proposal exceeds output budget")
        proposed += len(draft)
        for i, (guess, verified) in enumerate(zip(draft, actual)):
            require(verified == reference[consumed], "target disagrees with greedy baseline")
            consumed += 1
            if guess != verified:
                fixes += 1
                rewind += len(draft) - i - 1
                break
            accepted += 1
    require(consumed == len(reference), "incomplete replay")
    return {"accepted": accepted, "proposed": proposed, "corrections": fixes,
            "discarded_suffix_rows": rewind, "verified_output_tokens": consumed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", type=Path, required=True)
    parser.add_argument("--draft-config", type=Path, required=True)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    try:
        report = check(load(args.inspect), load(args.draft_config))
        if args.trace:
            report["offline_replay"] = replay(load(args.trace), report)
    except (ValueError, TypeError, KeyError, OSError, RecursionError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))
    return 0 if report["target_geometry_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
