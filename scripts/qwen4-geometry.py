#!/usr/bin/env python3
"""Offline Qwen4 MoE FP8, MTP and patch-grid geometry checks and a scalar E4M3FN oracle."""
import argparse
import json
import math
from pathlib import Path


def require(test, reason):
    if not test:
        raise ValueError(reason)


def size(value):
    require(type(value) is int and 0 < value < 2**31, "invalid dimension")
    return value


def e4m3fn(bits):
    require(type(bits) is int and 0 <= bits <= 255, "expected one byte")
    exponent, fraction = (bits >> 3) & 15, bits & 7
    require((bits & 127) != 127, "NaN FP8 value")
    value = math.ldexp(8 + fraction, exponent - 10) if exponent else math.ldexp(fraction, -9)
    return -value if bits & 128 else value


def grid(rows, columns, block):
    require(isinstance(block, list) and len(block) == 2, "expected 2D FP8 blocks")
    bh, bw = map(size, block)
    return (size(rows) + bh - 1) // bh, (size(columns) + bw - 1) // bw


def matvec(sample, block):
    # Input scales are dequantisation multipliers. One multiplier per weight tile.
    rows, cols = size(sample["rows"]), size(sample["columns"])
    require(rows * cols <= 1024**2, "use a small calibration sample")
    sr, sc = grid(rows, cols, block)
    scales, x = sample["scales"], sample["vector"]
    require(isinstance(scales, list) and len(scales) == sr * sc and isinstance(x, list) and len(x) == cols,
            "scale grid or activation length mismatch")
    require(all(type(v) in (int, float) and math.isfinite(v) for v in scales + x)
            and all(v > 0 for v in scales), "invalid scale or activation")
    weights = bytes.fromhex(sample["e4m3fn_hex"])
    require(len(weights) == rows * cols, "wrong FP8 payload size")
    bh, bw = block
    result = [math.fsum(e4m3fn(weights[r*cols + c]) * scales[(r // bh)*sc + c // bw] * x[c]
                        for c in range(cols)) for r in range(rows)]
    require(all(map(math.isfinite, result)), "nonfinite reference output")
    return result


def analyse(config, height, width, frames):
    txt, vis, quant = config["text_config"], config["vision_config"], config["quantization_config"]
    require(config["model_type"] == "qwen4_moe" and txt["model_type"] == "qwen4_moe_text"
            and vis["model_type"] == "qwen4_moe_vision", "unexpected Qwen4 configuration")
    require(quant["quant_method"] == "fp8" and quant["weight_per_tensor"] is False,
            "requires block-scaled FP8")
    hidden, vocab = size(txt["hidden_size"]), size(txt["vocab_size"])
    block = quant["weight_block_size"]
    require(size(vis["out_hidden_size"]) == hidden, "projected width differs from language model")
    require(size(vis["hidden_size"]) % size(vis["num_heads"]) == 0, "vision heads do not divide width")
    require(size(txt["num_hidden_layers"]) == len(txt["layer_types"]), "text layer count mismatch")
    mtp = size(txt["mtp_num_hidden_layers"])
    if "mtp_config" in txt:
        require(size(txt["mtp_config"]["num_hidden_layers"]) == mtp, "inconsistent MTP depth")
    ids = [config[key] for key in ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id")]
    require(all(type(i) is int and 0 <= i < vocab for i in ids) and len(set(ids)) == 4, "invalid media tokens")
    patch, merge, time = (size(vis[k]) for k in ("patch_size", "spatial_merge_size", "temporal_patch_size"))
    require(size(height) % (patch * merge) == size(width) % (patch * merge) == 0,
            "supply preprocessed image dimensions aligned to the spatial merge grid")
    require(size(frames) % time == 0, "supply padded frames aligned to the temporal patch size")
    patches = (height // patch) * (width // patch) * (frames // time)
    return {"schema":"nextora.qwen4-geometry.v1", "block_size": block,
            "example_hidden_square_scale_grid": grid(hidden, hidden, block),
            "mtp_layers": mtp, "patch_count": patches, "merged_visual_tokens": patches // (merge * merge),
            "projected_width": hidden, "native_execution_verified":False,
            "remaining":["FP8 shader parity", "trained MTP state and rollback", "vision encoder and projector"]}


def load(path):
    with path.open('rb') as source:
        data = source.read(8 * 1024**2 + 1)
    require(len(data) <= 8 * 1024**2, "oversized input")
    return json.loads(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sample", type=Path)
    parser.add_argument("--height", type=int, default=448)
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--frames", type=int, default=2)
    args = parser.parse_args()
    try:
        report = analyse(load(args.config), args.height, args.width, args.frames)
        if args.sample:
            report["reference_matvec"] = matvec(load(args.sample), report["block_size"])
    except (KeyError, ValueError, TypeError, OSError, RecursionError, OverflowError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
