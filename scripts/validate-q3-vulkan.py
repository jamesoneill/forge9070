"""Run the built Q3 shader against the CPU oracle. Requires a Vulkan device."""
import argparse
import math
from pathlib import Path
import random
import runpy
import struct

from vulkan_probe import Probe

oracle = runpy.run_path(str(Path(__file__).with_name("test-q3-kv.py")))
pack, read = oracle["pack"], oracle["read"]
PAD = -12345.0


def floats(values):
    return struct.pack(f"<{len(values)}f", *values)


class Layout:
    def __init__(self, heads, kv_heads, dim, tokens, stride):
        if min(heads, kv_heads, dim, tokens) < 1 or heads % kv_heads or stride < tokens:
            raise ValueError("Expected positive dimensions, grouped heads and stride >= tokens")
        width = kv_heads * dim
        blocks = (width + 127) // 128
        if max(blocks, heads, tokens) > 65535:
            raise ValueError("Dispatch exceeds portable Vulkan group counts")
        cache = 52 * blocks * tokens
        query = 4 * dim * heads
        scores = 4 * stride * heads
        self.sizes = {1: max(8*width, query, scores), 2: cache,
                      3: max(query, scores), 4: cache, 6: 4}
        if max(self.sizes.values()) > 128 * 1024**2:
            raise ValueError("Probe exceeds portable Vulkan storage buffer range")
        self.args = (width, tokens, heads, kv_heads, dim, stride)
        self.groups = {3: (blocks, 2, 1), 4: (tokens, heads, 1),
                       6: (1, heads, 1), 5: ((dim+127)//128, heads, 1)}
        self.lengths = {3: 2*width, 4: heads*dim, 6: stride*heads, 5: stride*heads}

    def dispatch(self, gpu, op, data, pos=0, expected_status=0):
        if len(data) != self.lengths[op] or not 0 <= pos < self.args[1]:
            raise ValueError("Incorrect input length or token position")
        gpu.write(1, floats(data))
        gpu.write(3, floats([PAD] * (self.sizes[3] // 4)))
        gpu.write(6, bytes(4))
        gpu.run((op, *self.args, pos), self.groups[op])
        status, = struct.unpack("<I", gpu.read(6))
        if status != expected_status:
            raise AssertionError(f"op {op} status {status}, expected {expected_status}")
        if op != 3 and status == 0:
            return struct.unpack(f"<{self.sizes[3]//4}f", gpu.read(3))


def compare(label, actual, reference):
    if len(actual) < len(reference):
        raise AssertionError(f"{label} output is shorter than the reference")
    peak = 0.0
    for i, value in enumerate(actual):
        want = reference[i] if i < len(reference) else PAD
        if want == PAD:
            if value != PAD:
                raise AssertionError(f"{label} overwrote padding at {i}")
        elif not math.isclose(value, want, abs_tol=2e-5, rel_tol=2e-5):
            raise AssertionError(f"{label} mismatch at {i}: {value} vs {want}")
        peak = max(peak, abs(value - want))
    return peak


def check_case(code, device, expected_device, heads, kv_heads, dim, tokens):
    width, stride = kv_heads * dim, tokens + 3
    layout = Layout(heads, kv_heads, dim, tokens, stride)
    rng = random.Random(230 + dim)
    with Probe(code, layout.sizes, device) as gpu:
        if expected_device and expected_device.casefold() not in gpu.name.casefold():
            raise RuntimeError(f"Expected {expected_device!r}, selected {gpu.name!r}")

        def row():
            # Dyadic scales and inputs keep tie-breaking deterministic across drivers.
            values = [rng.randint(-22, 22) / 8 for _ in range(width)]
            for i in range(0, width, 64):
                values[i] = rng.choice((-3., 3.))
                scale = rng.choice((0.125, 0.25, 0.5, 1.))
                values[i:i+64] = [x*scale for x in values[i:i+64]]
            return values

        keys, values = bytearray(), bytearray()
        for t in range(tokens):
            k, v = row(), row()
            if t == 0:
                v = [0.] * width
            keys.extend(pack(k))
            values.extend(pack(v))
            layout.dispatch(gpu, 3, k+v, t)
        for binding, cache in [(2, keys), (4, values)]:
            actual = gpu.read(binding)
            if actual != cache:
                mismatch = next(i for i, b in enumerate(actual) if b != cache[i])
                raise AssertionError(f"Packed binding {binding} mismatch at byte {mismatch}")

        q = [rng.randint(-8, 8) / 8 for _ in range(heads*dim)]
        scores = [PAD] * (heads*stride)
        probs = scores.copy()
        output = []
        for h in range(heads):
            off = (h // (heads // kv_heads)) * dim
            start = h*stride
            for t in range(tokens):
                scores[start+t] = math.fsum(q[h*dim+i] * read(keys, width, t, off+i)
                                            for i in range(dim)) / math.sqrt(dim)
            peak = max(scores[start:start+tokens])
            exps = [math.exp(x - peak) for x in scores[start:start+tokens]]
            total = math.fsum(exps)
            probs[start:start+tokens] = [x / total for x in exps]
            for i in range(dim):
                output.append(math.fsum(probs[start+t] * read(values, width, t, off+i)
                                        for t in range(tokens)))

        # Forward the actual Vulkan result to the next stage, never CPU expectations.
        raw = layout.dispatch(gpu, 4, q)
        err_s = compare("scores", raw, scores)
        weights = layout.dispatch(gpu, 6, raw[:heads*stride])
        err_p = compare("probabilities", weights, probs)
        result = layout.dispatch(gpu, 5, weights[:heads*stride])
        err_v = compare("attention", result, output)

        extremes = ([10000.] + [-10000.] * (tokens-1) + [math.nan]*3) * heads
        expected = ([1.] + [0.] * (tokens-1) + [PAD]*3) * heads
        compare("stable softmax", layout.dispatch(gpu, 6, extremes), expected)
        equal = ([10000.] * tokens + [math.nan]*3) * heads
        uniform = ([1.0/tokens] * tokens + [PAD]*3) * heads
        compare("equal-score softmax", layout.dispatch(gpu, 6, equal), uniform)
        # Invalid occupied inputs set status. NaN padding above remains unread.
        layout.dispatch(gpu, 4, [math.nan] * (heads*dim), expected_status=1)
        layout.dispatch(gpu, 6, [math.inf] * (heads*stride), expected_status=1)
        layout.dispatch(gpu, 5, [math.nan] * (heads*stride), expected_status=1)
        bad = [0.] * (2*width)
        for invalid, flag in [(math.nan, 1), (math.inf, 1), (196513., 2)]:
            bad[-1] = invalid
            layout.dispatch(gpu, 3, bad, tokens-1, flag)
        print(f"{gpu.name} heads={heads}/{kv_heads} dim={dim} tokens={tokens} "
              f"packed bytes exact, max abs errors {err_s:.3g}/{err_p:.3g}/{err_v:.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shader", type=Path, help="Trusted compiled experimental/q3_kv.comp")
    parser.add_argument("--device", type=int, default=0, help="Vulkan physical device index")
    parser.add_argument("--expected-device", help="Required substring of the Vulkan device name")
    args = parser.parse_args()
    code = args.shader.read_bytes()
    for shape in [(1, 0, 1, 1, 1), (3, 2, 1, 1, 1), (2, 1, 1, 2, 1),
                  (2, 1, 1, 65536, 65536), (1, 1, 1, 1, 2**32)]:
        try:
            Layout(*shape)
        except ValueError:
            continue
        raise AssertionError(f"Invalid geometry accepted: {shape}")
    for case in [(1, 1, 1, 1), (4, 2, 31, 5), (6, 3, 87, 11), (2, 1, 129, 7), (4, 2, 128, 131)]:
        check_case(code, args.device, args.expected_device, *case)


if __name__ == "__main__":
    main()
