#!/usr/bin/env python3
"""Synthetic report contracts, no GPU or model required."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


c = load("compare-radeon-hosts")
fixtures = load("test-benchmark-backends")
GPU = "AMD Radeon RX 9070 XT"


def report(wsl=False, external=False):
    host = (dict(os="Linux", release="6.6.87.2-microsoft-standard-WSL2", architecture="x86_64")
            if wsl else dict(os="Windows", release="11", architecture="AMD64"))
    prefix = "/mnt/c/" if wsl else "C:\\"
    names = ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"]
    raw = fixtures.native()
    raw.update(engine_version="0.1", model=prefix + names[0], model_file_bytes=200,
               warmup_iterations_excluded=1, bench_prompt_tokens=None)
    raw["runtime"] = dict(shards=[prefix + name for name in names], kv_precision="F32",
                          execution=dict(backend="vulkan", adapter=dict(
                              vendor_id=0x1002, device_id=0x7550, software=False, name=GPU,
                              type="DISCRETE_GPU", vulkan_version="1.4", kv_precision="F32",
                              kv_placement="device", fast_math=False)))
    for sample in raw["samples"]:
        sample.update(prefill_seconds=0.8, decode_seconds=0.2)
    binaries = {"nextora": {"sha256": ("d" if wsl else "a") * 64}}
    rows = []
    if external:
        binaries["rocm"] = {"sha256": "1" * 64}
        for phase in c.PHASES:
            row = fixtures.external("rocm", phase)
            row["gpu_info"] = GPU
            rows.append(fixtures.validated(row, "rocm", phase))
    return dict(schema="nextora.performance_lab.v1", host=host, driver_note="fixture",
                executables=binaries, prompt_sha256="b" * 64, external_runs=rows,
                workload=dict(prompt_tokens=8, decode_steps=4, native_context_capacity=32,
                              threads=2, kv_precision="f32", reps=3, external_rounds=1,
                              batch=16, ubatch=8, external_flash_attention="off"),
                model=dict(shards=[dict(filename=name, bytes=100, sha256=str(i)*64)
                                   for i, name in enumerate(names)]),
                native=c.lab.validate_native(raw, "vulkan", 4, 3, 32, 2))


class CompareTests(unittest.TestCase):
    def test_median_and_direction(self):
        right = report(True)
        raw = right["native"]["raw"]
        for sample, rate in zip(raw["samples"], (5, 8, 10)):
            sample.update(prefill_seconds=8/rate, aggregate_prefill_tokens_per_second=rate)
        right["native"] = c.lab.validate_native(raw, "vulkan", 4, 3, 32, 2)
        result = c.compare(report(), right)
        self.assertEqual(result["native_vulkan"]["prefill"]["wsl2_over_windows"], 0.8)
        self.assertIsNone(result["separate_llama_cpp_rocm_synthetic"]["wsl2"])
        self.assertFalse(result["same_physical_device_verified"])

    def test_invalid_pair(self):
        for key, value in (("prompt_sha256", "e"*64), ("host.release", "linux-generic"),
                           ("model.shards.1.sha256", "f"*64), ("model.shards.0.bytes", 9),
                           ("workload.threads", 3), ("workload.native_context_capacity", 64),
                           ("native.raw.runtime.execution.backend", "cpu"), ("native.raw.engine_version", "0.2"),
                           ("native.adapter.software", True), ("native.adapter.name", "llvmpipe"),
                           ("native.adapter.name", "AMD Radeon RX 9070"), ("native.adapter.vendor_id", 0),
                           ("native.adapter.device_id", 1), ("native.adapter.fast_math", True),
                           ("native.raw.samples.0.decode_seconds", 1.0), ("native.raw.runtime.shards.1", "wrong"),
                           ("native.raw.samples.0.greedy_checksum", [777])):
            with self.subTest(key=key, value=value):
                right = report(True)
                obj = right
                *keys, leaf = key.split(".")
                for field in keys:
                    obj = obj[int(field) if field.isdigit() else field]
                obj[int(leaf) if leaf.isdigit() else leaf] = value
                with self.assertRaises(ValueError):
                    c.compare(report(), right)

    def test_different_stable_outputs(self):
        right = report(True)
        right["native"]["greedy_checksum"] = 321
        for sample in right["native"]["raw"]["samples"]:
            sample["greedy_checksum"] = [321]
        with self.assertRaisesRegex(ValueError, "greedy_checksum"):
            c.compare(report(), right)

    def test_rocm_is_separate_and_rechecked(self):
        right = report(True, external=True)
        result = c.compare(report(), right)
        separate = result["separate_llama_cpp_rocm_synthetic"]
        self.assertEqual(separate["wsl2"]["median_tokens_per_second"]["decode"], 100)
        self.assertIsNone(separate["windows"])
        right["external_runs"][1]["raw"]["backends"] = "Vulkan"
        with self.assertRaises(ValueError):
            c.compare(report(), right)
        right["external_runs"].pop()
        with self.assertRaises(ValueError):
            c.compare(report(), right)

    def test_cli_rejects_incomplete_report_and_protects_output(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            a, b, out = [Path(d)/name for name in ("a", "b", "out")]
            args = ["--windows", str(a), "--wsl2", str(b), "--output", str(out)]
            a.write_text(json.dumps(report()))
            b.write_text("{}")
            with self.assertRaises(ValueError):
                c.main(args)
            self.assertFalse(out.exists())
            b.write_text(json.dumps(report(True)))
            c.main(args)
            self.assertEqual(json.loads(out.read_text())["schema"], "nextora.radeon_hosts.v1")
            with self.assertRaises(ValueError):
                c.main(args)

    def test_prompt_bytes_are_preserved(self):
        with patch.object(c.lab.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, b"{}", b"")) as run:
            self.assertEqual(c.lab.run_json(["nextora"], 5, "a\nb\n"), {})
            self.assertEqual(run.call_args.kwargs["input"], b"a\nb\n")


if __name__ == "__main__":
    unittest.main()
