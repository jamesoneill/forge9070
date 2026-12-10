#!/usr/bin/env python3
"""Validate CPU KV benchmark evidence and invocation without a GPU or checkpoint."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("benchmark_host_kv", Path(__file__).with_name("benchmark-host-kv.py"))
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class MatrixTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = Path(tmp.name) / "private-model.gguf"
        self.model.write_bytes(b"fixture")
        self.output = Path(tmp.name) / "results.json"
        self.fault = None

    def fake(self, cmd, *, input, capture_output, timeout, check):
        self.assertEqual(cmd[1], "bench")
        options = dict(zip(cmd[2::2], cmd[3::2], strict=True))
        self.assertEqual(options["--prompt"], "-")
        self.assertEqual(options["--backend"], "cpu")
        self.assertTrue(input == bench.SEED and capture_output and check and timeout > 0)
        ctx, prompt, steps, n, reps, warmup = [int(options["--" + name]) for name in
            ("ctx", "bench-prompt-tokens", "decode-steps", "requests", "reps", "warmup")]
        self.assertEqual(prompt + steps, ctx)
        fmt = options["--host-kv"]
        checksum = 2**64 - (2 if fmt == "q3" else 1)
        report = {
            "engine": "nextora-native", "engine_version": "fixture", "model": options["--model"],
            "worker_threads": 4, "model_file_bytes": 7, "concurrent_requests": n,
            "model_config": {"architecture": "qwen3", "context_length": ctx},
            "runtime": {"execution": {"backend": "cpu"}, "kv_precision": fmt.upper(), "host_memory_plan": {
                "host_kv_format": fmt, "state_slots": n, "state_reserve_bytes": 200 if fmt == "f32" else 120}},
            "repetitions": reps, "warmup_iterations_excluded": warmup,
            "bench_prompt_tokens": prompt, "prompt_tokens_per_request": prompt, "decode_steps_per_request": steps,
            "identical_greedy_checksums": True,
            "samples": [{"prefill_seconds": 2, "decode_seconds": .5, "greedy_checksum": [checksum] * n,
                         "request_decode_completion_seconds": [.4] * n} for _ in range(reps)],
            "median_aggregate_prefill_tokens_per_second": n * prompt / 2,
            "median_aggregate_decode_steps_per_second": n * steps * 2,
            "p95_request_decode_completion_seconds": .4,
        }
        if self.fault:
            self.fault(report)
        return subprocess.CompletedProcess(cmd, 0, json.dumps(report).encode())

    def invoke(self, *extra):
        argv = ["bench", "--binary", sys.executable, "--model", str(self.model),
                "--output", str(self.output), *extra]
        with patch.object(sys, "argv", argv), patch.object(subprocess, "run", side_effect=self.fake) as run, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            bench.main()
        return run.call_count

    def test_default_matrix(self):
        self.assertEqual(self.invoke(), 36)
        text = self.output.read_text(encoding="utf-8")
        self.assertNotIn(self.model.name, text)
        report = json.loads(text)
        self.assertEqual(report["drift_cases"], 9)
        self.assertEqual([(r["context"], r["requests"], r["host_kv"]) for r in report["runs"]],
                         [(c, n, f) for c in (4096, 16384, 32768)
                          for n in (1, 2, 4) for f in ("f32", "q8", "q4", "q3")])
        for row in report["runs"]:
            self.assertEqual(row["context"], row["final_tokens_per_request"])
            self.assertEqual(row["greedy_drift_vs_f32"], row["host_kv"] == "q3")
            self.assertEqual(len(row["greedy_checksum_hex"]), 16)
            self.assertEqual(row["state_reserve_bytes_saved_vs_f32"], 0 if row["host_kv"] == "f32" else 80)

    def test_tiny_subset(self):
        self.assertEqual(self.invoke("--contexts", "64", "--decode-steps", "4", "--requests", "1", "--reps", "1"), 4)

    def test_rejects_invalid_reports_and_preserves_previous_file(self):
        self.output.write_text("old")
        for fault in (
            lambda r: r.update(prompt_tokens_per_request=12),
            lambda r: r.update(bench_prompt_tokens=None),
            lambda r: r["runtime"].update(kv_precision="Q4"),
            lambda r: r["runtime"]["execution"].update(backend="vulkan"),
            lambda r: r["runtime"]["host_memory_plan"].update(host_kv_format="q3"),
            lambda r: r["runtime"]["host_memory_plan"].update(state_reserve_bytes=True),
            lambda r: r["model_config"].update(context_length=8),
            lambda r: r["samples"][0].update(greedy_checksum=[-1]),
            lambda r: r["samples"][0].update(greedy_checksum=[123]),
            lambda r: r["samples"][0].update(decode_seconds=float("nan")),
            lambda r: r.update(p95_request_decode_completion_seconds=999),
            lambda r: r.update(worker_threads=r["concurrent_requests"]),
        ):
            self.fault = fault
            with self.subTest(fault=fault), self.assertRaises(SystemExit):
                self.invoke()
            self.assertEqual(self.output.read_text(), "old")

    def test_invalid_matrix_and_checkpoint_alias(self):
        for options in (("--requests", "2", "2"), ("--contexts", "64"), ("--output", str(self.model))):
            with self.assertRaises(SystemExit):
                self.invoke(*options)
        self.assertEqual(self.model.read_bytes(), b"fixture")


if __name__ == "__main__":
    unittest.main()
