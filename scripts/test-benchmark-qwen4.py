#!/usr/bin/env python3
"""Exercise qwen4exp validation with synthetic native command responses."""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("qwen4", Path(__file__).with_name("benchmark-qwen4.py"))
qwen4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qwen4)


class CheckSweep(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.shards = [self.root / f"test-{i:05}-of-00002.gguf" for i in (1, 2)]
        for i, shard in enumerate(self.shards):
            shard.write_bytes(bytes([i]) * 8)
        self.prompt = self.root / "prompt.json"
        self.prompt.write_bytes(b"private input")
        self.output = self.root / "report.json"
        self.fault = None
        self.calls = []

    def simulate(self, cmd, *, input, capture_output, timeout):
        action = cmd[1]
        self.calls.append(action)
        options = dict(zip(cmd[2::2], cmd[3::2], strict=True))
        self.assertEqual(Path(options["--model"]), self.shards[0])
        self.assertTrue(capture_output and timeout > 0)
        ctx = int(options["--ctx"])
        paths = [str(p) for p in self.shards]
        config = {"architecture": "qwen4exp", "context_length": ctx, "training_context_length": 32768}
        n = int(options.get("--requests", 1))
        plan = {"state_reserve_bytes": 20, "state_slots": n}
        if action == "inspect":
            doc = {"config": config, "model": paths[0], "shards": paths, "weight_file_bytes": 16,
                   "qwen38": {"text_only": True}}
        elif action == "model-fit":
            reserve = {"status": "planned", "details": plan}
            doc = {"schema": "nextora.model_fit.v1", "architecture": "qwen4exp", "active_request_slots": n,
                   "native_text_architecture_supported": True, "native_backends": ["vulkan", "hybrid", "cpu"],
                   "model_file_name": self.shards[0].name, "requested_context_tokens": ctx,
                   "gpu": {"nominal_capacity_bytes": int(options["--target-vram-mib"]) * 1024**2,
                           "advisory_nextora_owned_allocation_ceiling_bytes": 8000},
                   "hypothetical_file_quantizations": {"current_mapped_file_bytes": 16},
                   "host_cpu_state_reserve_plan": reserve, "host_gpu_state_reserve_plan": reserve}
        else:
            self.assertEqual(action, "bench")
            self.assertEqual(input, self.prompt.read_bytes())
            self.assertEqual(options["--prompt"], "-")
            steps, seed = int(options["--decode-steps"]), int(options["--bench-prompt-tokens"])
            self.assertEqual(steps + seed, ctx)
            backend, reps = options["--backend"], int(options["--reps"])
            execution = {"backend": "vulkan_hybrid" if backend == "hybrid" else backend,
                         "statistics": {"software": False, "gpu_projection_calls": 3},
                         "adapter": {"name": "test GPU", "vendor_id": 1, "device_id": 2, "vulkan_version": "1.3",
                                     "type": "DISCRETE_GPU", "software": False}}
            doc = {"engine_version": "test", "model": paths[0], "model_file_bytes": 16, "model_config": config,
                   "runtime": {"shards": paths, "mapped_weight_bytes": 16, "host_memory_plan": plan,
                               "backend_selection": {"selected": backend, "requested": backend, "automatic": False},
                               "execution": execution},
                   "prompt_tokens_per_request": seed, "decode_steps_per_request": steps, "bench_prompt_tokens": seed,
                   "concurrent_requests": n, "worker_threads": 2, "repetitions": reps,
                   "warmup_iterations_excluded": int(options["--warmup"]), "identical_greedy_checksums": True,
                   "samples": [{"prefill_seconds": 1, "decode_seconds": 2, "request_decode_completion_seconds": [1] * n,
                                "greedy_checksum": [123] * n} for _ in range(reps)],
                   "median_aggregate_prefill_tokens_per_second": n * seed,
                   "median_aggregate_decode_steps_per_second": n * steps / 2, "p95_request_decode_completion_seconds": 1}
        doc["engine"] = "nextora-native"
        if self.fault and self.fault[0] == action:
            self.fault[1](doc)
        return subprocess.CompletedProcess(cmd, 0, json.dumps(doc).encode())

    def run_cli(self, *extra, simulate=None):
        argv = ["bench", "--binary", sys.executable, "--model", str(self.shards[0]),
                "--prompt-file", str(self.prompt), "--output", str(self.output), *extra]
        with patch.object(sys, "argv", argv), patch.object(subprocess, "run", side_effect=simulate or self.simulate), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return qwen4.main()

    def test_complete_matrix(self):
        self.assertEqual(self.run_cli(), 0)
        self.assertEqual(self.calls, ["inspect"] + ["model-fit", "bench"] * 6)
        text = self.output.read_text(encoding="utf-8")
        self.assertNotIn("private input", text)
        self.assertNotIn(self.shards[0].name, text)
        report = json.loads(text)
        self.assertTrue(report["passed"])
        self.assertEqual([r["sha256"] for r in report["checkpoint"]],
                         [hashlib.sha256(p.read_bytes()).hexdigest() for p in self.shards])
        for row in report["runs"]:
            self.assertEqual(row["ctx"], row["final_tokens_per_request"])

    def test_explicit_cpu_and_hybrid(self):
        for name in ("cpu", "hybrid"):
            self.assertEqual(self.run_cli("--backend", name, "--contexts", "256", "--requests", "1"), 0)

    def test_no_inference_if_inspection_or_planning_failed(self):
        for action, mutate in [
            ("inspect", lambda r: r["config"].update(architecture="qwen3")),
            ("inspect", lambda r: r["shards"].pop()),
            ("model-fit", lambda r: r["host_gpu_state_reserve_plan"].update(status="not_available")),
        ]:
            self.calls.clear()
            self.fault = action, mutate
            self.assertEqual(self.run_cli(), 1)
            self.assertNotIn("bench", self.calls)

    def test_rejects_invalid_native_evidence(self):
        for mutate in [
            lambda r: r["runtime"]["execution"].update(backend="cpu"),
            lambda r: r["runtime"]["execution"]["adapter"].update(name="llvmpipe"),
            lambda r: r["runtime"]["execution"]["adapter"].update(software=True),
            lambda r: r.update(prompt_tokens_per_request=4),
            lambda r: r.update(identical_greedy_checksums=False),
            lambda r: r["samples"][0].update(greedy_checksum=[2]),
            lambda r: r.update(median_aggregate_decode_steps_per_second=float("nan")),
            lambda r: r["runtime"]["shards"].reverse(),
            lambda r: r.update(concurrent_requests=4),
        ]:
            self.fault = "bench", mutate
            with self.subTest(mutate=mutate):
                self.assertEqual(self.run_cli(), 1)
                self.assertFalse(json.loads(self.output.read_text())["passed"])

    def test_guard_inputs_and_invalid_budgets(self):
        alias = self.root / "alias.json"
        alias.hardlink_to(self.shards[1])
        for flags in (("--output", str(alias)), ("--output", str(self.prompt)), ("--warmup", "0"),
                      ("--contexts", "128"), ("--model", str(self.shards[1])), ("--target-vram-mib", "0")):
            with self.assertRaises(SystemExit):
                self.run_cli(*flags)
        self.assertEqual(self.shards[1].read_bytes(), b"\x01" * 8)
        self.assertEqual(self.prompt.read_bytes(), b"private input")
        self.assertFalse(self.calls)

    def test_timeout_and_non_json(self):
        for response in (subprocess.TimeoutExpired("bench", 1), lambda *a, **k: subprocess.CompletedProcess([], 0, b"[]")):
            self.assertEqual(self.run_cli(simulate=response), 1)
            self.assertFalse(json.loads(self.output.read_text())["passed"])


if __name__ == "__main__":
    unittest.main()
