"""Offline evidence tests for the two-host grid. Captures here are synthetic."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import importlib.util


def load(script):
    spec = importlib.util.spec_from_file_location(script, Path(__file__).with_name(script + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


g = load("benchmark-radeon-grid")
fixtures = load("test-compare-radeon-hosts")


def grid(wsl=False):
    rows = []
    for ctx in g.CONTEXTS:
        for n in g.SLOTS:
            report = fixtures.report(wsl)
            raw = report["native"]["raw"]
            adapter = raw["runtime"]["execution"]["adapter"]
            adapter.update(index=1, driver_version_raw=200 if wsl else 100)
            raw.update(prompt_tokens_per_request=ctx-4, bench_prompt_tokens=ctx-4, concurrent_requests=n)
            raw["model_config"]["context_length"] = ctx
            report["workload"].update(concurrent_requests=n, bench_prompt_tokens=ctx-4,
                                      prompt_tokens=ctx-4, native_context_capacity=ctx)
            for sample in raw["samples"]:
                sample.update(greedy_checksum=[123]*n, aggregate_prefill_tokens_per_second=(ctx-4)*n/0.8,
                              aggregate_decode_steps_per_second=4*n/0.2)
            report["native"] = g.lab.validate_native(raw, "vulkan", 4, 3, ctx, 2, n)
            rows.append(report)
    return dict(schema=g.SCHEMA, known_answer="AAAA", fixture_sha256=g.FIXTURE_SHA256,
                preflight_adapter=g.adapter_identity(raw, 1), runs=rows)


class EvidenceTest(unittest.TestCase):
    def test_matched_grid_all_cells(self):
        result = g.compare(grid(), grid(True))
        self.assertEqual(len(result["runs"]), 10)
        self.assertEqual(result["runs"][-1]["native_vulkan"]["decode"]["windows_median"], 80.0)
        self.assertFalse(result["runs"][0]["same_physical_device_verified"])

    def test_reject_missing_duplicate_and_changed_cells(self):
        for change in ("missing", "duplicate", "driver", "software", "answer", "digest", "rate", "request"):
            with self.subTest(change=change), self.assertRaises(ValueError):
                a = grid()
                raw = a["runs"][1]["native"]["raw"]
                adapter = raw["runtime"]["execution"]["adapter"]
                if change == "missing": a["runs"].pop()
                if change == "duplicate": a["runs"][0] = a["runs"][1]
                if change == "driver": adapter["driver_version_raw"] = 1234
                if change == "software": adapter["software"] = True
                if change == "answer": a["known_answer"] = "ABCD"
                if change == "digest": a["fixture_sha256"] = "1"*64
                if change == "rate": raw["samples"][0]["prefill_seconds"] = 0.25
                if change == "request": raw["samples"][0]["greedy_checksum"][2] = 99
                g.validate_grid(a, "windows")

    def test_same_wrong_answer_across_a_single_cell(self):
        a = grid()
        native = a["runs"][1]["native"]
        native["greedy_checksum"] = 456
        for sample in native["raw"]["samples"]:
            sample["greedy_checksum"] = [456] * 4
        with self.assertRaisesRegex(ValueError, "across concurrency"):
            g.validate_grid(a, "windows")

    def test_model_geometry_must_stay_constant_across_the_sweep(self):
        a = grid()
        for report in a["runs"]:
            report["native"]["raw"]["model_config"].update(embedding_length=128, head_count=4)
        g.validate_grid(a, "windows")
        for field in ("embedding_length", "head_count"):
            with self.subTest(field=field):
                config = a["runs"][1]["native"]["raw"]["model_config"]
                original = config[field]
                config[field] = original * 2
                with self.assertRaisesRegex(ValueError, "mixed host, model or workload"):
                    g.validate_grid(a, "windows")
                config[field] = original

    def test_preflight_rejects_wrong_output_before_benchmarking(self):
        fixture = Path("model.gguf").resolve()
        raw = grid()["runs"][0]["native"]["raw"]
        raw.update(text="AAAA", generated_tokens=4, token_ids=[65]*4, model=str(fixture))
        with patch.object(g.lab, "run_json", return_value=raw):
            self.assertEqual(g.preflight("binary", fixture, 1, 30)["driver_version_raw"], 100)
            with self.assertRaises(ValueError):
                g.preflight("binary", fixture, 2, 30)
            raw["token_ids"] = [99]*4
            with self.assertRaisesRegex(ValueError, "known-answer"):
                g.preflight("binary", fixture, 1, 30)

    def test_optional_rocm_is_separate_single_stream_evidence(self):
        from types import SimpleNamespace
        args = SimpleNamespace(llama_rocm_device="ROCm0", timeout=60)
        a = grid()
        def execute(cmd, timeout):
            field = lambda name: int(cmd[cmd.index(name)+1])
            phase = "decode" if field("-n") else "prefill"
            raw = fixtures.fixtures.external("rocm", phase)
            count = field("-n") or field("-p")
            raw.update(n_depth=field("-d"), n_gen=field("-n"), n_prompt=field("-p"),
                       n_batch=512, n_ubatch=512, gpu_info=fixtures.GPU, samples_ns=[count*1e7]*3)
            return [raw]
        with patch.object(g.lab, "run_json", side_effect=execute):
            for report in a["runs"][::2]:
                g.add_rocm_baseline(report, args, "llama-bench", "m.gguf", {"sha256": "c"*64})
            with self.assertRaises(ValueError):
                g.add_rocm_baseline(a["runs"][1], args, "binary", "model", {})
        result = g.compare(a, grid(True))["runs"]
        self.assertEqual(result[0]["separate_llama_cpp_rocm_synthetic"]["windows"]["rounds"], 1)
        self.assertIsNone(result[1]["separate_llama_cpp_rocm_synthetic"]["windows"])
        a["runs"][0]["external_runs"].clear()
        with self.assertRaises(ValueError):
            g.validate_grid(a, "windows")

    def test_capture_uses_fixed_occupancy_and_omits_prompt(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            binary, prompt, model, out = [root / f for f in ("exe", "prompt", "m.gguf", "out")]
            binary.write_bytes(b"test")
            prompt.write_text("private seed")
            model.write_bytes(b"x"*200)
            rows = iter(grid()["runs"])
            def execute(cmd, timeout, text=None):
                field = lambda name: cmd[cmd.index(name)+1]
                if cmd[1] == "generate":
                    raw = grid()["runs"][0]["native"]["raw"]
                    raw.update(text="AAAA", generated_tokens=4, token_ids=[65]*4, model=field("--model"))
                    return raw
                self.assertEqual(text, "private seed")
                raw = next(rows)["native"]["raw"]
                self.assertEqual(int(field("--bench-prompt-tokens")), raw["bench_prompt_tokens"])
                self.assertEqual(int(field("--requests")), raw["concurrent_requests"])
                raw.update(model=str(model))
                raw["runtime"]["shards"] = [str(model)]
                return raw
            with patch.object(g.lab, "run_json", side_effect=execute), patch.object(g.platform, "system", return_value="Windows"), \
                    patch.object(g.platform, "machine", return_value="AMD64"), contextlib.redirect_stdout(io.StringIO()):
                g.main(["capture", "--binary", str(binary), "--model", str(model), "--device", "1",
                        "--prompt-file", str(prompt), "--output", str(out), "--threads", "2",
                        "--driver-note", "fixture", "--decode-steps", "4"])
            self.assertNotIn("private seed", out.read_text())
            self.assertEqual(len(json.loads(out.read_text())["runs"]), 10)


if __name__ == "__main__":
    unittest.main()
