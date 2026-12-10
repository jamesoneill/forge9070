#!/usr/bin/env python3
"""Exercise the full conversation driver against a synthetic loopback service."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("bench", Path(__file__).with_name("benchmark-conversations.py"))
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, obj):
        raw = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path != "/v1/status" or self.headers.get("Authorization") != "Bearer test-secret":
            self.send_error(401)
            return
        self.send({"model": "private-id", "admission": {"capacity": self.server.capacity},
                   "runtime": {"engine": "nextora-native", "execution": {"backend": "cpu"},
                               "kv_precision": "F32", "version": "test"}})

    def do_POST(self):
        if self.path != "/v1/chat/completions" or self.headers.get("Authorization") != "Bearer test-secret":
            self.send_error(401)
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        salt, messages = body["cache_salt"], body["messages"]
        text = messages[0]["content"]
        prompt = len(messages) * 20
        with self.server.lock:
            previous = self.server.cache.get(salt)
            self.server.cache[salt] = text
        edited = previous and previous != text
        cached = 0 if previous is None else (8 if edited else 20)
        if self.server.failure == "leak" and len(self.server.cache) == 2:
            cached = 20
        timing = {"cached_prompt_tokens": cached, "decode_seconds": .02, "prefill_seconds": .1}
        if self.server.failure != "legacy":
            timing["recurrent_restored_tokens"] = 8 if edited else 0
        if self.server.failure == "time":
            timing["decode_seconds"] = float("nan")
        if self.server.failure == "count":
            timing["cached_prompt_tokens"] = True
        answer = "hidden-answer"
        if self.server.failure == "stale" and edited:
            answer = "wrong answer"
        self.send({"object": "chat.completion", "model": body["model"], "timings": timing,
                   "usage": {"prompt_tokens": prompt, "completion_tokens": 1, "total_tokens": prompt + 1,
                             "prompt_tokens_details": {"cached_tokens": cached}},
                   "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": answer}}]})


class TestBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        cls.server.lock = threading.Lock()
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def setUp(self):
        self.server.cache = {}
        self.server.capacity = 4
        self.server.failure = None
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name) / "results.json"

    def execute(self, *extra):
        args = ["bench", "--port", str(self.server.server_port), "--model", "private-id",
                "--output", str(self.output), "--auth", "--turns", "4", "--lines", "4", *extra]
        with patch.object(sys, "argv", args), patch.dict(os.environ, NEXTORA_API_KEY="test-secret"):
            bench.main()

    def test_full_sweep_and_privacy(self):
        self.execute()
        data = self.output.read_text(encoding="utf-8")
        for private in ["hidden-answer", "private-id", "test-secret", "step_0", *self.server.cache]:
            self.assertNotIn(private, data)
        report = json.loads(data)
        self.assertTrue(report["namespace_probe_passed"])
        self.assertEqual(len(self.server.cache), 2 + 7 + 14)
        self.assertEqual([r["clients"] for r in report["runs"]], [1, 2, 4])
        for run in report["runs"]:
            self.assertEqual(run["cold_replays_passed"], 2 * run["clients"])
            self.assertEqual(len(run["samples"]), 4 * run["clients"])
            self.assertGreater(run["completion_tokens_per_wall_second"], 0)
            self.assertEqual(run["prefill_tokens_executed"], (20 + 60 + 100 + 140 - 48) * run["clients"])
            for sample in run["samples"]:
                self.assertEqual(sample["recurrent_restored_tokens"], 8 if sample["turn"] == 3 else 0)

    def test_optional_telemetry(self):
        self.server.failure = "legacy"
        self.execute("--clients", "1")
        self.assertIsNone(json.loads(self.output.read_text())["runs"][0]["samples"][0]["recurrent_restored_tokens"])

    def test_reject_bad_evidence_without_replacing_results(self):
        self.output.write_text("old")
        for fault, error in [("stale", "replay mismatch"), ("leak", "fresh namespace"),
                             ("time", "invalid native timing"), ("count", "invalid token")]:
            with self.subTest(fault=fault):
                self.server.failure = fault
                self.server.cache = {}
                with self.assertRaisesRegex(SystemExit, error):
                    self.execute("--clients", "1")
                self.assertEqual(self.output.read_text(), "old")

    def test_reject_undersized_server(self):
        self.server.capacity = 2
        with self.assertRaisesRegex(SystemExit, "--parallel"):
            self.execute()
        self.assertFalse(self.server.cache)


if __name__ == "__main__":
    unittest.main()
