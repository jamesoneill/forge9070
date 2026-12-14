"""Replay synthetic responses to exercise the validator's tool-call to JSON-report path."""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


def module():
    source = Path(__file__).with_name("validate-anthropic-api.py")
    spec = importlib.util.spec_from_file_location("validator", source)
    validator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validator)
    return validator


def end(count, reason, stop=None):
    return [dict(type="message_delta", delta=dict(stop_reason=reason, stop_sequence=stop),
                 usage={"output_tokens": count}), dict(type="message_stop")]


def text(value):
    return dict(type="content_block_delta", index=0, delta=dict(type="text_delta", text=value))


def frames():
    start = dict(type="message_start")
    close = dict(type="content_block_stop", index=0)
    return [
        [start, dict(type="content_block_start", index=0, content_block=dict(type="text", text="")),
         text("A"*8), text("A"*16), close, *end(24, "max_tokens")],
        [start, *end(2, "stop_sequence", "AA")],
        [start, dict(type="content_block_start", index=0, content_block=dict(type="tool_use", id="call_1",
                                                                          name="read_file", input={})),
         dict(type="content_block_delta", index=0, delta=dict(type="input_json_delta",
                                                             partial_json='{"path":"src/main.rs"}')),
         close, *end(1, "tool_use")],
        [start, dict(type="error", error=dict(type="api_error"))],
    ]


class ReportTest(unittest.TestCase):
    def test_tool_input_does_not_replace_the_output_path(self):
        validator = module()
        def request(path, body, **opts):
            if opts.get("auth") is False:
                return 401, {}, ""
            if opts.get("content_type"):
                return 400, {}, ""
            self.assertEqual(path, "/v1/chat/completions")
            return 200, {}, 'data: {"type":"chunk"}\n\ndata: [DONE]\n\n'

        responses = [
            (200, dict(type="message", role="assistant", content=[dict(type="text", text="AAAA")],
                       stop_reason="max_tokens", usage={"output_tokens":4})),
            (200, dict(stop_reason="stop_sequence", stop_sequence="AA", content=[])),
            *[(400, {})]*7, (200, {}), (400, {}), (200, {}), (200, dict(stop_reason="tool_use")),
        ]
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory)/"stand-in"
            binary.write_bytes(b"validator-only")
            report = Path(directory)/"nested"/"result.json"
            argv = ["validate-anthropic-api.py", "--binary", str(binary), "--output", str(report)]
            with patch.object(sys, "argv", argv), patch.object(validator.api, "server",
                    return_value=contextlib.nullcontext((None, request))), \
                    patch.object(validator.api, "json_call", side_effect=responses) as calls, \
                    patch.object(validator, "stream_events", side_effect=frames()), \
                    contextlib.redirect_stdout(io.StringIO()):
                validator.main()
            self.assertEqual(calls.call_args.args[2]["messages"][1]["content"][0]["input"],
                             {"path": "src/main.rs"})
            result = json.loads(report.read_text())
            self.assertEqual(result["schema"], "nextora.anthropic-validation.v1")
            self.assertEqual(result["passed"], 10)
            self.assertEqual(result["binary_sha256"], hashlib.sha256(binary.read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()
