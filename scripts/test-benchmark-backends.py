#!/usr/bin/env python3
"""Offline evidence-contract tests, not GPU performance measurements."""
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("backends", Path(__file__).with_name("benchmark-backends.py"))
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)


def external(backend="vulkan", phase="prefill"):
    row = {key: 0 for key in b.MATCH_FIELDS}
    row.update(build_commit="a"*40, model_type="tiny", model_size=1000,
               model_n_params=200, gpu_info="Physical GPU", cpu_info="CPU",
               n_prompt=8 if phase == "prefill" else 0,
               n_gen=4 if phase == "decode" else 0,
               n_depth=8 if phase == "decode" else 0,
               n_threads=2, n_batch=16, n_ubatch=8, n_gpu_layers=999,
               type_k="f32", type_v="f32",
               devices="Vulkan0" if backend == "vulkan" else "ROCm0",
               backends="Vulkan" if backend == "vulkan" else "HIP",
               samples_ts=[100.0]*3,
               samples_ns=[(8 if phase == "prefill" else 4)*1e7]*3)
    return row


def native():
    return dict(engine="nextora-native", identical_greedy_checksums=True,
                concurrent_requests=1, repetitions=3, decode_steps_per_request=4,
                model_config={"context_length":32}, worker_threads=2,
                runtime={"execution":{"backend":"cpu"}, "shards":[]},
                prompt_tokens_per_request=8,
                samples=[{"greedy_checksum":[123], "aggregate_prefill_tokens_per_second":10,
                          "aggregate_decode_steps_per_second":20} for _ in range(3)])


def validated(row, backend="vulkan", phase="prefill"):
    result = b.validate_llama([row], backend, "Vulkan0" if backend=="vulkan" else "ROCm0",
                             phase, 8, 4, 3, 2, 16, 8)
    result["round"]=1
    return result


class EvidenceTests(unittest.TestCase):
    def test_comparison_requires_every_matched_evidence_field(self):
        left, right=validated(external()), validated(external("rocm"), "rocm")
        pair=[left,right]
        result=b.compare_external(pair)[0]
        self.assertTrue(result["eligible"])
        self.assertEqual(result["rocm_over_vulkan_rate_ratio"],1.0)
        self.assertFalse(result["same_physical_device_verified"])
        for key in b.MATCH_FIELDS:
            changed=copy.deepcopy(pair)
            del changed[1]["raw"][key]
            self.assertFalse(b.compare_external(changed)[0]["eligible"],key)
            changed=copy.deepcopy(pair)
            changed[1]["raw"][key]="different"
            self.assertIsNone(b.compare_external(changed)[0]["rocm_over_vulkan_rate_ratio"],key)
        pair[1]["round"]=2
        self.assertFalse(b.compare_external(pair)[0]["eligible"])

    def test_external_backend_workload_and_sample_failures(self):
        for field, value in (("devices","Vulkan1"),("backends","CPU"),("n_depth",1),
                ("n_gpu_layers",0),("type_k","q8_0"),("n_cpu_moe",1),
                ("no_op_offload",1),("n_threads",1),("flash_attn",1),
                ("gpu_info","llvmpipe"),("build_commit","unknown"),
                ("samples_ts",[float("nan")]*3),("samples_ns",[0]*3),
                ("samples_ns",[1]*3),("samples_ts",[100])):
            row=external();row[field]=value
            with self.assertRaises(ValueError,msg=field):validated(row)
        row=external();row["flash_attn"]=1
        b.validate_llama([row],"vulkan","Vulkan0","prefill",8,4,3,2,16,8,"on")
        validated(external("rocm","decode"),"rocm","decode")

    def test_native_checks_actual_checksums_and_execution(self):
        b.validate_native(native(),"cpu",4,3,32,2)
        for field, value in (("worker_threads",1),("decode_steps_per_request",1),
                             ("identical_greedy_checksums",False)):
            row=native();row[field]=value
            with self.assertRaises(ValueError):b.validate_native(row,"cpu",4,3,32,2)
        row=native();row["samples"][1]["greedy_checksum"]=[456]
        with self.assertRaises(ValueError):b.validate_native(row,"cpu",4,3,32,2)
        row=native();row["runtime"]["execution"]["backend"]="vulkan"
        with self.assertRaises(ValueError):b.validate_native(row,"cpu",4,3,32,2)

    def test_shards_and_exclusive_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            one=root/"m-00001-of-00002.gguf";one.write_bytes(b"one")
            with self.assertRaises(FileNotFoundError):b.model_shards(one)
            two=root/"m-00002-of-00002.gguf";two.write_bytes(b"two")
            self.assertEqual(b.model_shards(one),[one,two])
            with self.assertRaises(ValueError):b.model_shards(two)
            out=root/"report.json";b.save_new_report(out,{"passed":True})
            before=out.read_bytes()
            with self.assertRaises(FileExistsError):b.save_new_report(out,{"passed":False})
            self.assertEqual(out.read_bytes(),before)
            with self.assertRaises(ValueError):b.protect_output(one,[one])
            self.assertEqual(one.read_bytes(),b"one")

    def run_mocked(self, root, fail=False):
        model=root/"model.gguf";model.write_bytes(b"synthetic model")
        prompt=root/"prompt.txt";prompt.write_text("private prompt text")
        native_binary=root/"nextora";native_binary.write_bytes(b"native")
        vulkan=root/"vulkan";vulkan.write_bytes(b"vulkan")
        rocm=root/"rocm";rocm.write_bytes(b"rocm")
        output=root/"report.json"
        calls=[]
        def execute(command, timeout, input_text=None):
            calls.append(command)
            if Path(command[0]).name=="nextora":
                self.assertEqual(input_text,"private prompt text")
                row=native();row["runtime"]["shards"]=[str(model)]
                return row
            if fail:raise ValueError("selected backend failed")
            backend=Path(command[0]).name
            phase="prefill" if command[command.index("-n")+1]=="0" else "decode"
            return [external(backend,phase)]
        argv=["--model",str(model),"--nextora",str(native_binary),"--nextora-backend","cpu",
              "--prompt-file",str(prompt),"--llama-vulkan",str(vulkan),"--llama-rocm",str(rocm),
              "--ctx","32","--decode-steps","4","--threads","2","--reps","3","--rounds","2",
              "--batch","16","--ubatch","8","--output",str(output)]
        with patch.object(b,"run_json",side_effect=execute), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            if fail:
                with self.assertRaises(ValueError):b.main(argv)
                self.assertFalse(output.exists())
                return
            self.assertEqual(b.main(argv),0)
        report=json.loads(output.read_text())
        self.assertEqual(report["run_order"],["nextora","vulkan:prefill:1","vulkan:decode:1",
                "rocm:prefill:1","rocm:decode:1","rocm:prefill:2","rocm:decode:2",
                "vulkan:prefill:2","vulkan:decode:2"])
        self.assertNotIn("private prompt text",output.read_text())
        self.assertEqual(report["prompt_sha256"], hashlib.sha256(b"private prompt text").hexdigest())
        self.assertIsNone(report["native_vs_llama_rate_ratio"])
        self.assertTrue(all(c["eligible"] for c in report["external_comparison"]))
        self.assertEqual(len(report["model"]["shards"][0]["sha256"]),64)
        self.assertEqual(len(calls),9)

    def test_end_to_end_order_and_prompt_privacy(self):
        with tempfile.TemporaryDirectory() as d:self.run_mocked(Path(d))

    def test_selected_failure_does_not_publish(self):
        with tempfile.TemporaryDirectory() as d:self.run_mocked(Path(d),True)


if __name__=="__main__":
    unittest.main()
