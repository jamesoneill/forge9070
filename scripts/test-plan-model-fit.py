from pathlib import Path
import json
import runpy
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).with_name("plan-model-fit.py")
module = runpy.run_path(str(SCRIPT))
plan, MIB = module["plan"], module["MIB"]


def report(moe=True):
    geometry = dict(embedding=2048, heads=32, kv_heads=4, head_dim=128, vocab=100000,
                    ffn=768, scaled_rope=False, experts=128 if moe else 0, selected=8 if moe else 0,
                    packed_route_bytes=24*MIB if moe else 0, routed_expert_bytes=24*1024*MIB if moe else 0,
                    training_context_tokens=65536, rows=[])
    for ctx in (4096, 8192, 16384, 32768, 65536):
        for precision, row in [("F32", 2048), ("Q4_64", 272)]:
            attention = ctx*32*4 if precision == "F32" else (ctx//1024)*32*130*4
            geometry["rows"].append(dict(configured_context_tokens=ctx, kv_precision=precision,
                kv_placement="gpu", resident_dense_weight_bytes=2048*MIB, kv_payload_bytes=48*2*row*ctx,
                kv_growth_overlap_bytes=row*(ctx//2), attention_scratch_bytes=attention))
    return dict(schema="nextora.model_fit.v1", engine="nextora-native",
                architecture="qwen3moe" if moe else "qwen3", resident_grid=geometry,
                gpu=dict(nominal_capacity_bytes=16384*MIB, fit_allocation_budget_bytes=9600*MIB,
                         advisory_nextora_owned_allocation_ceiling_bytes=16384*MIB*8//10),
                host_gpu_state_reserve_plan=dict(status="planned", details=dict(
                    state_slots=4, state_reserve_bytes=384*MIB, available_bytes=16384*MIB,
                    dense_page_allowance_bytes=2048*MIB, os_margin_bytes=4096*MIB,
                    ram_context_peak_bytes=0, ram_expert_bank_budget_bytes=0)))


class Planning(unittest.TestCase):
    def test_dense_once_and_state_once_per_slot(self):
        result = plan(report(), extra_gpu_mib=40)
        self.assertEqual(result["gpu_owned_budget_bytes"], 9600*MIB)
        self.assertEqual(len(result["rows"]), 20)
        one, four = result["rows"][:2]
        self.assertEqual(four["gpu_base_peak_bytes"], one["gpu_base_peak_bytes"]*4 - 3*(2048+40)*MIB)
        self.assertEqual(four["host_balance_bytes"], (16384-4096-2048-4*96)*MIB)
        self.assertEqual(one["gpu_expert_ceiling_bytes"], 9600*MIB-one["gpu_base_peak_bytes"])
        self.assertFalse(result["allocation_verified"])

    def test_context_and_kv_format_change_residency(self):
        rows = plan(report())["rows"]
        f32, q4 = rows[0], rows[2]
        self.assertEqual(q4["kv_bytes"]*2048, f32["kv_bytes"]*272)
        self.assertGreater(q4["gpu_expert_ceiling_bytes"], f32["gpu_expert_ceiling_bytes"])
        self.assertLess(rows[-3]["gpu_balance_bytes"], 0)
        self.assertEqual(rows[-3]["gpu_expert_ceiling_bytes"], 0)
        self.assertGreater(f32["gpu_expert_ceiling_bytes"], rows[4]["gpu_expert_ceiling_bytes"])

    def test_packed_working_buffers_and_dense_eager_kv(self):
        moerow = plan(report())["rows"][0]
        words = 2 + 4*2048 + 2*(32+4)*128 + 100000 + 8*(2*768+2048+2) + 256 + 16
        self.assertEqual(moerow["working_bytes"], words*4 + 24*MIB)
        dense = plan(report(False))["rows"]
        self.assertEqual(dense[0]["growth_overlap_bytes"], 0)
        self.assertGreater(dense[2]["growth_overlap_bytes"], 0)
        self.assertTrue(all(r["gpu_expert_ceiling_bytes"] == r["host_expert_ceiling_bytes"] == 0
                            for r in dense if r["status"] == "estimate"))

    def test_compact_multiple_slots_are_unsupported_and_have_no_estimate(self):
        rows = plan(report(), requests=[1, 2, 3, 4])["rows"]
        for r in rows:
            if r["kv_precision"] == "Q4_64" and r["slots"] > 1:
                self.assertEqual(r["status"], "unsupported")
                self.assertNotIn("gpu_expert_ceiling_bytes", r)
            else:
                self.assertEqual(r["status"], "estimate")

    def test_unavailable_adapters_and_host_never_report_fit(self):
        data = report()
        data["gpu"] = dict(nominal_capacity_bytes=None)
        data["host_gpu_state_reserve_plan"] = dict(status="not_available")
        row = plan(data)["rows"][0]
        for key in ("host_balance_bytes", "gpu_balance_bytes", "host_expert_ceiling_bytes", "gpu_expert_ceiling_bytes"):
            self.assertIsNone(row[key])

    def test_headroom_defaults_and_negative_host_budget(self):
        data = report()
        gpu = data["gpu"]
        del gpu["fit_allocation_budget_bytes"]
        self.assertEqual(plan(data)["gpu_owned_budget_bytes"], 16384*MIB*7//10)
        gpu["advisory_nextora_owned_allocation_ceiling_bytes"] = 9000*MIB
        host = data["host_gpu_state_reserve_plan"]["details"]
        host["available_bytes"] = 6240*MIB
        result = plan(data)
        self.assertEqual(result["gpu_owned_budget_bytes"], 9000*MIB)
        self.assertEqual(result["rows"][1]["host_expert_ceiling_bytes"], 0)
        self.assertEqual(result["rows"][1]["host_balance_bytes"], -288*MIB)

    def test_expert_payload_is_a_ceiling(self):
        data = report()
        data["resident_grid"]["routed_expert_bytes"] = 100*MIB
        row = plan(data)["rows"][0]
        self.assertEqual(row["gpu_expert_ceiling_bytes"], 100*MIB)
        self.assertEqual(row["host_expert_ceiling_bytes"], 100*MIB)

    def test_skips_and_bad_inputs(self):
        data = report()
        data["resident_grid"]["rows"].append(dict(configured_context_tokens=131072, status="outside_declared_context"))
        self.assertEqual(plan(data)["skipped_contexts"], [131072])
        for requests in ([], [0], [5], [True], [1, 1]):
            with self.assertRaises(ValueError):
                plan(data, requests)
        for field, value in [("kv_payload_bytes", -1), ("kv_precision", "Q3"), ("kv_placement", "ram"),
                             ("attention_scratch_bytes", True), ("resident_dense_weight_bytes", 2**64-1)]:
            invalid = report()
            invalid["resident_grid"]["rows"][0][field] = value
            with self.assertRaises(ValueError):
                plan(invalid)

    def test_cli_output_omits_filename_and_path(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"private-input.json"
            path.write_text(json.dumps(dict(report(), model_file_name="private.gguf")), encoding="utf-8")
            raw = subprocess.check_output([sys.executable, str(SCRIPT), "--report", str(path),
                                           "--requests", "2", "3"], text=True)
            self.assertNotIn("private", raw)
            self.assertEqual({r["slots"] for r in json.loads(raw)["rows"]}, {2, 3})


if __name__ == "__main__":
    unittest.main()
