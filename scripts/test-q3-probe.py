"""Offline checks of the Q3 probe's native boundary and output validation."""
import ctypes as ct
import importlib.util
from pathlib import Path
import struct
import unittest

import vulkan_probe as probe

spec = importlib.util.spec_from_file_location("q3_probe", Path(__file__).with_name("validate-q3-vulkan.py"))
q3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q3)


def header(version=0x10300, bound=8, schema=0):
    return struct.pack("<5I", 0x07230203, version, 0, bound, schema)


class ProbeTests(unittest.TestCase):
    def test_rejects_incomplete_or_invalid_header_before_loading_vulkan(self):
        data = header()
        for malformed in (data[:4], data[:16], data + b"x", bytes(20),
                          header(bound=0), header(schema=1)):
            with self.subTest(data=malformed.hex()), self.assertRaises(ValueError):
                probe.check_spirv_header(malformed)

    def test_accepts_versions_for_the_requested_vulkan_target(self):
        for version in (0x10000, 0x10100, 0x10200, 0x10300):
            self.assertEqual(probe.check_spirv_header(header(version)), version)
        for version in (0, 0x10301, 0x10400, 0x10600):
            with self.subTest(version=version), self.assertRaises(ValueError):
                probe.check_spirv_header(header(version))

    @unittest.skipUnless(ct.sizeof(ct.c_void_p) == 8, "The probe supports 64-bit hosts")
    def test_native_struct_layout_on_windows_and_linux(self):
        # Vulkan's 64-bit ABI uses uint32_t enums, pointers and VkDeviceSize.
        # These offsets also hold for Windows, where C unsigned long is 32-bit.
        for structure, size in ((probe.AppInfo, 48), (probe.BufferInfo, 56),
                                (probe.MemoryInfo, 32), (probe.ShaderInfo, 40),
                                (probe.StageInfo, 48), (probe.ComputeInfo, 96),
                                (probe.WriteInfo, 64), (probe.SubmitInfo, 72)):
            self.assertEqual(ct.sizeof(structure), size, structure.__name__)
        self.assertEqual(probe.BufferInfo.bytes.offset, 24)
        self.assertEqual(probe.ComputeInfo.stage.offset, 24)
        self.assertEqual(probe.ComputeInfo.layout.offset, 72)

    def test_rejects_truncated_or_nonfinite_results_and_padding_writes(self):
        q3.compare("sample", [1., 2., q3.PAD], [1., 2.])
        for actual in ([1.], [1., float("nan")], [1., float("inf")], [1., 2., 0.]):
            with self.subTest(actual=actual), self.assertRaises(AssertionError):
                q3.compare("sample", actual, [1., 2.])

    def test_geometry_rejected_before_native_allocations(self):
        for shape in ((1, 0, 1, 1, 1), (3, 2, 1, 1, 1), (2, 1, 1, 2, 1),
                      (2, 1, 1, 65536, 65536), (1, 1, 1, 1, 2**32)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                q3.Layout(*shape)
        # The largest test spans packed blocks and two softmax loop iterations.
        q3.Layout(4, 2, 128, 131, 134)


if __name__ == "__main__":
    unittest.main()
