"""CPU model of the transfer schedule and an independent OS page-lock probe.

Run with python3 scripts/test-overlap-upload.py -v. No GPU is required. The
probe only locks anonymous pages it owns, never driver allocations.
"""
import ctypes as c
import mmap
import os
import unittest


def simulate(data, slot_size, events, fail_at=None):
    """Defer each DMA read until after host work to expose premature reuse."""
    slots = [bytearray(b"X" * slot_size) for _ in range(2)]
    chunks = [data[i:i + slot_size] for i in range(0, len(data), slot_size)]
    dest = bytearray((len(data) + 3) & ~3)

    def fill(i):
        events.append(("fill", i % 2))
        if i == fail_at:
            raise RuntimeError("host write failed")
        chunk = chunks[i]
        n = (len(chunk) + 3) & ~3
        slots[i % 2][:n] = chunk.ljust(n, b"\0")

    if chunks:
        fill(0)
    for i, chunk in enumerate(chunks):
        events.append(("submit", i % 2))
        try:
            if i + 1 < len(chunks):
                fill(i + 1)
        finally:
            start = i * slot_size
            n = (len(chunk) + 3) & ~3
            dest[start:start + n] = slots[i % 2][:n]
            events.append(("join", i % 2))
    return bytes(dest)


class Overlap(unittest.TestCase):
    def test_boundaries_and_reuse(self):
        for length in range(1, 130):
            data = bytes(range(length))
            self.assertEqual(simulate(data, 16, []), data + bytes(-length % 4))

    def test_fill_during_transfer(self):
        log = []
        simulate(bytes(33), 16, log)
        self.assertEqual(log, [
            ("fill", 0), ("submit", 0), ("fill", 1), ("join", 0),
            ("submit", 1), ("fill", 0), ("join", 1), ("submit", 0), ("join", 0),
        ])

    def test_failure_joins(self):
        log = []
        with self.assertRaisesRegex(RuntimeError, "host write"):
            simulate(bytes(33), 16, log, fail_at=2)
        self.assertEqual(log[-1], ("join", 1))

    def test_two_locked_host_pages(self):
        if os.name == "nt":
            lib = c.WinDLL("kernel32", use_last_error=True)
            lock, unlock = lib.VirtualLock, lib.VirtualUnlock
            ok, error = bool, c.get_last_error
        else:
            lib = c.CDLL(None, use_errno=True)
            if not hasattr(lib, "mlock"):
                self.skipTest("mlock unavailable")
            lock, unlock = lib.mlock, lib.munlock
            ok, error = lambda code: code == 0, c.get_errno
        lock.argtypes = unlock.argtypes = [c.c_void_p, c.c_size_t]
        n = 2 * mmap.PAGESIZE
        with mmap.mmap(-1, n) as pages:
            address = c.addressof(c.c_char.from_buffer(pages))
            if not ok(lock(address, n)):
                self.skipTest(f"OS declined page lock, error {error()}")
            try:
                pages[0], pages[mmap.PAGESIZE] = 1, 2
                self.assertEqual(pages[::mmap.PAGESIZE], b"\x01\x02")
            finally:
                self.assertTrue(ok(unlock(address, n)), f"unlock error {error()}")


if __name__ == "__main__":
    unittest.main()
