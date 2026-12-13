import sys
import unittest

from helpers import McpClient


class FramingTests(unittest.TestCase):
    def test_coalesced_lines_are_not_lost(self):
        code = 'import time; print("first\\nsecond", flush=True); time.sleep(0.5)'
        with McpClient([sys.executable, "-c", code]) as client:
            self.assertEqual(client._read_line(), "first")
            self.assertEqual(client._read_line(timeout=0.1), "second")

    def test_partial_line_times_out_without_losing_prefix(self):
        code = 'import sys, select; print("ready"); print("caf", end="", flush=True); select.select([sys.stdin], [], [], 2); print("é")'
        with McpClient([sys.executable, "-c", code]) as client:
            self.assertEqual(client._read_line(), "ready")
            self.assertIsNone(client._read_line(timeout=0.1))
            self.assertEqual(client.send_raw("continue", expect_response=False, wait=2), "café")
