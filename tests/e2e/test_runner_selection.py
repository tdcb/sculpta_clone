import json
import subprocess
import sys
import unittest
from pathlib import Path


class SelectionTests(unittest.TestCase):
    def test_empty_selection_fails_even_when_unbuilt_is_allowed(self):
        runner = Path(__file__).with_name("run_e2e.py")
        for flags in ([], ["--allow-unbuilt", "--json"]):
            result = subprocess.run(
                [sys.executable, str(runner), "--tier", "2", "--filter", "nonexistent-case", *flags],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 1)
            if "--json" in flags:
                report = json.loads(result.stdout)
                self.assertFalse(report["ok"])
                self.assertEqual(report["summary"]["total"], 0)
                self.assertIn("No tests matched", report["error"])
            else:
                self.assertIn("No tests matched", result.stderr)
