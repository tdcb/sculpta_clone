import io
import subprocess
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

from sandbox import sculta


@patch.object(sculta, "find_binary", return_value="sculta")
class DiagnosticsTests(unittest.TestCase):
    def test_last_part_warning_survives_without_polluting_json(self, _find):
        result = subprocess.CompletedProcess([], 0, '{"ok":true}', "NOTE: only the last part was exported\n")
        stderr = io.StringIO()
        with patch.object(subprocess, "run", return_value=result), redirect_stderr(stderr):
            self.assertEqual(sculta.eval_pipe("a=box(1,1,1)", as_json=True), {"ok": True})
        self.assertEqual(stderr.getvalue(), result.stderr)

    def test_note_does_not_hide_json_error(self, _find):
        result = subprocess.CompletedProcess([], 1, '{"error":"write failed"}', "NOTE: multiple parts\n")
        with patch.object(subprocess, "run", return_value=result):
            with self.assertRaises(RuntimeError) as error:
                sculta.eval_pipe("", as_json=True)
        self.assertIn("multiple parts", str(error.exception))
        self.assertIn("write failed", str(error.exception))
