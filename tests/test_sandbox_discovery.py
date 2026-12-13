import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sandbox import sculta


class BinaryDiscoveryTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "uses a shell fixture")
    def test_relative_binary_is_not_replaced_by_path_and_survives_chdir(self):
        cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp, patch.object(sculta, "_CACHED_BIN", None):
            root = Path(tmp).resolve()
            other = root / "other"
            other.mkdir()
            for folder in (root, other):
                binary = folder / "sculta"
                binary.write_text(f"#!/bin/sh\necho {folder.name}\n")
                binary.chmod(0o755)
            try:
                os.chdir(root)
                with patch.dict(os.environ, {"SCULTA_BIN": "./sculta", "PATH": str(other)}):
                    self.assertEqual(sculta.spec().strip(), root.name)
                    os.chdir(other)
                    self.assertEqual(sculta.spec().strip(), root.name)
            finally:
                os.chdir(cwd)

    def test_timeout_does_not_abort_discovery(self):
        with patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("sculta", 10)):
            self.assertFalse(sculta._is_runnable(Path(__file__)))
