import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import helpers


class PrintDiscoveryTests(unittest.TestCase):
    def test_missing_cargo_uses_debug_or_reports_skip(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"SCULTA_PRINT_BIN": "", "PATH": ""}):
            root = Path(tmp)
            manifest = root / "crates/sculta-print/Cargo.toml"
            manifest.parent.mkdir(parents=True)
            manifest.touch()
            with patch.multiple(helpers, REPO_ROOT=root, CRATES_DIR=root / "crates", _SCULTA_PRINT_BUILT=None):
                available, reason = helpers.check_requirements_available(("sculta_print",))
                self.assertFalse(available)
                self.assertIn("sculta-print", reason)
                debug = root / "target/debug/sculta-print"
                debug.parent.mkdir(parents=True)
                debug.touch()
                self.assertEqual(helpers.find_sculta_print_bin(), debug)
