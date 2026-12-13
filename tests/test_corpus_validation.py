import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research.scripts import validate_kb


class CorpusTests(unittest.TestCase):
    def test_invalid_records_do_not_abort_the_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "software.jsonl"
            path.write_text('\nnull\n{"source_urls":null}\n\n{bad\n', encoding="utf8")
            with patch.object(validate_kb, "CORPUS_DIR", path.parent):
                result = validate_kb.run_validation(stdlib_only=True)
        stage = next(c for c in result["checks"] if c["name"] == "stage2_corpus")
        self.assertFalse(stage["passed"])
        self.assertEqual(stage["details"]["counts"]["software"], 3)
        for number in (2, 3, 5):
            self.assertIn(f"software.jsonl:{number}", str(stage["details"]["errors"]))

    def test_bad_authorities_are_validation_errors(self):
        for url in ("https://[broken", "https://:443", "http://example.org:wrong"):
            self.assertFalse(validate_kb.is_valid_http_url(url))
