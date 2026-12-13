import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research.rag.build_rag import build_database


class RebuildTests(unittest.TestCase):
    def test_build_owns_only_its_staging_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "kb.sqlite"
            other = Path(tmp) / "kb.sqlite.tmp"
            other.write_bytes(b"unrelated")
            db.write_bytes(b"previous")
            with patch("research.rag.build_rag.os.replace", side_effect=OSError("publish failed")):
                with self.assertRaisesRegex(OSError, "publish failed"):
                    build_database(db, quiet=True)
            self.assertEqual(db.read_bytes(), b"previous")
            self.assertEqual(set(db.parent.iterdir()), {db, other})
            result = build_database(db, quiet=True)
            self.assertEqual(result["db_sha256"], hashlib.sha256(db.read_bytes()).hexdigest())
            self.assertEqual(other.read_bytes(), b"unrelated")
            self.assertEqual(set(db.parent.iterdir()), {db, other})
