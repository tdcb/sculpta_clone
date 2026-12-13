import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research.rag import build_rag


class BuildDestinations(unittest.TestCase):
    def test_outputs_must_be_distinct_from_sources_and_each_other(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            source = directory / "software.jsonl"
            original = build_rag.SOFTWARE_PATH.read_bytes()
            source.write_bytes(original)
            db = directory / "index.sqlite"
            db.write_bytes(b"previous")
            alias = directory / "alias"
            alias.hardlink_to(source)
            with patch.object(build_rag, "SOFTWARE_PATH", source):
                for target, chunks in [(source, db), (db, alias), (db, db)]:
                    with self.subTest(target=target, chunks=chunks):
                        with self.assertRaisesRegex(ValueError, "overlap"):
                            build_rag.build_database(target, emit_chunks_jsonl=True,
                                                     chunks_jsonl_path=chunks, quiet=True)
                        self.assertEqual(source.read_bytes(), original)
                        self.assertEqual(db.read_bytes(), b"previous")
