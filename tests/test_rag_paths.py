import shutil
import tempfile
import unittest
from pathlib import Path

from research.rag.query_rag import DEFAULT_DB_PATH, query_kb


class DatabasePathTests(unittest.TestCase):
    def test_literal_uri_characters_do_not_redirect_sqlite(self):
        expected = query_kb("filament")["results"]
        self.assertTrue(expected)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("kb #1.sqlite", "kb%20copy.sqlite"):
                path = folder / name
                shutil.copyfile(DEFAULT_DB_PATH, path)
                self.assertEqual(query_kb("filament", db_path=path)["results"], expected)
                self.assertEqual(list(folder.iterdir()), [path])
                path.unlink()
