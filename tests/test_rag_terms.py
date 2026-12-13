import sqlite3
import unittest
from contextlib import closing

from research.rag.query_rag import DEFAULT_DB_PATH, query_kb


class TermLookupTests(unittest.TestCase):
    @unittest.skipUnless(hasattr(sqlite3.Connection, "setlimit"), "requires Python 3.11")
    def test_long_query_preserves_scores_under_low_bind_limit(self):
        query = "filament filament " + " ".join(f"absent{i}" for i in range(40)) + " nozzle extrusion"
        with closing(sqlite3.connect(DEFAULT_DB_PATH.as_uri() + "?mode=ro", uri=True, cached_statements=0)) as conn:
            expected = query_kb(query, conn=conn)["results"]
            self.assertTrue(expected)
            conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 16)
            self.assertEqual(query_kb(query, conn=conn)["results"], expected)
