"""Tests for explore.py schema inspection and safe read-only access."""
import contextlib
import hashlib
import io
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import explore  # noqa: E402


class ExploreTests(unittest.TestCase):
    def test_main_reads_chinook_without_modifying_file(self):
        before = hashlib.sha256(explore.DB_PATH.read_bytes()).hexdigest()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = explore.main()
        after = hashlib.sha256(explore.DB_PATH.read_bytes()).hexdigest()
        self.assertEqual(code, 0)
        self.assertEqual(before, after)
        self.assertIn("=== TABLES + ROW COUNTS ===", out.getvalue())
        self.assertIn("Artist(", out.getvalue())

    def test_main_returns_one_when_db_missing(self):
        out = io.StringIO()
        missing = ROOT / "does_not_exist.db"
        with mock.patch.object(explore, "DB_PATH", missing), contextlib.redirect_stdout(out):
            code = explore.main()
        self.assertEqual(code, 1)
        self.assertIn("DB not found", out.getvalue())

    def test_main_closes_connection_on_query_error(self):
        fake_conn = mock.Mock()
        with mock.patch.object(explore.sqlite3, "connect", return_value=fake_conn), \
                mock.patch.object(explore, "get_tables", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                explore.main()
        fake_conn.close.assert_called_once()

    def test_get_schema_escapes_double_quotes_in_table_name(self):
        import sqlite3

        conn = sqlite3.connect(":memory:")
        try:
            conn.execute('CREATE TABLE "weird""name" (id INTEGER)')
            schema = explore.get_schema(conn)
            self.assertIn('weird"name(id INTEGER)', schema)
        finally:
            conn.close()

    def test_main_entrypoint_exits_nonzero_when_db_missing(self):
        import subprocess

        code = (
            "import explore; from pathlib import Path; "
            "explore.DB_PATH = Path('does_not_exist.db'); "
            "raise SystemExit(explore.main())"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 1)
        self.assertIn("DB not found", proc.stdout)


if __name__ == "__main__":
    unittest.main()
