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

    def test_main_rejects_directory_and_skips_missing_sample_tables(self):
        import sqlite3
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out = io.StringIO()
            with mock.patch.object(explore, "DB_PATH", Path(tmp)), contextlib.redirect_stdout(out):
                self.assertEqual(explore.main(), 1)
            self.assertIn("DB not found", out.getvalue())

            custom_db = Path(tmp) / "custom.db"
            c = sqlite3.connect(custom_db)
            c.execute("CREATE TABLE Notes (id INTEGER PRIMARY KEY, body TEXT)")
            c.close()

            out2 = io.StringIO()
            with mock.patch.object(explore, "DB_PATH", custom_db), contextlib.redirect_stdout(out2):
                self.assertEqual(explore.main(), 0)
            self.assertIn("Notes(id INTEGER, body TEXT)", out2.getvalue())
            self.assertNotIn("SAMPLE QUERY", out2.getvalue())

    def test_get_schema_omits_trailing_space_for_untyped_columns(self):
        import sqlite3

        conn = sqlite3.connect(":memory:")
        try:
            conn.execute("CREATE TABLE Notes (id, body TEXT, extra)")
            self.assertEqual(explore.get_schema(conn), "Notes(id, body TEXT, extra)")
        finally:
            conn.close()

    def test_get_schema_includes_generated_columns_and_excludes_hidden(self):
        import sqlite3

        with contextlib.closing(sqlite3.connect(":memory:")) as conn:
            conn.executescript("""
                CREATE TABLE Items (
                    price REAL,
                    total REAL GENERATED ALWAYS AS (price * 1.1) STORED,
                    label TEXT GENERATED ALWAYS AS ('item') VIRTUAL
                );
                CREATE VIRTUAL TABLE Docs USING fts5(title, body);
            """)
            schema = explore.get_schema(conn)
        self.assertIn("Items(price REAL, total REAL, label TEXT)", schema)
        self.assertIn("Docs(title, body)", schema)


    def test_schema_reports_declared_composite_and_implicit_foreign_keys(self):
        import sqlite3

        with contextlib.closing(sqlite3.connect(":memory:")) as conn:
            conn.executescript("""
                CREATE TABLE "Warehouse""Stock" (
                    "tenant id" INTEGER, "item""code" TEXT,
                    PRIMARY KEY ("tenant id", "item""code")
                );
                CREATE TABLE Orders (
                    id INTEGER, tenant INTEGER, item TEXT,
                    FOREIGN KEY (tenant, item) REFERENCES "Warehouse""Stock"
                );
                CREATE TABLE Returns (
                    tenant INTEGER, item TEXT,
                    FOREIGN KEY (tenant, item)
                        REFERENCES "warehouse""stock" ("tenant ID", "item""code")
                );
                CREATE TABLE People (
                    id INTEGER PRIMARY KEY, boss INTEGER REFERENCES People(id)
                );
                CREATE TABLE Unrelated (id INTEGER, tenant INTEGER, item TEXT);
                CREATE TABLE Broken (id INTEGER REFERENCES Missing(id));
            """)
            schema = explore.get_schema(conn)
            self.assertIn(
                '"Orders"("tenant", "item") REFERENCES "Warehouse""Stock"'
                '("tenant id", "item""code")',
                schema,
            )
            self.assertIn(
                '"Returns"("tenant", "item") REFERENCES "Warehouse""Stock"'
                '("tenant id", "item""code")',
                schema,
            )
            self.assertIn('"People"("boss") REFERENCES "People"("id")', schema)
            self.assertIn("Unrelated(id INTEGER, tenant INTEGER, item TEXT)", schema)
            self.assertNotIn('"Unrelated"(', schema)
            self.assertNotIn('"Broken"(', schema)
            self.assertEqual(schema, explore.get_schema(conn))

if __name__ == "__main__":
    unittest.main()
