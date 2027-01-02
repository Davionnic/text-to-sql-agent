"""Tests for the text-to-SQL agent that need no Groq API key or network."""
import hashlib
import os
import sqlite3
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import sql_agent  # noqa: E402
from sql_agent import (  # noqa: E402
    UnsafeQueryError,
    clean_sql,
    connect_read_only,
    generate_sql,
    run_sql,
    validate_read_only,
)

DB_PATH = ROOT / "chinook.db"


def db_hash():
    return hashlib.sha256(DB_PATH.read_bytes()).hexdigest()


class CleanSqlTests(unittest.TestCase):
    def test_plain_sql_is_trimmed(self):
        self.assertEqual(clean_sql("  SELECT 1;  "), "SELECT 1")

    def test_sql_code_fence_is_removed(self):
        self.assertEqual(clean_sql("```sql\nSELECT Name FROM Artist;\n```"), "SELECT Name FROM Artist")
        self.assertEqual(clean_sql("```sqlite\nSELECT Name FROM Artist;\n```"), "SELECT Name FROM Artist")
        self.assertEqual(clean_sql("```sqlite3\nSELECT Name FROM Artist;\n```"), "SELECT Name FROM Artist")
        self.assertEqual(clean_sql("```SQL\nSELECT 1;\n```"), "SELECT 1")

    def test_plain_code_fence_is_removed(self):
        self.assertEqual(clean_sql("```\nSELECT 1\n```"), "SELECT 1")

    def test_non_string_content_returns_empty_string(self):
        self.assertEqual(clean_sql(None), "")
        self.assertEqual(clean_sql(["SELECT 1"]), "")


class ValidateReadOnlyTests(unittest.TestCase):
    def test_select_is_allowed(self):
        self.assertEqual(validate_read_only("SELECT * FROM Artist"), "SELECT * FROM Artist")

    def test_lowercase_select_is_allowed(self):
        validate_read_only("select Name from Artist limit 5")

    def test_cte_is_allowed(self):
        validate_read_only("WITH t AS (SELECT 1 AS n) SELECT n FROM t")

    def test_trailing_semicolon_is_allowed(self):
        validate_read_only("SELECT 1;")

    def test_semicolon_inside_string_is_not_a_second_statement(self):
        validate_read_only("SELECT * FROM Artist WHERE Name = 'AC;DC'")

    def test_semicolon_inside_comment_is_not_a_second_statement(self):
        validate_read_only("-- top artists; best first\nSELECT Name FROM Artist")

    def test_write_statements_are_rejected(self):
        for sql in [
            "DELETE FROM Artist",
            "UPDATE Artist SET Name = 'x'",
            "INSERT INTO Genre (Name) VALUES ('x')",
            "DROP TABLE Artist",
            "CREATE TABLE x (a)",
            "ALTER TABLE Artist RENAME TO A2",
            "ATTACH DATABASE 'other.db' AS other",
            "PRAGMA journal_mode = WAL",
            "VACUUM",
        ]:
            with self.subTest(sql=sql), self.assertRaises(UnsafeQueryError):
                validate_read_only(sql)

    def test_multiple_statements_are_rejected(self):
        with self.assertRaises(UnsafeQueryError):
            validate_read_only("SELECT 1; DROP TABLE Artist")

    def test_empty_sql_is_rejected(self):
        for sql in ["", "   ", "-- only a comment", ";"]:
            with self.subTest(sql=sql), self.assertRaises(UnsafeQueryError):
                validate_read_only(sql)

    def test_identifier_prefixes_and_non_strings_are_rejected(self):
        for bad in [
            "SELECT_FOO FROM Artist",
            "SELECT1",
            "WITH123 x AS (SELECT 1) SELECT 1",
            None,
            123,
        ]:
            with self.subTest(sql=bad), self.assertRaises(UnsafeQueryError):
                validate_read_only(bad)

    def test_clean_sql_handles_backtick_literals_and_other_fence_languages(self):
        self.assertEqual(
            clean_sql("```sql\nSELECT '```' AS ticks;\n```"),
            "SELECT '```' AS ticks",
        )
        self.assertEqual(
            clean_sql("```mysql\nSELECT 1;\n```"),
            "SELECT 1",
        )

    def test_clean_sql_removes_closing_fence_on_the_same_line(self):
        self.assertEqual(clean_sql("```sql\nSELECT 1```"), "SELECT 1")
        self.assertEqual(clean_sql("```sql\nSELECT 1;```"), "SELECT 1")
        self.assertEqual(clean_sql("```mysql\nSELECT 1```"), "SELECT 1")
        self.assertEqual(
            clean_sql("```sql\nSELECT '```' AS ticks```"),
            "SELECT '```' AS ticks",
        )
        self.assertEqual(
            clean_sql("```sql\nSELECT 1```\n\n```sql\nSELECT 2```"),
            "SELECT 1",
        )
        self.assertEqual(
            clean_sql("```sql\nSELECT 1\n``` (first)\n\n```sql\nSELECT 2\n``` (second)"),
            "SELECT 1",
        )
        self.assertEqual(
            clean_sql("```sql SELECT `a```b` FROM t```"),
            "SELECT `a```b` FROM t",
        )

    def test_clean_sql_removes_fences_from_a_one_line_query(self):
        cases = (
            ("```SELECT 1```", "SELECT 1"),
            ("```SELECT 1;```", "SELECT 1"),
            ("```sql SELECT 1```", "SELECT 1"),
            ("```SQL SELECT 1;```", "SELECT 1"),
            ("``` SELECT 1 ```", "SELECT 1"),
            ("```sqlite3\tSELECT 1```", "SELECT 1"),
            ("```mysql SELECT 1;```", "SELECT 1"),
            ("```postgresql SELECT 1```", "SELECT 1"),
            ("```with x as (select 1) select * from x```",
             "with x as (select 1) select * from x"),
            ("```SELECT `Name` FROM Artist```",
             "SELECT `Name` FROM Artist"),
        )
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(clean_sql(text), expected)

        for label in ("", "sql ", "mysql "):
            query = "SELECT '```' AS ticks"
            with self.subTest(label=label):
                self.assertEqual(clean_sql("```" + label + query + ";```"), query)

        self.assertEqual(
            clean_sql("Query: ```SELECT 1```."),
            "SELECT 1",
        )
        self.assertEqual(
            clean_sql("```SELECT 1``` and ```SELECT 2```"),
            "SELECT 1",
        )


class RunSqlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.before = db_hash()

    @classmethod
    def tearDownClass(cls):
        if db_hash() != cls.before:
            raise AssertionError("chinook.db was modified by the tests")

    def test_select_returns_rows(self):
        df = run_sql("SELECT Name FROM Artist ORDER BY ArtistId LIMIT 3")
        self.assertEqual(list(df.columns), ["Name"])
        self.assertEqual(len(df), 3)

    def test_missing_or_directory_db_path_raises_file_not_found(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                run_sql("SELECT 1", db_path=tmp)
            with self.assertRaises(FileNotFoundError):
                run_sql("SELECT 1", db_path=Path(tmp) / "missing.db")

    def test_join_and_aggregate(self):
        df = run_sql(
            "SELECT ar.Name AS artist, COUNT(t.TrackId) AS tracks "
            "FROM Artist ar JOIN Album al ON al.ArtistId = ar.ArtistId "
            "JOIN Track t ON t.AlbumId = al.AlbumId "
            "GROUP BY ar.Name ORDER BY tracks DESC LIMIT 5"
        )
        self.assertEqual(len(df), 5)
        self.assertTrue(df["tracks"].is_monotonic_decreasing)

    def test_recursive_cte(self):
        df = run_sql(
            "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 5) "
            "SELECT * FROM c"
        )
        self.assertEqual(len(df), 5)

    def test_cte_that_writes_is_blocked_by_sqlite(self):
        # Starts with WITH, so it passes validation; the SQLite authorizer stops it.
        with self.assertRaises(Exception) as ctx:
            run_sql("WITH x AS (SELECT 1) DELETE FROM Artist")
        self.assertIn("not authorized", str(ctx.exception))

    def test_load_extension_is_blocked(self):
        with self.assertRaises(Exception) as ctx:
            run_sql("SELECT load_extension('evil')")
        self.assertIn("not authorized", str(ctx.exception))

    def test_attach_via_select_is_blocked(self):
        conn = connect_read_only()
        try:
            with self.assertRaises(sqlite3.DatabaseError):
                conn.execute("ATTACH ':memory:' AS m")
        finally:
            conn.close()

    def test_connection_cannot_write(self):
        conn = connect_read_only()
        try:
            with self.assertRaises(sqlite3.DatabaseError):
                conn.execute("DELETE FROM Artist")
        finally:
            conn.close()

    def test_bad_column_raises_database_error(self):
        with self.assertRaises(Exception):
            run_sql("SELECT NoSuchColumn FROM Artist")

    def test_run_sql_accepts_custom_db_path(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            custom_db = Path(tmp) / "custom.db"
            conn = sqlite3.connect(custom_db)
            try:
                conn.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT)")
                conn.execute("INSERT INTO notes (body) VALUES ('hello')")
                conn.commit()
            finally:
                conn.close()
            df = run_sql("SELECT body FROM notes", db_path=custom_db)
            self.assertEqual(df["body"].tolist(), ["hello"])

    def test_connect_read_only_resolves_db_path_at_call_time(self):
        import tempfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            later_db = Path(tmp) / "later.db"
            conn = sqlite3.connect(later_db)
            try:
                conn.execute("CREATE TABLE marker (name TEXT)")
                conn.execute("INSERT INTO marker (name) VALUES ('opened-later-db')")
                conn.commit()
            finally:
                conn.close()

            # DB_PATH is changed after sql_agent was imported.
            with mock.patch.object(sql_agent, "DB_PATH", later_db):
                conn = connect_read_only()
                try:
                    rows = conn.execute("SELECT name FROM marker").fetchall()
                finally:
                    conn.close()
            self.assertEqual([row[0] for row in rows], ["opened-later-db"])

            # An explicit db_path argument still wins over the module DB_PATH.
            with mock.patch.object(sql_agent, "DB_PATH", Path(tmp) / "missing.db"):
                conn = connect_read_only(later_db)
                try:
                    rows = conn.execute("SELECT name FROM marker").fetchall()
                finally:
                    conn.close()
            self.assertEqual([row[0] for row in rows], ["opened-later-db"])


class GenerateSqlTests(unittest.TestCase):
    def test_generate_sql_cleans_model_output(self):
        class FakeChain:
            def invoke(self, inputs):
                self.inputs = inputs
                return SimpleNamespace(content="```sql\nSELECT COUNT(*) FROM Track;\n```")

        chain = FakeChain()
        sql = generate_sql("How many tracks?", "Track(TrackId INTEGER)", chain)
        self.assertEqual(sql, "SELECT COUNT(*) FROM Track")
        self.assertEqual(chain.inputs["question"], "How many tracks?")


class ImportTests(unittest.TestCase):
    def test_module_imports_without_api_key(self):
        env = {k: v for k, v in os.environ.items() if k != "GROQ_API_KEY"}
        result = subprocess.run(
            [sys.executable, "-c", "import sql_agent; print('ok')"],
            cwd=ROOT, env=env, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ok", result.stdout)

    def test_main_exits_cleanly_without_api_key(self):
        env = {k: v for k, v in os.environ.items() if k != "GROQ_API_KEY"}
        # Run from a temp cwd? No: load_dotenv reads ROOT/.env if present.
        if (ROOT / ".env").exists():
            self.skipTest(".env present locally")
        result = subprocess.run(
            [sys.executable, str(ROOT / "sql_agent.py")],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("GROQ_API_KEY not found", result.stdout)


if __name__ == "__main__":
    unittest.main()
