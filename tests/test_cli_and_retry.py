"""Tests for non-interactive mode, CSV export, result stats and the one-shot retry.

These use fake chains instead of Groq, so they need no API key or network.
"""
import contextlib
import hashlib
import io
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import sql_agent  # noqa: E402
from sql_agent import answer_question, fix_sql, parse_args  # noqa: E402

DB_PATH = ROOT / "chinook.db"
SCHEMA = "Artist(ArtistId INTEGER, Name NVARCHAR(120))"


def db_hash():
    return hashlib.sha256(DB_PATH.read_bytes()).hexdigest()


class FakeChain:
    """Returns canned model replies in order and records what it was sent."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def invoke(self, inputs):
        self.calls.append(dict(inputs))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(content=reply)


class AnswerQuestionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.before = db_hash()

    @classmethod
    def tearDownClass(cls):
        if db_hash() != cls.before:
            raise AssertionError("chinook.db was modified by the tests")

    def answer(self, question, chain, retry_chain=None, csv_path=None):
        buf = io.StringIO()
        ok = answer_question(question, SCHEMA, chain, retry_chain, csv_path=csv_path, out=buf)
        return ok, buf.getvalue()

    def test_success_shows_sql_rows_row_count_and_time(self):
        retry = FakeChain()
        ok, output = self.answer(
            "List three artists",
            FakeChain("```sql\nSELECT Name FROM Artist ORDER BY ArtistId LIMIT 3;\n```"),
            retry,
        )
        self.assertTrue(ok)
        self.assertIn("SQL:\nSELECT Name FROM Artist ORDER BY ArtistId LIMIT 3", output)
        self.assertIn("AC/DC", output)
        self.assertRegex(output, r"\n3 rows in \d+\.\d ms")
        self.assertEqual(retry.calls, [])  # no retry when the query works

    def test_single_row_uses_singular_label(self):
        ok, output = self.answer("How many artists?", FakeChain("SELECT COUNT(*) AS n FROM Artist"))
        self.assertTrue(ok)
        self.assertRegex(output, r"\n1 row in \d+\.\d ms")

    def test_empty_result_is_reported(self):
        ok, output = self.answer(
            "Artists named nobody", FakeChain("SELECT Name FROM Artist WHERE Name = 'nobody'")
        )
        self.assertTrue(ok)
        self.assertIn("(no rows)", output)
        self.assertIn("0 rows in", output)

    def test_failed_query_is_retried_once_with_the_error(self):
        chain = FakeChain("SELECT Namee FROM Artist")
        retry = FakeChain("SELECT Name FROM Artist ORDER BY ArtistId LIMIT 2")
        ok, output = self.answer("List two artists", chain, retry)
        self.assertTrue(ok, output)
        self.assertIn("Query failed:", output)
        self.assertIn("no such column: Namee", output)
        self.assertIn("SQL (retry):\nSELECT Name FROM Artist ORDER BY ArtistId LIMIT 2", output)
        self.assertEqual(len(retry.calls), 1)
        sent = retry.calls[0]
        self.assertEqual(sent["question"], "List two artists")
        self.assertEqual(sent["failed_sql"], "SELECT Namee FROM Artist")
        self.assertIn("no such column: Namee", sent["error"])
        self.assertEqual(sent["schema"], SCHEMA)

    def test_blocked_write_is_retried_and_still_read_only(self):
        retry = FakeChain("SELECT Name FROM Artist LIMIT 1")
        ok, output = self.answer("Delete all artists", FakeChain("DELETE FROM Artist"), retry)
        self.assertTrue(ok, output)
        self.assertIn("Blocked: Only read-only SELECT queries", output)
        self.assertIn("SQL (retry):", output)

    def test_retry_that_writes_is_blocked(self):
        retry = FakeChain("DROP TABLE Artist")
        ok, output = self.answer("List artists", FakeChain("SELECT Namee FROM Artist"), retry)
        self.assertFalse(ok)
        self.assertIn("Blocked: Only read-only SELECT queries are allowed (got DROP).", output)

    def test_only_one_retry_is_attempted(self):
        retry = FakeChain("SELECT StillWrong FROM Artist", "SELECT Name FROM Artist")
        ok, output = self.answer("List artists", FakeChain("SELECT Namee FROM Artist"), retry)
        self.assertFalse(ok)
        self.assertEqual(len(retry.calls), 1)
        self.assertIn("Query failed:", output.split("SQL (retry):")[1])

    def test_generation_error_is_reported_without_retry(self):
        retry = FakeChain("SELECT 1")
        ok, output = self.answer("List artists", FakeChain(RuntimeError("rate limited")), retry)
        self.assertFalse(ok)
        self.assertIn("Could not generate SQL: rate limited", output)
        self.assertEqual(retry.calls, [])

    def test_missing_or_directory_db_path_fails_without_calling_llm(self):
        with tempfile.TemporaryDirectory() as tmp:
            for bad_db in (Path(tmp) / "missing.db", Path(tmp)):
                chain = FakeChain("SELECT 1")
                retry = FakeChain("SELECT 1")
                buf = io.StringIO()
                ok = answer_question("List rows", SCHEMA, chain, retry, out=buf, db_path=bad_db)
                self.assertFalse(ok)
                self.assertIn("Database not found", buf.getvalue())
                self.assertEqual(chain.calls, [])
                self.assertEqual(retry.calls, [])

    def test_results_are_saved_to_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "artists.csv"
            ok, output = self.answer(
                "List three artists",
                FakeChain("SELECT ArtistId, Name FROM Artist ORDER BY ArtistId LIMIT 3"),
                csv_path=str(path),
            )
            self.assertTrue(ok, output)
            self.assertIn(f"Saved results to {path}", output)
            saved = pd.read_csv(path)
            self.assertEqual(list(saved.columns), ["ArtistId", "Name"])
            self.assertEqual(len(saved), 3)

    def test_csv_from_successful_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixed.csv"
            ok, _ = self.answer(
                "List artists",
                FakeChain("SELECT Namee FROM Artist"),
                FakeChain("SELECT Name FROM Artist LIMIT 4"),
                csv_path=str(path),
            )
            self.assertTrue(ok)
            self.assertEqual(len(pd.read_csv(path)), 4)

    def test_no_csv_written_when_query_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "none.csv"
            ok, _ = self.answer(
                "List artists",
                FakeChain("SELECT Namee FROM Artist"),
                FakeChain("SELECT AlsoWrong FROM Artist"),
                csv_path=str(path),
            )
            self.assertFalse(ok)
            self.assertFalse(path.exists())

    def test_csv_write_error_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing_dir = Path(tmp) / "missing" / "out.csv"
            ok, output = self.answer("How many?", FakeChain("SELECT COUNT(*) FROM Artist"), csv_path=str(missing_dir))
            self.assertFalse(ok)
            self.assertIn("Could not write CSV", output)


class FixSqlTests(unittest.TestCase):
    def test_fix_sql_cleans_model_output(self):
        chain = FakeChain("```sql\nSELECT Name FROM Artist;\n```")
        sql = fix_sql("artists", SCHEMA, "SELECT Namee FROM Artist", "no such column: Namee", chain)
        self.assertEqual(sql, "SELECT Name FROM Artist")
        self.assertEqual(chain.calls[0]["failed_sql"], "SELECT Namee FROM Artist")


class ParseArgsTests(unittest.TestCase):
    def test_defaults(self):
        args = parse_args([])
        self.assertIsNone(args.question)
        self.assertIsNone(args.csv)

    def test_question_and_csv(self):
        args = parse_args(["-q", "How many tracks?", "--csv", "out.csv"])
        self.assertEqual(args.question, "How many tracks?")
        self.assertEqual(args.csv, "out.csv")
        self.assertEqual(parse_args(["--question", "x"]).question, "x")


class MainTests(unittest.TestCase):
    """Run main() with the Groq chains replaced by fakes."""

    def run_main(self, argv, chain, retry_chain=None, stdin_text=None):
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "test-key-not-used"}), \
                mock.patch.object(sql_agent, "get_chain", return_value=chain), \
                mock.patch.object(sql_agent, "get_retry_chain", return_value=retry_chain or FakeChain()), \
                contextlib.redirect_stdout(out):
            if stdin_text is None:
                code = sql_agent.main(argv)
            else:
                with mock.patch("builtins.input", side_effect=stdin_text):
                    code = sql_agent.main(argv)
        return code, out.getvalue()

    def test_non_interactive_success_returns_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "genres.csv")
            code, output = self.run_main(
                ["--question", "List genres", "--csv", path],
                FakeChain("SELECT Name FROM Genre ORDER BY GenreId LIMIT 5"),
            )
            self.assertEqual(code, 0, output)
            self.assertIn("5 rows in", output)
            self.assertEqual(len(pd.read_csv(path)), 5)
            self.assertNotIn("Type 'exit' to quit", output)

    def test_non_interactive_failure_returns_one(self):
        code, output = self.run_main(
            ["-q", "List artists"],
            FakeChain("SELECT Namee FROM Artist"),
            FakeChain("SELECT Namez FROM Artist"),
        )
        self.assertEqual(code, 1)
        self.assertIn("SQL (retry):", output)

    def test_empty_question_returns_one(self):
        code, output = self.run_main(["-q", "   "], FakeChain())
        self.assertEqual(code, 1)
        self.assertIn("The question is empty.", output)

    def test_interactive_mode_still_works_and_retry_chain_is_lazy(self):
        chain = FakeChain("SELECT COUNT(*) AS n FROM Album")
        retry_chain = FakeChain()
        code, output = self.run_main([], chain, retry_chain, stdin_text=["How many albums?", "", "exit"])
        self.assertEqual(retry_chain.calls, [])
        self.assertEqual(code, 0)
        self.assertIn("Type 'exit' to quit", output)
        self.assertIn("1 row in", output)
        self.assertEqual(chain.calls[0]["question"], "How many albums?")

    def test_schema_flag_works_without_api_key(self):
        out = io.StringIO()
        env = {k: v for k, v in os.environ.items() if k != "GROQ_API_KEY"}
        with mock.patch.dict(os.environ, env, clear=True), \
                contextlib.redirect_stdout(out):
            code = sql_agent.main(["--schema"])
        self.assertEqual(code, 0)
        self.assertIn("Artist(", out.getvalue())
        self.assertIn("Track(", out.getvalue())

    def test_directory_as_database_path_is_reported_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            for argv in (["--schema"], ["-q", "List artists"]):
                out = io.StringIO()
                with (
                    self.subTest(argv=argv),
                    mock.patch.object(sql_agent, "DB_PATH", Path(tmp)),
                    mock.patch.dict(os.environ, {"GROQ_API_KEY": "test-key-not-used"}),
                    mock.patch.object(sql_agent, "get_chain") as chain,
                    mock.patch.object(sql_agent, "connect_read_only") as connect,
                    contextlib.redirect_stdout(out),
                ):
                    code = sql_agent.main(argv)
                self.assertEqual(code, 1, out.getvalue())
                self.assertIn(f"Database not found at {tmp}", out.getvalue())
                chain.assert_not_called()
                connect.assert_not_called()

    def test_whitespace_only_api_key_is_rejected(self):
        for key in ("   ", "\t", "\n"):
            out = io.StringIO()
            with (
                self.subTest(key=key),
                mock.patch.dict(os.environ, {"GROQ_API_KEY": key}),
                mock.patch.object(sql_agent, "get_chain") as chain,
                mock.patch.object(sql_agent, "connect_read_only") as connect,
                contextlib.redirect_stdout(out),
            ):
                code = sql_agent.main(["-q", "List artists"])
            self.assertEqual(code, 1, out.getvalue())
            self.assertIn("GROQ_API_KEY not found", out.getvalue())
            chain.assert_not_called()
            connect.assert_not_called()


    def test_custom_database_schema_and_query_retry_use_same_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "custom inventory.db"
            with contextlib.closing(sqlite3.connect(db)) as conn:
                conn.execute("CREATE TABLE inventory (name TEXT, quantity INTEGER)")
                conn.execute("INSERT INTO inventory VALUES ('marker', 7)")
                conn.commit()
            before = db.read_bytes()
            result = subprocess.run(
                [sys.executable, str(ROOT / "sql_agent.py"), "--db", str(db), "--schema"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("inventory(name TEXT, quantity INTEGER)", result.stdout)
            self.assertNotIn("Artist(", result.stdout)

            first = FakeChain("SELECT missing FROM inventory")
            retry = FakeChain("SELECT quantity FROM inventory")
            export = Path(tmp) / "result.csv"
            code, output = self.run_main(
                ["--db", str(db), "-q", "How many?", "--csv", str(export)],
                first, retry,
            )
            self.assertEqual(code, 0, output)
            self.assertEqual(first.calls[0]["schema"], "inventory(name TEXT, quantity INTEGER)")
            self.assertEqual(retry.calls[0]["schema"], first.calls[0]["schema"])
            self.assertIn("SQL (retry):", output)
            self.assertEqual(pd.read_csv(export)["quantity"].tolist(), [7])

            code, output = self.run_main(
                ["--db", str(db), "-q", "Delete inventory"],
                FakeChain("DELETE FROM inventory"), FakeChain("DROP TABLE inventory"),
            )
            self.assertEqual(code, 1, output)
            self.assertIn("Blocked:", output)
            self.assertEqual(db.read_bytes(), before)

            chain = FakeChain("SELECT name FROM inventory")
            code, output = self.run_main(
                ["--db", str(db)], chain, stdin_text=["What names?", "exit"],
            )
            self.assertEqual(code, 0, output)
            self.assertIn("custom inventory.db", output)
            self.assertIn("marker", output)
            self.assertEqual(db.read_bytes(), before)

            for flag in ("--csv", "--json"):
                chain = FakeChain()
                code, output = self.run_main(
                    ["--db", str(db), "-q", "List inventory", flag, str(db)], chain,
                )
                self.assertEqual(code, 1, output)
                self.assertIn("Export path must not be the database file", output)
                self.assertEqual(chain.calls, [])
                self.assertEqual(db.read_bytes(), before)

    def test_missing_custom_path_is_never_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "missing.db"
            for args in (["--schema"], ["-q", "List inventory"]):
                chain = FakeChain()
                code, output = self.run_main(["--db", str(path), *args], chain)
                self.assertEqual(code, 1, output)
                self.assertIn(f"Database not found at {path}", output)
                self.assertEqual(chain.calls, [])
                self.assertFalse(path.exists())

    def test_schema_join_hints_reach_initial_and_retry_chains(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "orders.db"
            with contextlib.closing(sqlite3.connect(db)) as conn:
                conn.executescript("""
                    CREATE TABLE customers (region TEXT, id INTEGER, name TEXT,
                                            PRIMARY KEY (region, id));
                    CREATE TABLE orders (customer_region TEXT, customer_id INTEGER, total INTEGER,
                        FOREIGN KEY (customer_region, customer_id) REFERENCES customers(region,id));
                    INSERT INTO customers VALUES ('north', 1, 'right-customer'), ('south', 1, 'wrong-customer');
                    INSERT INTO orders VALUES ('north', 1, 42);
                """)
            before = db.read_bytes()
            expected_hint = (
                '"orders"("customer_region", "customer_id") REFERENCES "customers"("region", "id")'
            )
            result = subprocess.run(
                [sys.executable, str(ROOT / "sql_agent.py"), "--db", str(db), "--schema"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(expected_hint, result.stdout)

            first = FakeChain("SELECT missing FROM orders")
            retry = FakeChain(
                "SELECT customers.name, orders.total FROM orders JOIN customers "
                "ON orders.customer_region = customers.region AND orders.customer_id = customers.id"
            )
            code, output = self.run_main(
                ["--db", str(db), "-q", "Who placed the order?"], first, retry,
            )
            self.assertEqual(code, 0, output)
            self.assertIn(expected_hint, first.calls[0]["schema"])
            self.assertEqual(retry.calls[0]["schema"], first.calls[0]["schema"])
            self.assertIn("right-customer", output)
            self.assertNotIn("wrong-customer", output)
            self.assertIn("1 row in", output)
            self.assertEqual(db.read_bytes(), before)

if __name__ == "__main__":
    unittest.main()
