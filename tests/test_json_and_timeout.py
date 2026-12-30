"""Tests for JSON export and the query timeout.

These use fake chains and the bundled chinook.db, so they need no API key or network.
"""
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import sql_agent  # noqa: E402
from sql_agent import QueryTimeoutError, answer_question, parse_args, positive_seconds, run_sql  # noqa: E402

DB_PATH = ROOT / "chinook.db"
SCHEMA = "Artist(ArtistId INTEGER, Name NVARCHAR(120))"

# A read-only query that keeps SQLite busy for a long time.
SLOW_SQL = (
    "WITH RECURSIVE counter(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM counter WHERE n < 500000000) "
    "SELECT COUNT(*) AS total FROM counter"
)


def db_hash():
    return hashlib.sha256(DB_PATH.read_bytes()).hexdigest()


class FakeChain:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def invoke(self, inputs):
        self.calls.append(dict(inputs))
        return SimpleNamespace(content=self.replies.pop(0))


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.before = db_hash()

    @classmethod
    def tearDownClass(cls):
        if db_hash() != cls.before:
            raise AssertionError("chinook.db was modified by the tests")

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def path(self, name):
        return str(Path(self.tmp.name) / name)

    def answer(self, chain, retry_chain=None, **kwargs):
        buf = io.StringIO()
        ok = answer_question("question", SCHEMA, chain, retry_chain, out=buf, **kwargs)
        return ok, buf.getvalue()


class JsonExportTests(Base):
    def test_results_are_saved_as_json_records(self):
        target = self.path("artists.json")
        ok, output = self.answer(
            FakeChain("SELECT Name FROM Artist ORDER BY ArtistId LIMIT 2"), json_path=target)
        self.assertTrue(ok, output)
        data = json.loads(Path(target).read_text(encoding="utf-8"))
        self.assertEqual(len(data), 2)
        self.assertEqual(list(data[0]), ["Name"])
        self.assertIn(f"Saved results to {target}", output)

    def test_empty_result_writes_empty_json_list(self):
        target = self.path("none.json")
        ok, output = self.answer(FakeChain("SELECT Name FROM Artist WHERE 0"), json_path=target)
        self.assertTrue(ok, output)
        self.assertEqual(json.loads(Path(target).read_text(encoding="utf-8")), [])

    def test_csv_and_json_can_be_written_together(self):
        csv_target, json_target = self.path("a.csv"), self.path("a.json")
        ok, output = self.answer(
            FakeChain("SELECT Name FROM Artist LIMIT 3"), csv_path=csv_target, json_path=json_target)
        self.assertTrue(ok, output)
        self.assertTrue(Path(csv_target).exists())
        self.assertEqual(len(json.loads(Path(json_target).read_text(encoding="utf-8"))), 3)

    def test_no_json_written_when_query_fails(self):
        target = self.path("fail.json")
        ok, output = self.answer(FakeChain("SELECT nope FROM Artist"), FakeChain("SELECT nope FROM Artist"),
                                 json_path=target)
        self.assertFalse(ok)
        self.assertFalse(Path(target).exists())

    def test_json_write_error_is_reported(self):
        target = self.path("missing-folder/out.json")
        ok, output = self.answer(FakeChain("SELECT Name FROM Artist LIMIT 1"), json_path=target)
        self.assertFalse(ok)
        self.assertIn("Could not write JSON", output)

    def test_non_ascii_names_stay_readable(self):
        target = self.path("accents.json")
        ok, output = self.answer(FakeChain("SELECT 'Beyoncé' AS name"), json_path=target)
        self.assertTrue(ok, output)
        self.assertIn("Beyoncé", Path(target).read_text(encoding="utf-8"))

    def test_blob_columns_are_exported_as_hex_strings(self):
        target = self.path("blob.json")
        ok, output = self.answer(FakeChain("SELECT X'deadbeef' AS b"), json_path=target)
        self.assertTrue(ok, output)
        self.assertEqual(json.loads(Path(target).read_text(encoding="utf-8")), [{"b": "0xdeadbeef"}])

    def test_duplicate_join_columns_are_disambiguated_for_json(self):
        target = self.path("dup.json")
        sql = "SELECT Artist.ArtistId, Album.ArtistId FROM Artist JOIN Album ON Artist.ArtistId = Album.ArtistId LIMIT 2"
        ok, output = self.answer(FakeChain(sql), json_path=target)
        self.assertTrue(ok, output)
        data = json.loads(Path(target).read_text(encoding="utf-8"))
        self.assertEqual(len(data), 2)
        self.assertEqual(list(data[0].keys()), ["ArtistId", "ArtistId_2"])

    def test_duplicate_join_columns_avoid_existing_suffix_collision(self):
        target = self.path("dup_collision.json")
        sql = "SELECT 1 AS a, 2 AS a, 3 AS a_2"
        ok, output = self.answer(FakeChain(sql), json_path=target)
        self.assertTrue(ok, output)
        data = json.loads(Path(target).read_text(encoding="utf-8"))
        self.assertEqual(data, [{"a": 1, "a_2": 2, "a_2_2": 3}])


class TimeoutTests(Base):
    def test_slow_query_is_stopped(self):
        start = time.monotonic()
        with self.assertRaises(QueryTimeoutError):
            run_sql(SLOW_SQL, timeout=0.2)
        self.assertLess(time.monotonic() - start, 5)

    def test_fast_query_with_timeout_still_returns_rows(self):
        df = run_sql("SELECT COUNT(*) AS n FROM Artist", timeout=10)
        self.assertEqual(int(df["n"].iloc[0]), 275)

    def test_without_timeout_behaviour_is_unchanged(self):
        df = run_sql("SELECT Name FROM Artist LIMIT 5")
        self.assertEqual(len(df), 5)

    def test_timeout_is_reported_and_not_retried(self):
        retry = FakeChain("SELECT 1")
        ok, output = self.answer(FakeChain(SLOW_SQL), retry, timeout=0.2)
        self.assertFalse(ok)
        self.assertIn("Timed out:", output)
        self.assertEqual(retry.calls, [])

    def test_timeout_still_blocks_writes(self):
        with self.assertRaises(sql_agent.UnsafeQueryError):
            run_sql("DELETE FROM Artist", timeout=5)

    def test_timeout_on_retry_is_reported(self):
        ok, output = self.answer(FakeChain("SELECT nope FROM Artist"), FakeChain(SLOW_SQL), timeout=0.2)
        self.assertFalse(ok)
        self.assertIn("Timed out:", output)

    def test_invalid_timeout_fails_without_calling_chains(self):
        for bad in (0, -1, float("nan"), True, "5", 1 + 2j):
            with self.subTest(timeout=bad):
                chain = FakeChain("SELECT 1")
                retry = FakeChain("SELECT 1")
                ok, output = self.answer(chain, retry, timeout=bad)
                self.assertFalse(ok)
                self.assertIn("Invalid timeout:", output)
                self.assertEqual(chain.calls, [])
                self.assertEqual(retry.calls, [])
                with self.assertRaises(ValueError):
                    run_sql("SELECT 1", timeout=bad)


class ArgumentTests(unittest.TestCase):
    def test_new_options_default_to_none(self):
        args = parse_args([])
        self.assertIsNone(args.json)
        self.assertIsNone(args.timeout)

    def test_json_and_timeout_are_parsed(self):
        args = parse_args(["--json", "out.json", "--timeout", "2.5"])
        self.assertEqual(args.json, "out.json")
        self.assertEqual(args.timeout, 2.5)

    def test_invalid_timeouts_are_rejected(self):
        for value in ("0", "-1", "abc", "inf", "nan"):
            with self.subTest(value=value), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_args(["--timeout", value])
        self.assertEqual(positive_seconds("3"), 3.0)


class MainTests(Base):
    def run_main(self, argv, chain, stdin_text=None):
        stdout = io.StringIO()
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "test-key-not-used"}), \
                mock.patch.object(sql_agent, "get_chain", return_value=chain), \
                mock.patch.object(sql_agent, "get_retry_chain", return_value=FakeChain()), \
                contextlib.redirect_stdout(stdout):
            if stdin_text is None:
                code = sql_agent.main(argv)
            else:
                with mock.patch("builtins.input", side_effect=stdin_text):
                    code = sql_agent.main(argv)
        return code, stdout.getvalue()

    def test_non_interactive_json_export(self):
        target = self.path("cli.json")
        code, output = self.run_main(
            ["-q", "List artists", "--json", target], FakeChain("SELECT Name FROM Artist LIMIT 4"))
        self.assertEqual(code, 0, output)
        self.assertEqual(len(json.loads(Path(target).read_text(encoding="utf-8"))), 4)

    def test_non_interactive_timeout_returns_one(self):
        code, output = self.run_main(["-q", "Slow", "--timeout", "0.2"], FakeChain(SLOW_SQL))
        self.assertEqual(code, 1)
        self.assertIn("Timed out:", output)

    def test_interactive_json_export(self):
        target = self.path("interactive.json")
        code, output = self.run_main(
            ["--json", target], FakeChain("SELECT Name FROM Artist LIMIT 2"),
            stdin_text=["List artists", "exit"])
        self.assertEqual(code, 0, output)
        self.assertEqual(len(json.loads(Path(target).read_text(encoding="utf-8"))), 2)


if __name__ == "__main__":
    unittest.main()
