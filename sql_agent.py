import argparse
import math
import numbers
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
import pandas as pd
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

from explore import DB_PATH, get_schema

load_dotenv()

SYSTEM_PROMPT = """You are an expert SQLite analyst.
Write ONE SQLite query that answers the user's question using ONLY this schema:

{schema}

Rules:
- Use only tables and columns that exist in the schema.
- Return only the SQL, no explanation.
- Add LIMIT 50 unless the question asks for a specific number of rows."""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{question}"),
])

# Used once when a generated query fails: the model gets its SQL and the error
# back and is asked for a corrected query.
RETRY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{question}"),
    ("ai", "{failed_sql}"),
    ("human",
     "That query failed with this error:\n{error}\n\n"
     "Write a corrected SQLite query that answers the question above. "
     "Return only the SQL, no explanation."),
])

MODEL_NAME = "openai/gpt-oss-20b"

# SQLite actions a read-only query is allowed to perform. Everything else
# (INSERT, UPDATE, DELETE, CREATE, DROP, ALTER, ATTACH, PRAGMA, ...) is denied.
_READ_ONLY_ACTIONS = frozenset({
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
})
_BLOCKED_FUNCTIONS = frozenset({"load_extension"})

# Matches '-- line comments', '/* block comments */', and quoted strings or
# identifiers so a ';' inside them is not mistaken for a statement separator.
_SQL_TOKEN_RE = re.compile(
    r"--[^\n]*"
    r"|/\*.*?\*/"
    r"|'(?:[^']|'')*'"
    r'|"(?:[^"]|"")*"'
    r"|\[[^\]]*\]"
    r"|`(?:[^`]|``)*`"
    r"|.",
    re.DOTALL,
)


class UnsafeQueryError(ValueError):
    """Raised when generated SQL is not a single read-only SELECT statement."""


def get_chain():
    """Build the LLM chain on first use so importing this module needs no API key."""
    llm = ChatGroq(model=MODEL_NAME, temperature=0)
    return prompt | llm


_ONE_LINE_OPENING_RE = re.compile(
    r"```(?:"
    r"(?:sqlite3?|sql|mysql|mariadb|postgres(?:ql)?)[ \t]+"
    r"|(?!(?:select|with)\b)[A-Za-z][A-Za-z0-9_-]*[ \t]+"
    r"(?=(?:select|with|values|explain|insert|update|delete|drop|create|alter)\b"
    r"|\(|--|/\*)"
    r")?",
    re.IGNORECASE,
)
_ONE_LINE_TOKEN_RE = re.compile(
    r"""```|'(?:[^']|'')*'|"(?:[^"]|"")*"|`(?:[^`]|``)*`|\[[^\]]*\]|/\*.*?\*/"""
)
_MULTI_LINE_TOKEN_RE = re.compile(
    r"""```|'(?:[^']|'')*'|"(?:[^"]|"")*"|`(?:[^`]|``)*`|\[[^\]]*\]|/\*.*?\*/|--[^\r\n]*"""
)


def _extract_one_line_sql(text):
    """Extract SQL when both fences are on the same line as the query."""
    opening = _ONE_LINE_OPENING_RE.search(text)
    if not opening:
        return None
    start = opening.end()
    line = re.split(r"[\r\n]", text[start:], maxsplit=1)[0]
    for token in _ONE_LINE_TOKEN_RE.finditer(line):
        if token.group() == "```":
            body = line[:token.start()]
            return body if body.strip() else None
    return None


def _extract_multi_line_sql(text):
    """Extract SQL from the first multi-line fenced block without crossing blocks."""
    opening = re.search(r"```[A-Za-z0-9_-]*[ \t]*\r?\n", text)
    if not opening:
        return None
    rest = text[opening.end():]
    for token in _MULTI_LINE_TOKEN_RE.finditer(rest):
        if token.group() == "```":
            body = rest[:token.start()]
            return body if body.strip() else None
    return None


def clean_sql(text):
    if not isinstance(text, str):
        return ""
    match = re.search(
        r"```[A-Za-z0-9_-]*[ \t]*\r?\n(.*?)\r?\n[ \t]*```(?=\s*(?:\r?\n|\Z))",
        text,
        re.DOTALL,
    )
    if not match:
        multi_line = _extract_multi_line_sql(text)
        if multi_line is not None:
            return multi_line.strip().rstrip(";")
    if not match:
        one_line = _extract_one_line_sql(text)
        if one_line is not None:
            return one_line.strip().rstrip(";")
    if not match:
        match = re.search(r"```(?:sqlite3?|sql)?[ \t]+(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if match:
        text = match.group(1)
    return text.strip().rstrip(";")


def _split_statements(sql):
    """Split SQL on semicolons that are outside comments and quoted text."""
    statements, current = [], []
    for token in _SQL_TOKEN_RE.findall(sql):
        if token.startswith("--") or token.startswith("/*"):
            current.append(" ")
        elif token == ";":
            statements.append("".join(current))
            current = []
        else:
            current.append(token)
    statements.append("".join(current))
    return [s.strip() for s in statements if s.strip()]


def validate_read_only(sql):
    """Return the SQL if it is a single SELECT (or WITH ... SELECT) statement.

    Raise UnsafeQueryError otherwise. This is a first line of defense that
    gives a clear error; run_sql() also enforces read-only access in SQLite.
    """
    if not isinstance(sql, str):
        raise UnsafeQueryError("The model did not return a SQL query.")
    statements = _split_statements(sql)
    if not statements:
        raise UnsafeQueryError("The model did not return a SQL query.")
    if len(statements) > 1:
        raise UnsafeQueryError("Only one SQL statement is allowed per question.")

    statement = statements[0]
    first_word = re.match(r"[A-Za-z_][A-Za-z0-9_]*", statement)
    keyword = first_word.group(0).upper() if first_word else ""
    if keyword not in ("SELECT", "WITH"):
        raise UnsafeQueryError(
            f"Only read-only SELECT queries are allowed (got {keyword or 'unknown'})."
        )
    return statement


def _read_only_authorizer(action, arg1, arg2, db_name, trigger_name):
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in _BLOCKED_FUNCTIONS:
        return sqlite3.SQLITE_DENY
    if action in _READ_ONLY_ACTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def connect_read_only(db_path=None, enforce_select_only=True):
    """Open the database read-only and block every non-read SQLite action.

    Pass enforce_select_only=False only for trusted, internal queries such as
    reading the schema with PRAGMA table_info; the file is still opened
    read-only.
    """
    target = DB_PATH if db_path is None else db_path
    path = Path(target)
    if not path.is_file():
        raise FileNotFoundError(f"Database not found at {path}")
    uri = path.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    if not enforce_select_only:
        return conn
    conn.set_authorizer(_read_only_authorizer)
    return conn


def generate_sql(question, schema, chain=None):
    chain = chain or get_chain()
    response = chain.invoke({"schema": schema, "question": question})
    return clean_sql(response.content)


class QueryTimeoutError(RuntimeError):
    """Raised when a query runs longer than the allowed time."""


# How often SQLite calls the progress handler while a query runs (in VM instructions).
_PROGRESS_STEPS = 1000


def _validate_timeout(timeout):
    if timeout is None:
        return
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, numbers.Real)
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError("timeout must be a positive finite number of seconds.")


def run_sql(sql, timeout=None, db_path=None):
    """Run a read-only query and return the rows as a DataFrame.

    If timeout is a number of seconds, SQLite stops the query once it has run
    longer than that and QueryTimeoutError is raised. timeout=None means no limit.
    """
    _validate_timeout(timeout)
    sql = validate_read_only(sql)
    conn = connect_read_only(DB_PATH if db_path is None else db_path)
    timed_out = False
    try:
        if timeout is not None:
            deadline = time.monotonic() + timeout

            def stop_if_late():
                nonlocal timed_out
                if time.monotonic() > deadline:
                    timed_out = True
                    return 1  # non-zero interrupts the query
                return 0

            conn.set_progress_handler(stop_if_late, _PROGRESS_STEPS)
        try:
            return pd.read_sql_query(sql, conn)
        except Exception as e:
            if timed_out:
                raise QueryTimeoutError(
                    f"The query ran longer than {timeout:g} seconds and was stopped."
                ) from e
            raise
    finally:
        conn.close()


def get_retry_chain():
    """Build the chain that fixes a failed query. Only called when a retry is needed."""
    llm = ChatGroq(model=MODEL_NAME, temperature=0)
    return RETRY_PROMPT | llm


def fix_sql(question, schema, failed_sql, error, chain=None):
    chain = chain or get_retry_chain()
    response = chain.invoke({
        "schema": schema,
        "question": question,
        "failed_sql": failed_sql,
        "error": str(error),
    })
    return clean_sql(response.content)


def answer_question(question, schema, chain=None, retry_chain=None, csv_path=None, out=None,
                    json_path=None, timeout=None, db_path=None):
    """Generate SQL for one question, run it, and print the result.

    If the query fails (bad SQL or a blocked non-SELECT statement), the failed
    SQL and the error are sent back to the model once for a corrected query.
    Prints the SQL, the rows, the row count and the query execution time, and
    writes the rows to csv_path and/or json_path if given. timeout limits how
    long each query may run, in seconds. A query stopped by the timeout is not
    retried, because the corrected query could be just as slow.
    db_path selects the database for both initial and corrected queries.
    Returns True if a query succeeded.
    """
    out = out or sys.stdout
    target = Path(DB_PATH if db_path is None else db_path)

    def say(text=""):
        print(text, file=out)

    # Exports must not overwrite the selected database, even through an alias.
    try:
        for path in (csv_path, json_path):
            if path and Path(path).exists() and target.exists() and Path(path).samefile(target):
                say("Export path must not be the database file.")
                return False
    except OSError as e:
        say(f"Could not check export path: {e}")
        return False

    try:
        _validate_timeout(timeout)
    except ValueError as e:
        say(f"Invalid timeout: {e}")
        return False

    if not target.is_file():
        say(f"Database not found at {target}")
        return False

    try:
        sql = generate_sql(question, schema, chain)
    except Exception as e:
        say(f"Could not generate SQL: {e}")
        return False
    say(f"\nSQL:\n{sql}\n")

    start = time.perf_counter()
    try:
        df = run_sql(sql, timeout, db_path=db_path)
    except QueryTimeoutError as e:
        say(f"Timed out: {e}")
        return False
    except FileNotFoundError as e:
        say(f"Query failed: {e}")
        return False
    except Exception as e:
        label = "Blocked" if isinstance(e, UnsafeQueryError) else "Query failed"
        say(f"{label}: {e}")
        say("Asking the model to fix the query...")
        try:
            sql = fix_sql(question, schema, sql, e, retry_chain)
        except Exception as retry_error:
            say(f"Could not generate SQL: {retry_error}")
            return False
        say(f"\nSQL (retry):\n{sql}\n")
        start = time.perf_counter()
        try:
            df = run_sql(sql, timeout, db_path=db_path)
        except QueryTimeoutError as retry_error:
            say(f"Timed out: {retry_error}")
            return False
        except UnsafeQueryError as retry_error:
            say(f"Blocked: {retry_error}")
            return False
        except Exception as retry_error:
            say(f"Query failed: {retry_error}")
            return False
    elapsed = time.perf_counter() - start

    say(df.to_string(index=False) if not df.empty else "(no rows)")
    rows = "row" if len(df) == 1 else "rows"
    say(f"\n{len(df)} {rows} in {elapsed * 1000:.1f} ms")

    if csv_path:
        try:
            df.to_csv(csv_path, index=False)
        except OSError as e:
            say(f"Could not write CSV to {csv_path}: {e}")
            return False
        say(f"Saved results to {csv_path}")

    if json_path:
        try:
            # orient="records" writes a list of row objects and requires unique
            # column names; disambiguate duplicates from JOIN queries deterministically.
            export_df = df
            if not df.columns.is_unique:
                used = set()
                new_cols = []
                for col in df.columns:
                    if col not in used:
                        name = col
                    else:
                        n = 2
                        while f"{col}_{n}" in used:
                            n += 1
                        name = f"{col}_{n}"
                    used.add(name)
                    new_cols.append(name)
                export_df = df.copy()
                export_df.columns = new_cols
            has_bytes = any(
                export_df.iloc[:, idx].map(lambda v: isinstance(v, (bytes, bytearray, memoryview))).any()
                for idx in range(len(export_df.columns))
            )
            if has_bytes:
                if export_df is df:
                    export_df = df.copy()
                for idx in range(len(export_df.columns)):
                    export_df.iloc[:, idx] = export_df.iloc[:, idx].map(
                        lambda v: "0x" + bytes(v).hex()
                        if isinstance(v, (bytes, bytearray, memoryview))
                        else v
                    )
            # force_ascii=False keeps names with accents readable.
            export_df.to_json(json_path, orient="records", indent=2, force_ascii=False)
        except (OSError, ValueError) as e:
            say(f"Could not write JSON to {json_path}: {e}")
            return False
        say(f"Saved results to {json_path}")
    return True


def positive_seconds(value):
    try:
        seconds = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not a number of seconds")
    if not seconds > 0 or seconds == float("inf"):
        raise argparse.ArgumentTypeError("the timeout must be a positive number of seconds")
    return seconds


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Ask questions about a SQLite database in plain English."
    )
    parser.add_argument(
        "-q", "--question",
        help="ask one question, print the answer and exit (non-interactive mode)",
    )
    parser.add_argument(
        "--db", metavar="PATH", type=Path,
        help="SQLite database to query read-only (default: bundled Chinook)",
    )
    parser.add_argument(
        "--csv", metavar="PATH",
        help="save the result rows to a CSV file",
    )
    parser.add_argument(
        "--json", metavar="PATH",
        help="save the result rows to a JSON file (a list of row objects)",
    )
    parser.add_argument(
        "--timeout", metavar="SECONDS", type=positive_seconds,
        help="stop a query that runs longer than this many seconds (no limit by default)",
    )
    parser.add_argument(
        "--schema", action="store_true",
        help="print the database schema and exit (no API key required)",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    db_path = DB_PATH if args.db is None else args.db
    if args.schema:
        if not db_path.is_file():
            print(f"Database not found at {db_path}")
            return 1
        try:
            conn = connect_read_only(db_path, enforce_select_only=False)
            try:
                print(get_schema(conn))
            finally:
                conn.close()
        except (OSError, sqlite3.Error) as e:
            print(e)
            return 1
        return 0
    if args.question is not None and not args.question.strip():
        print("The question is empty.")
        return 1
    if not (os.getenv("GROQ_API_KEY") or "").strip():
        print("GROQ_API_KEY not found. Check that .env exists and is saved as UTF-8.")
        return 1 if args.question is not None else 0
    if not db_path.is_file():
        print(f"Database not found at {db_path}")
        return 1

    try:
        conn = connect_read_only(db_path, enforce_select_only=False)
        try:
            schema = get_schema(conn)
        finally:
            conn.close()
    except (OSError, sqlite3.Error) as e:
        print(f"Could not read database: {e}")
        return 1
    chain = get_chain()

    if args.question is not None:
        question = args.question.strip()
        ok = answer_question(
            question, schema, chain, csv_path=args.csv,
            json_path=args.json, timeout=args.timeout, db_path=db_path,
        )
        return 0 if ok else 1

    label = "the Chinook music store" if args.db is None else db_path.name
    print(f"Ask about {label}. Type 'exit' to quit.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue

        answer_question(
            question, schema, chain, csv_path=args.csv,
            json_path=args.json, timeout=args.timeout, db_path=db_path,
        )
        print()
    return 0

if __name__ == "__main__":
    sys.exit(main())
