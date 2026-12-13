import os
import re
import sqlite3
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
    r"|.",
    re.DOTALL,
)


class UnsafeQueryError(ValueError):
    """Raised when generated SQL is not a single read-only SELECT statement."""


def get_chain():
    """Build the LLM chain on first use so importing this module needs no API key."""
    llm = ChatGroq(model=MODEL_NAME, temperature=0)
    return prompt | llm


def clean_sql(text):
    match = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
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
    statements = _split_statements(sql)
    if not statements:
        raise UnsafeQueryError("The model did not return a SQL query.")
    if len(statements) > 1:
        raise UnsafeQueryError("Only one SQL statement is allowed per question.")

    statement = statements[0]
    first_word = re.match(r"[A-Za-z]+", statement)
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


def connect_read_only(db_path=DB_PATH, enforce_select_only=True):
    """Open the database read-only and block every non-read SQLite action.

    Pass enforce_select_only=False only for trusted, internal queries such as
    reading the schema with PRAGMA table_info; the file is still opened
    read-only.
    """
    uri = db_path.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    if not enforce_select_only:
        return conn
    conn.set_authorizer(_read_only_authorizer)
    return conn


def generate_sql(question, schema, chain=None):
    chain = chain or get_chain()
    response = chain.invoke({"schema": schema, "question": question})
    return clean_sql(response.content)


def run_sql(sql):
    sql = validate_read_only(sql)
    conn = connect_read_only()
    try:
        return pd.read_sql_query(sql, conn)
    finally:
        conn.close()


def main():
    if not os.getenv("GROQ_API_KEY"):
        print("GROQ_API_KEY not found. Check that .env exists and is saved as UTF-8.")
        return
    if not DB_PATH.exists():
        print(f"Database not found at {DB_PATH}")
        return

    conn = connect_read_only(enforce_select_only=False)
    try:
        schema = get_schema(conn)
    finally:
        conn.close()
    chain = get_chain()

    print("Ask about the Chinook music store. Type 'exit' to quit.\n")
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

        try:
            sql = generate_sql(question, schema, chain)
        except Exception as e:
            print(f"Could not generate SQL: {e}\n")
            continue
        print(f"\nSQL:\n{sql}\n")

        try:
            print(run_sql(sql), "\n")
        except UnsafeQueryError as e:
            print(f"Blocked: {e}\n")
        except Exception as e:
            print(f"Query failed: {e}\n")


if __name__ == "__main__":
    main()
