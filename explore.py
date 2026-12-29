import sqlite3
import sys
import pandas as pd
from pathlib import Path

DB_PATH = Path(__file__).parent / "chinook.db"

def get_tables(conn):
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    return [r[0] for r in rows]

def _quote_ident(name):
    return '"' + name.replace('"', '""') + '"'


def get_schema(conn):
    lines = []
    for table in get_tables(conn):
        cols = conn.execute(f"PRAGMA table_info({_quote_ident(table)})").fetchall()
        col_text = ", ".join(f"{c[1]} {c[2]}".strip() for c in cols)
        lines.append(f"{table}({col_text})")
    return "\n".join(lines)

def main():
    if not DB_PATH.is_file():
        print(f"DB not found at {DB_PATH}")
        return 1

    conn = sqlite3.connect(f"{DB_PATH.resolve().as_uri()}?mode=ro", uri=True)
    try:
        tables = get_tables(conn)
        print("=== TABLES + ROW COUNTS ===")
        for table in tables:
            count = conn.execute(f"SELECT COUNT(*) FROM {_quote_ident(table)}").fetchone()[0]
            print(f"{table:<15} {count} rows")

        print("\n=== SCHEMA (this is what the LLM will see) ===")
        print(get_schema(conn))

        if {"Artist", "Album", "Track"}.issubset(tables):
            print("\n=== SAMPLE QUERY: top 5 artists by number of tracks ===")
            sql = """
            SELECT ar.Name AS artist, COUNT(t.TrackId) AS tracks
            FROM Artist ar
            JOIN Album al ON al.ArtistId = ar.ArtistId
            JOIN Track t ON t.AlbumId = al.AlbumId
            GROUP BY ar.Name
            ORDER BY tracks DESC
            LIMIT 5
            """
            print(pd.read_sql_query(sql, conn))
    finally:
        conn.close()
    return 0

if __name__ == "__main__":
    sys.exit(main())