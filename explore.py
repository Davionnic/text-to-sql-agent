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


def _foreign_key_hints(conn, table, columns_by_table):
    """Return declared FK relationships, grouping composite columns in key order."""
    groups = {}
    rows = conn.execute(f"PRAGMA foreign_key_list({_quote_ident(table)})").fetchall()
    for row in rows:
        groups.setdefault(row[0], []).append(row)

    # SQLite folds ASCII case only when matching identifiers.
    ascii_lower = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
    table_names = {name.translate(ascii_lower): name for name in columns_by_table}
    hints = []
    for key_id in sorted(groups):
        parts = sorted(groups[key_id], key=lambda row: row[1])
        parent = table_names.get(parts[0][2].translate(ascii_lower))
        if parent is None:
            continue  # SQLite permits an unresolved reference in the declaration.

        parent_meta = columns_by_table[parent]
        parent_names = {row[1].translate(ascii_lower): row[1] for row in parent_meta}
        source_columns = [row[3] for row in parts]
        target_columns = [row[4] for row in parts]
        if all(column is None for column in target_columns):
            # REFERENCES parent with no column list means its declared primary key.
            target_columns = [
                row[1] for row in sorted(parent_meta, key=lambda row: row[5]) if row[5]
            ]
        if len(source_columns) != len(target_columns) or any(
            column is None or column.translate(ascii_lower) not in parent_names
            for column in target_columns
        ):
            continue
        targets = [parent_names[column.translate(ascii_lower)] for column in target_columns]
        source = ", ".join(_quote_ident(column) for column in source_columns)
        target = ", ".join(_quote_ident(column) for column in targets)
        hints.append(f"  {_quote_ident(table)}({source}) REFERENCES {_quote_ident(parent)}({target})")
    return hints


def get_schema(conn):
    lines = []
    columns_by_table = {}
    for table in get_tables(conn):
        raw_cols = conn.execute(f"PRAGMA table_xinfo({_quote_ident(table)})").fetchall()
        cols = [row[:6] for row in raw_cols if row[6] != 1]
        columns_by_table[table] = cols
        col_text = ", ".join(f"{c[1]} {c[2]}".strip() for c in cols)
        lines.append(f"{table}({col_text})")

    relationships = [
        hint for table in columns_by_table
        for hint in _foreign_key_hints(conn, table, columns_by_table)
    ]
    if relationships:
        lines.extend(["", "Declared foreign keys (join all columns of a composite key):",
                      *relationships])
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