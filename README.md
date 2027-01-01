# Text-to-SQL Agent

A command-line agent that turns natural-language questions about the Chinook music store into SQLite queries and runs them.

## Stack

- Python
- SQLite with the Chinook sample database
- LangChain plus ChatGroq (`openai/gpt-oss-20b`)
- pandas

## Setup

1. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   ```

   Windows: `.venv\Scripts\activate`

   macOS/Linux: `source .venv/bin/activate`

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and add your Groq API key:

   ```bash
   copy .env.example .env        # Windows (Command Prompt)
   cp .env.example .env          # macOS/Linux
   ```

4. Optional: inspect the database schema:

   ```bash
   python explore.py
   ```

5. Start the agent and ask questions. Type `exit` to quit:

   ```bash
   python sql_agent.py
   ```

   Or ask a single question and exit (non-interactive mode):

   ```bash
   python sql_agent.py --question "Which 5 artists have the most tracks?"
   ```

Get a free Groq API key at https://console.groq.com/

## Command-line options

```
usage: sql_agent.py [-h] [-q QUESTION] [--csv PATH] [--json PATH]
                    [--timeout SECONDS] [--schema] [--db PATH]
```

| Option | What it does |
| --- | --- |
| `-q`, `--question QUESTION` | Ask one question, print the answer and exit. Without it, the agent runs interactively. |
| `--csv PATH` | Save the result rows to a CSV file (no index column). Works in both modes; in interactive mode each answer overwrites the file. |
| `--json PATH` | Save the result rows to a JSON file as a list of row objects, for example `[{"artist": "U2", "tracks": 135}]`. Works in both modes and can be combined with `--csv`. |
| `--timeout SECONDS` | Stop a query that runs longer than this many seconds. There is no limit by default. The value must be a positive number. |
| `--db PATH` | Query an existing SQLite database instead of the bundled Chinook database. Works with schema inspection and both question modes. |
| `--schema` | Print the database schema and exit without requiring `GROQ_API_KEY`. |
| `-h`, `--help` | Show the help message. |

In non-interactive mode the exit code is `0` when a query succeeded and `1` when it failed, the question was empty, or the database was not found, so it can be used in scripts.

## Query your own SQLite database

Inspect a database first, without an API key, then ask questions using its schema:

```bash
python sql_agent.py --db "data/inventory.db" --schema
python sql_agent.py --db "data/inventory.db" -q "Which products are out of stock?" --json stock.json
```

The selected database is opened read-only, including on retries; a missing path
is reported instead of creating a new file. Its schema and your question are
sent to the configured Groq model (along with the failed SQL and error on a
retry), so choose a database whose schema you are allowed to share. Query rows
are displayed and exported locally. Do not point an export at the database file.

Schema inspection also shows declared foreign keys, with all columns of a
composite key grouped in order. For example, the Chinook schema includes
`"Album"("ArtistId") REFERENCES "Artist"("ArtistId")`. The same relationship
metadata goes to the model on both initial generation and retry, providing
join hints without sampling rows or guessing relationships that are not declared.

## Results and automatic retry

For every question the agent prints:

- the generated SQL,
- the result rows,
- the number of rows and how long the query took to run, for example `5 rows in 2.2 ms`.

Example:

```bash
python sql_agent.py -q "Which 5 artists have the most tracks?" --csv top_artists.csv
```

```
SQL:
SELECT ar.Name AS artist, COUNT(t.TrackId) AS tracks FROM Artist ar JOIN Album al ON al.ArtistId = ar.ArtistId JOIN Track t ON t.AlbumId = al.AlbumId GROUP BY ar.Name ORDER BY tracks DESC LIMIT 5

      artist  tracks
 Iron Maiden     213
          U2     135
Led Zeppelin     114
   Metallica     112
        Lost      92

5 rows in 2.2 ms
Saved results to top_artists.csv
```

If the generated query fails (for example because of a wrong column name) or is blocked because it is not a read-only `SELECT`, the agent sends the question, the failed SQL and the error message back to the model once and runs the corrected query. The retry goes through the same read-only checks, so a corrected query that writes data is still blocked. If the retry also fails, the error is printed and no CSV file is written.

## Safety: read-only queries

The SQL is written by an LLM, so the agent only runs queries that read data:

- Before a query runs, it must be a single `SELECT` or `WITH ... SELECT` statement. Anything else (for example `DELETE`, `DROP`, `UPDATE`, `INSERT`, `ATTACH`, or several statements separated by `;`) is rejected with a `Blocked:` message.
- The database is opened in SQLite read-only mode (`mode=ro`).
- A SQLite authorizer allows only read actions, so writes hidden inside a `WITH` clause and `load_extension()` are denied as well.

## Tests

The tests use the standard-library `unittest` runner and the bundled `chinook.db`. They do not need a Groq API key or network access:

```bash
python -m unittest discover -s tests -v
```

They cover SQL cleanup, the read-only checks, real queries against Chinook, and importing the agent without an API key. `tests/test_cli_and_retry.py` uses fake chains to cover the command-line options, non-interactive exit codes, CSV export, the row count and timing output, and the one-shot retry.

## JSON export and query timeout

`--json PATH` writes the result rows as a JSON array of objects, one object per
row, with the column names as keys. Names with accents are kept readable instead
of being escaped. Like the CSV export, no file is written when the query fails.

```bash
python sql_agent.py -q "Which 5 artists have the most tracks?" --json top_artists.json
```

`--timeout SECONDS` protects against a generated query that takes too long, for
example one that joins large tables without a useful condition. SQLite checks the
time while the query runs and stops it once the limit is passed. The agent then
prints `Timed out:` with the limit and does not retry, because a corrected query
could be just as slow. In non-interactive mode the exit code is `1`.

```bash
python sql_agent.py -q "List every track with its invoice lines" --timeout 5
```

The timeout uses SQLite's progress handler and keeps the same read-only checks.

`tests/test_json_and_timeout.py` covers the JSON export, the timeout, and both
options on the command line, using fake chains. `tests/test_explore.py` verifies
that `explore.py` opens the database read-only, closes the connection on error,
and leaves `chinook.db` unchanged.
