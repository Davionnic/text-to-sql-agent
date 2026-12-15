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
usage: sql_agent.py [-h] [-q QUESTION] [--csv PATH]
```

| Option | What it does |
| --- | --- |
| `-q`, `--question QUESTION` | Ask one question, print the answer and exit. Without it, the agent runs interactively. |
| `--csv PATH` | Save the result rows to a CSV file (no index column). Works in both modes; in interactive mode each answer overwrites the file. |
| `-h`, `--help` | Show the help message. |

In non-interactive mode the exit code is `0` when a query succeeded and `1` when it failed, the question was empty, or the database was not found, so it can be used in scripts.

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
