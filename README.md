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

Get a free Groq API key at https://console.groq.com/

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

They cover SQL cleanup, the read-only checks, real queries against Chinook, and importing the agent without an API key.
