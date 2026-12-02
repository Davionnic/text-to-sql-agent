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
   copy .env.example .env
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
