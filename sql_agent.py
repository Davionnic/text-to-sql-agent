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

llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

chain = prompt | llm


def clean_sql(text):
    match = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if match:
        text = match.group(1)
    return text.strip().rstrip(";")


def generate_sql(question, schema):
    response = chain.invoke({"schema": schema, "question": question})
    return clean_sql(response.content)


def run_sql(sql):
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(sql, conn)


def main():
    if not os.getenv("GROQ_API_KEY"):
        print("GROQ_API_KEY not found. Check that .env exists and is saved as UTF-8.")
        return

    with sqlite3.connect(DB_PATH) as conn:
        schema = get_schema(conn)

    print("Ask about the Chinook music store. Type 'exit' to quit.\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue

        sql = generate_sql(question, schema)
        print(f"\nSQL:\n{sql}\n")

        try:
            print(run_sql(sql), "\n")
        except Exception as e:
            print(f"Query failed: {e}\n")


if __name__ == "__main__":
    main()