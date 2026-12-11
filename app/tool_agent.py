from dotenv import load_dotenv
from google import genai
from google.genai import types, errors
from app.db import get_schema, run_sql

load_dotenv()
client = genai.Client()

MODELS = [
    "models/gemini-3.5-flash-lite",
    "models/gemini-3.1-flash-lite",
    "models/gemini-3.5-flash",
]

FULL_SCHEMA = get_schema()

def build_system(schema: str) -> str:
    return f"""You are a data analyst for a SQLite music-store database.
Use the run_query tool to answer questions. If a query errors or looks wrong, fix it and try again.
You may run several queries if the question needs it.
Only answer from query results, never from guesses.
If the question is ambiguous, state the assumption you made.
If it can't be answered from this data, or asks to change data, say so and don't run anything.

Schema:
{schema}"""

def ask_agent(question: str, use_rag: bool = False, k: int = 4, expand: int = 0) -> dict:
    if use_rag:
        from app.schema_rag import retrieve_schema
        chosen, schema = retrieve_schema(question, k, expand)
        tables = [t["name"] for t in chosen]
    else:
        schema, tables = FULL_SCHEMA, None
    system = build_system(schema)
    calls = []  # records every query the model runs

    def run_query(query: str) -> dict:
        """Run a read-only SQLite SELECT query on the music store database
        and return the column names and rows."""
        result = run_sql(query)
        calls.append({"sql": query, "result": result})
        print("  [tool call] SQL:", query)
        return result

    for model in MODELS:
        try:
            r = client.models.generate_content(
                model=model,
                contents=question,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    temperature=0,
                    tools=[run_query],
                ),
            )
            return {"question": question, "answer": r.text, "calls": calls,
                    "tables": tables, "schema_chars": len(schema)}
        except (errors.ServerError, errors.ClientError) as e:
            print(f"{model} failed ({e.code}), trying next...")
            calls.clear()
    raise RuntimeError("All models failed")

if __name__ == "__main__":
    for q in ["Which genre has the most tracks?", "Which playlists contain songs by AC/DC?"]:
        print("\nQ:", q)
        out = ask_agent(q, use_rag=True, expand=2)
        print("Tables:", out["tables"], "| schema chars:", out["schema_chars"])
        print("Answer:", out["answer"])