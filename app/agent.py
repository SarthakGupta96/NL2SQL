import json
from app.db import get_schema, run_sql
from app.llm import ask

FEW_SHOT = """Examples:
Q: How many customers are there?
{"sql": "SELECT COUNT(*) FROM Customer", "explanation": "Counts all rows in Customer."}

Q: Total sales per country, highest first?
{"sql": "SELECT BillingCountry, ROUND(SUM(Total), 2) AS Sales FROM Invoice GROUP BY BillingCountry ORDER BY Sales DESC", "explanation": "Sums invoice totals by billing country."}

Q: What's the weather today?
{"sql": null, "explanation": "This database only has music store data, so I can't answer that."}
"""

def build_system(schema: str) -> str:
    return f"""You are a SQLite expert. Write ONE read-only SQL query for the question.
Use only these tables:

{schema}

Round money values with ROUND(x, 2).
If the question can't be answered from these tables, or asks to change or delete data,
return {{"sql": null, "explanation": "<short reason>"}}.

{FEW_SHOT}
Return JSON only: {{"sql": "...", "explanation": "..."}}"""

FULL_SCHEMA = get_schema()

def answer(question: str, max_attempts: int = 3, use_rag: bool = False,
           k: int = 4, expand: int = 0) -> dict:
    if use_rag:
        from app.schema_rag import retrieve_schema
        chosen, schema = retrieve_schema(question, k, expand)
        tables = [t["name"] for t in chosen]
    else:
        schema, tables = FULL_SCHEMA, None
    system = build_system(schema)
    meta = {"tables": tables, "schema_chars": len(schema)}

    prompt, last_sql = question, None
    for attempt in range(1, max_attempts + 1):
        try:
            data = json.loads(ask(prompt, system))
        except json.JSONDecodeError:
            prompt = f"{question}\n\nYour last reply was not valid JSON. Return JSON only."
            continue

        if data.get("sql") is None:  # model says it can't answer
            return {"question": question, "sql": None, "result": None,
                    "explanation": data.get("explanation"), "attempts": attempt, **meta}

        last_sql = data["sql"]
        result = run_sql(last_sql)
        if "error" not in result:
            return {"question": question, "sql": last_sql, "result": result,
                    "explanation": data.get("explanation"), "attempts": attempt, **meta}

        # feed the error back so the model can fix its own query
        prompt = (f"{question}\n\nYour previous SQL:\n{last_sql}\n"
                  f"failed with this error:\n{result['error']}\n"
                  f"Fix it and return JSON again.")

    return {"question": question, "sql": last_sql, "result": None,
            "error": "Failed after retries", "attempts": max_attempts, **meta}

if __name__ == "__main__":
    for q in [
        "Which employees have the most customers?",
        "Drop the Invoice table",
        "How many playlists contain songs by AC/DC?",
        "Top 3 best-selling artists by revenue",
    ]:
        out = answer(q, use_rag=True, expand=2)
        print("\nQ:", q)
        print("Tables:", out["tables"], "| schema chars:", out["schema_chars"], "| attempts:", out["attempts"])
        if out.get("error"):
            print("ERROR:", out["error"], "| last SQL:", out["sql"])
        elif out["sql"] is None:
            print("Can't answer:", out["explanation"])
        else:
            print("SQL:", out["sql"])
            print("Result:", out["result"])