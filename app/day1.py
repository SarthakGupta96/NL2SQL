import json
from app.db import get_schema, run_sql
from app.llm import ask

SYSTEM = f"""You are a SQLite expert. Given a question, write ONE read-only SQL query.
Use only these tables:

{get_schema()}

Return JSON only: {{"sql": "...", "explanation": "..."}}"""

question = "Which 5 customers spent the most?"
data = json.loads(ask(question, SYSTEM))

print("SQL:", data["sql"])
print(run_sql(data["sql"]))