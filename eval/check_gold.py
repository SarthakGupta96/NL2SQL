import json
from app.db import run_sql

for it in json.load(open("eval/questions.json")):
    if it["gold_sql"]:
        r = run_sql(it["gold_sql"], max_rows=1000)
        print(r.get("error") or f"{len(r['rows']):>4} rows | {it['question']}")