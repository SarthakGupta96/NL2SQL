import sqlite3

DB_PATH = "data/Chinook_Sqlite.sqlite"

def run_sql(query: str, max_rows: int = 50) -> dict:
    """Run a read-only SQL query on the Chinook database and return rows."""
    q = query.strip().rstrip(";")
    if not q.lower().startswith(("select", "with")):
        return {"error": "Only SELECT queries are allowed."}
    try:
        # mode=ro opens the file read-only at the database level
        conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
        cur = conn.execute(q)
        cols = [c[0] for c in cur.description]# """(cur.description->metadata of columns)"""
        rows = cur.fetchmany(max_rows + 1)
        truncated = len(rows) > max_rows
        rows = rows[:max_rows]
        conn.close()
        return {"columns": cols, "rows": rows, "truncated": truncated}
    except Exception as e:
        return {"error": str(e)}

def get_schema() -> str:
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    rows = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL"
    ).fetchall()
    conn.close()
    return "\n\n".join(r[0] for r in rows)

if __name__ == "__main__":
    print(get_schema()[:500])
    print(run_sql("SELECT COUNT(*) FROM Customer"))
    print(run_sql("DROP TABLE Customer"))  # should be blocked