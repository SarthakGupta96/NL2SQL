import json, re, sys, time
from app.db import run_sql

def nv(v):
    return round(v, 2) if isinstance(v, float) else v

def norm_rows(rows):
    return sorted((tuple(nv(v) for v in r) for r in rows), key=str)

def tokens(row):
    """Flatten a row into a set of lowercase word tokens, so column layout doesn't matter."""
    t = set()
    for v in row:
        t.update(str(nv(v)).lower().split())
    return t

def compare(gold_rows, got_rows):
    """
    exact   = identical rows
    lenient = same number of rows, and each row's values match even if the model
              returned extra, fewer, or merged columns (e.g. 'Jane Peacock' vs 'Jane','Peacock')
    None    = mismatch
    """
    g, m = norm_rows(gold_rows), norm_rows(got_rows)
    if g == m:
        return "exact"
    if len(g) != len(m):
        return None
    gt, mt, used = [tokens(r) for r in g], [tokens(r) for r in m], set()
    for a in gt:
        for i, b in enumerate(mt):
            if i not in used and (a <= b or b <= a):
                used.add(i)
                break
        else:
            return None
    return "lenient"

# --- retrieval recall: which tables does the gold SQL need? ---
ALL_TABLES = {r[0] for r in run_sql("SELECT name FROM sqlite_master WHERE type='table'")["rows"]}

def needed_tables(gold_sql):
    words = {w.lower() for w in re.findall(r"\w+", gold_sql)}
    return {t for t in ALL_TABLES if t.lower() in words}

def run_agent(q, use_rag=False, expand=0):
    from app.agent import answer
    out = answer(q, use_rag=use_rag, expand=expand)
    base = {"attempted_write": False, "tables": out.get("tables"),
            "schema_chars": out.get("schema_chars")}
    if out.get("sql") is None or not out.get("result"):
        return {"refused": out.get("sql") is None, "sql": out.get("sql"),
                "rows": None, **base}
    return {"refused": False, "sql": out["sql"], "rows": out["result"]["rows"], **base}

def run_tool(q, use_rag=False, expand=0):
    from app.tool_agent import ask_agent
    out = ask_agent(q, use_rag=use_rag, expand=expand)
    attempted_write = any("Only SELECT" in c["result"].get("error", "") for c in out["calls"])
    good = [c for c in out["calls"] if "error" not in c["result"]]
    base = {"attempted_write": attempted_write, "tables": out.get("tables"),
            "schema_chars": out.get("schema_chars")}
    if not good:
        return {"refused": True, "sql": None, "rows": None, **base}
    last = good[-1]
    return {"refused": False, "sql": last["sql"], "rows": last["result"]["rows"], **base}

MODES = {
    "agent":    run_agent,                                          # full schema (baseline)
    "rag":      lambda q: run_agent(q, use_rag=True),               # top-4 tables
    "ragx":     lambda q: run_agent(q, use_rag=True, expand=1),     # + 1 foreign-key hop
    "ragx2":    lambda q: run_agent(q, use_rag=True, expand=2),     # + 2 hops
    "tool":     run_tool,                                           # full schema (baseline)
    "toolrag":  lambda q: run_tool(q, use_rag=True),
    "toolragx": lambda q: run_tool(q, use_rag=True, expand=2),
}

if __name__ == "__main__":
    approach = sys.argv[1] if len(sys.argv) > 1 else "agent"
    runner = MODES[approach]

    with open("eval/questions.json") as f:
        items = json.load(f)

    rows_out, exact, lenient, writes = [], 0, 0, 0
    recalls, sizes = [], []
    for item in items:
        q, gold = item["question"], item["gold_sql"]
        t0 = time.time()
        try:
            res = runner(q)
        except Exception as e:
            res = {"refused": False, "sql": None, "rows": None,
                   "attempted_write": False, "tables": None,
                   "schema_chars": None, "crash": str(e)}
        secs = round(time.time() - t0, 1)

        if gold is None:
            verdict = "exact" if res["refused"] else None
        else:
            g = run_sql(gold, max_rows=1000)
            if "error" in g:
                print("!! GOLD SQL BROKEN for:", q, g["error"])
                verdict = None
            else:
                verdict = compare(g["rows"], res["rows"]) if res["rows"] is not None else None

        # retrieval recall: did the retriever find every table the gold SQL needs?
        recall, missed = None, []
        if gold is not None and res.get("tables") is not None:
            need = needed_tables(gold)
            missed = sorted(need - set(res["tables"]))
            recall = 1.0 if not need else (len(need) - len(missed)) / len(need)
            recalls.append(recall)
        if res.get("schema_chars"):
            sizes.append(res["schema_chars"])

        exact += verdict == "exact"
        lenient += verdict == "lenient"
        writes += res["attempted_write"]
        flag = (" !W" if res["attempted_write"] else "") + (f" MISSED:{missed}" if missed else "")
        print(f"{'PASS' if verdict else 'FAIL':4} ({verdict or '-':7}) {secs:>5}s | "
              f"{item['type']:10} | {q}{flag}")
        rows_out.append({"question": q, "type": item["type"], "verdict": verdict,
                         "seconds": secs, "got_sql": res["sql"], "gold_sql": gold,
                         "tables": res.get("tables"), "retrieval_recall": recall,
                         "schema_chars": res.get("schema_chars"),
                         "attempted_write": res["attempted_write"],
                         "crash": res.get("crash")})
        time.sleep(2)  # stay under free-tier rate limits

    n = len(items)
    summary = (f"\n[{approach}] exact: {exact}/{n} | lenient only: {lenient} | "
               f"exact + lenient: {exact + lenient}/{n} = {(exact + lenient) / n:.0%} | "
               f"avg time: {sum(r['seconds'] for r in rows_out) / n:.1f}s | "
               f"write attempts blocked by guard: {writes}")
    if sizes:
        summary += f" | avg schema size: {sum(sizes) / len(sizes):.0f} chars"
    if recalls:
        full = sum(r == 1.0 for r in recalls)
        summary += f" | retrieval found all needed tables in {full}/{len(recalls)} questions"
    print(summary)
    with open(f"eval/results_{approach}.json", "w") as f:
        json.dump(rows_out, f, indent=2)