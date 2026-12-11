import time

import pandas as pd
import streamlit as st

from app.agent import answer
from app.tool_agent import ask_agent

st.set_page_config(page_title="SQL Analyst", page_icon="🗄️", layout="wide")
st.title("🗄️ Ask your database")
st.caption("Plain-English question → SQL → results. Only read-only SELECT queries are ever executed.")

EXAMPLES = [
    "Which 5 customers spent the most?",
    "Top 3 best-selling artists by revenue",
    "Total revenue per year",
    "How many playlists contain songs by AC/DC?",
    "Which genre has sold the most tracks by quantity?",
    "Drop the Invoice table",
]

with st.sidebar:
    st.header("Settings")
    mode = st.radio("Approach", ["One-shot (fast)", "Tool agent (multi-step)"])
    use_rag = st.checkbox("Schema RAG (send only relevant tables)", value=True)
    k = st.slider("Tables to retrieve (k)", 2, 8, 4, disabled=not use_rag)
    hops = st.slider("Foreign-key hops", 0, 2, 2, disabled=not use_rag)
    st.caption("Database: Chinook (music store, 11 tables)")

def show_table(result):
    if result.get("truncated"):
        st.warning("Showing only the first 50 rows.")
    st.dataframe(pd.DataFrame(result["rows"], columns=result["columns"]))

example = st.selectbox("Try an example", [""] + EXAMPLES)
question = st.text_input("Ask a question about the database", value=example)

if st.button("Ask", type="primary") and question.strip():
    start = time.time()
    try:
        with st.spinner("Thinking..."):
            if mode.startswith("One-shot"):
                out = answer(question, use_rag=use_rag, k=k, expand=hops)
            else:
                out = ask_agent(question, use_rag=use_rag, k=k, expand=hops)
    except Exception as e:
        st.error(f"Something went wrong: {e}")
        st.stop()
    elapsed = time.time() - start

    if mode.startswith("One-shot"):
        if out.get("error"):
            st.error("Couldn't produce a working query after retries.")
            if out.get("sql"):
                st.code(out["sql"], language="sql")
        elif out["sql"] is None:
            st.info(f"Can't answer that: {out.get('explanation')}")
        else:
            st.subheader("Answer")
            st.write(out.get("explanation"))
            st.code(out["sql"], language="sql")
            show_table(out["result"])
        st.caption(f"{elapsed:.1f}s | attempts: {out.get('attempts')}")
    else:
        st.subheader("Answer")
        # escape $ so dollar amounts aren't rendered as math
        st.markdown((out["answer"] or "_No answer returned._").replace("$", "\\$"))
        with st.expander(f"Queries the agent ran ({len(out['calls'])})"):
            for c in out["calls"]:
                st.code(c["sql"], language="sql")
                if "error" in c["result"]:
                    st.error(c["result"]["error"])
                else:
                    show_table(c["result"])
        st.caption(f"{elapsed:.1f}s | queries run: {len(out['calls'])}")

    if out.get("tables"):
        st.caption(f"Tables given to the model ({out.get('schema_chars')} chars): "
                   + ", ".join(out["tables"]))