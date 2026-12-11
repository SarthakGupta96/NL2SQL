import sqlite3
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from app.db import DB_PATH

load_dotenv()
client = genai.Client()
EMBED_MODEL = "models/gemini-embedding-001"

# Short plain-English descriptions help retrieval a lot
DESCRIPTIONS = {
    "Artist": "Music artists and bands.",
    "Album": "Albums; each album belongs to one artist.",
    "Track": "Individual songs with length in milliseconds, unit price, and links to album, genre and media type.",
    "Genre": "Music genres such as Rock or Jazz.",
    "MediaType": "File formats of tracks, such as MPEG or AAC.",
    "Playlist": "Named playlists.",
    "PlaylistTrack": "Links playlists to the tracks they contain.",
    "Customer": "Customers who buy music: name, city, country, email, and their support rep employee.",
    "Employee": "Store employees including sales support reps, with job titles and who they report to.",
    "Invoice": "Customer purchases: date, billing address and country, and total amount.",
    "InvoiceLine": "Line items of each invoice: which track was bought, unit price and quantity.",
}

def _load_tables():
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    rows = conn.execute(
        "SELECT name, sql FROM sqlite_master "
        "WHERE type='table' AND sql IS NOT NULL AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    tables = []
    for name, sql in rows:
        cols = [c[1] for c in conn.execute(f"PRAGMA table_info('{name}')")]
        fks = [f[2] for f in conn.execute(f"PRAGMA foreign_key_list('{name}')")]
        text = f"Table {name}: {DESCRIPTIONS.get(name, '')} Columns: {', '.join(cols)}."
        tables.append({"name": name, "sql": sql, "text": text, "fks": fks})
    conn.close()
    return tables

def _embed(texts, task):
    r = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type=task),
    )
    v = np.array([e.values for e in r.embeddings], dtype=float)
    return v / np.linalg.norm(v, axis=1, keepdims=True)  # normalize so dot product = cosine similarity

TABLES = _load_tables()
BY_NAME = {t["name"]: t for t in TABLES}
DOC_VECS = _embed([t["text"] for t in TABLES], "RETRIEVAL_DOCUMENT")  # one API call at startup

def retrieve_schema(question: str, k: int = 4, expand: int = 0):
    q = _embed([question], "RETRIEVAL_QUERY")[0]
    scores = DOC_VECS @ q
    order = np.argsort(scores)[::-1][:k]
    chosen = [TABLES[i] for i in order]
    have = {t["name"] for t in chosen}
    frontier = list(chosen)
    for _ in range(int(expand)):        # each pass follows foreign keys one more hop
        nxt = []
        for t in frontier:
            for fk in t["fks"]:
                if fk in BY_NAME and fk not in have:
                    have.add(fk)
                    nxt.append(BY_NAME[fk])
        chosen += nxt
        frontier = nxt
    return chosen, "\n\n".join(t["sql"] for t in chosen)

if __name__ == "__main__":
    for q in [
        # "Which 5 customers spent the most?",
        # "Top 3 best-selling artists by revenue",
        # "Which genre has sold the most tracks by quantity?",
        # "Which employees have the most customers?",
        # "List the titles of all albums by AC/DC",
        # "How many tracks does each media type have?",
        "Which playlists contain songs by AC/DC?",
        "Which customers have never made a purchase?",
    ]:
        plain, _ = retrieve_schema(q)
        expanded, _ = retrieve_schema(q, expand=2)
        print(q)
        print("   k=4      ->", [t["name"] for t in plain])
        print("   expanded ->", [t["name"] for t in expanded])