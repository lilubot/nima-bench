#!/usr/bin/env python3
"""
LongMemEval v4 — Benchmarks actual NIMA Core 4.0 retrieval stack.

Uses the real pipeline:
  1. Ingest → memory_nodes (unified SQLite + sqlite-vec)
  2. Embed  → nima_core.embeddings (nomic-embed-text via Ollama)
  3. Retrieve → RRFRetriever (vector + keyword + graph + hebbian)
  4. Answer → LLM (gemma4 via ddorta Ollama)
  5. Score  → token F1 + containment vs gold answer

Lives outside nima-core — testing only.
Ingests into a temporary isolated nima.db per item to avoid polluting live data.

Usage:
    python eval_v4.py --limit 50 --output results_50_v4.json
"""
import sys, os, json, time, argparse, difflib, re, tempfile, shutil, struct, sqlite3

# ── Bootstrap nima_core ──────────────────────────────────────────────────────
sys.path.insert(0, os.path.expanduser('~/.openclaw/workspace/nima-core'))
from nima_core.embeddings import embed, embed_batch, EMBEDDING_DIM
from nima_core.cognition.rrf_retriever import RRFRetriever

# ── LLM Config ────────────────────────────────────────────────────────────────
LLM_MODEL     = os.environ.get("NIMA_LLM_MODEL", "ministral-3:8b-cloud")
LLM_BASE      = os.environ.get("NIMA_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
LLM_KEY       = os.environ.get("NIMA_LLM_API_KEY", "ollama")
TOP_K_DEFAULT = 20          # top_k for recall
MAX_CHUNK_LEN = 400         # sentence-level chunking on ingest
MIN_CHUNK_LEN = 30

# ── NIMA unified DB schema (subset for isolated test DBs) ────────────────────

_NIMA_SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_nodes (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       INTEGER,
    layer           TEXT,
    text            TEXT,
    summary         TEXT,
    who             TEXT DEFAULT 'unknown',
    affect_json     TEXT DEFAULT '{}',
    session_key     TEXT,
    conversation_id TEXT,
    turn_id         TEXT,
    fe_score        REAL DEFAULT 0.5,
    strength        REAL DEFAULT 1.0,
    is_ghost        INTEGER DEFAULT 0,
    embedding       BLOB
);

-- memory_fts: FTS5 full-text search index
CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts
    USING fts5(text, content='memory_nodes', content_rowid='id', tokenize='porter unicode61');

CREATE TRIGGER IF NOT EXISTS memory_fts_ins AFTER INSERT ON memory_nodes BEGIN
    INSERT INTO memory_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS memory_fts_upd AFTER UPDATE ON memory_nodes BEGIN
    INSERT INTO memory_fts(memory_fts, rowid, text) VALUES('delete', old.id, old.text);
    INSERT INTO memory_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS memory_fts_del AFTER DELETE ON memory_nodes BEGIN
    INSERT INTO memory_fts(memory_fts, rowid, text) VALUES('delete', old.id, old.text);
END;

-- memories_vec: sqlite-vec virtual table for KNN search
"""

# We create the vec0 table dynamically after knowing embedding dim.


def _create_vec0(conn, dim: int) -> None:
    # Load sqlite-vec extension
    try:
        import sqlite_vec
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
    except Exception as e:
        print(f"  vec extension load warning: {e}", file=sys.stderr)

    conn.execute(
        f"CREATE VIRTUAL TABLE IF NOT EXISTS memories_vec"
        f" USING vec0(memory_id INTEGER PRIMARY KEY, embedding float[{dim}])"
    )


def chunk_turn(text: str) -> list:
    """Split text into sentence-level chunks (same as nima-core ingest)."""
    import re
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks, buf = [], ""
    for s in sentences:
        if s.endswith(('.', '!', '?')):
            s = s[:-1].strip()
        combined = (buf + ' ' + s).strip() if buf else s
        if len(combined) > MAX_CHUNK_LEN:
            if buf:
                chunks.append(buf)
            # split long sentence further
            while len(s) > MAX_CHUNK_LEN:
                chunks.append(s[:MAX_CHUNK_LEN])
                s = s[MAX_CHUNK_LEN:]
            buf = s
        else:
            buf = combined
    if buf and len(buf) >= MIN_CHUNK_LEN:
        chunks.append(buf)
    return chunks if chunks else [text[:MAX_CHUNK_LEN]]


def ingest_into_db(db_path: str, sessions: list) -> int:
    """
    Ingest benchmark sessions into an isolated nima.db using the real schema.
    Uses nima_core.embeddings for vector generation (batched for speed).
    """
    # Phase 1: collect all chunks first
    chunk_rows = []  # (ts, layer, text, summary, who, session_key, turn_id)
    texts = []
    timestamp_base = int(time.time() * 1000)

    for s_idx, session in enumerate(sessions):
        for t_idx, turn in enumerate(session):
            content = turn.get("content", "").strip()
            if not content:
                continue
            role = turn.get("role", "user")
            who = "self" if role == "assistant" else "user"
            layer = "output" if role == "assistant" else "input"
            turn_id = f"bench_{s_idx}_{t_idx}"

            for c_idx, chunk in enumerate(chunk_turn(content)):
                if len(chunk) < MIN_CHUNK_LEN:
                    continue
                ts = timestamp_base + s_idx * 100000 + t_idx * 1000 + c_idx
                texts.append(chunk)
                chunk_rows.append((ts, layer, chunk, chunk[:200], who, f"bench_{s_idx}", turn_id))

    if not texts:
        return 0

    # Phase 2: batch embed (Ollama handles batches internally)
    print(f"    Embedding {len(texts)} chunks...", end=" ", flush=True)
    embeddings = embed_batch(texts)

    # Phase 3: write to DB
    db = sqlite3.connect(db_path)
    db.executescript(_NIMA_SCHEMA)
    _create_vec0(db, EMBEDDING_DIM)

    for (ts, layer, text, summary, who, session_key, turn_id), emb in zip(chunk_rows, embeddings):
        emb_blob = struct.pack(f"{EMBEDDING_DIM}f", *emb)
        cur = db.execute(
            "INSERT INTO memory_nodes (timestamp, layer, text, summary, who, session_key, turn_id, fe_score, strength, is_ghost, embedding) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, 0.6, 1.0, 0, ?)",
            (ts, layer, text, summary, who, session_key, turn_id, emb_blob),
        )
        row_id = cur.lastrowid
        db.execute(
            "INSERT INTO memories_vec (memory_id, embedding) VALUES (?, ?)",
            (row_id, emb_blob),
        )

    db.commit()
    db.close()
    print(f"done ({len(chunk_rows)} chunks)")
    return len(chunk_rows)


def recall_from_db(db_path: str, query: str, top_k: int) -> list:
    """
    Use the REAL RRFRetriever on the isolated test DB.
    """
    try:
        # We need a way to point RRFRetriever at our temp DB.
        # RRFRetriever constructor accepts graph_db / fts_db path overrides.
        retriever = RRFRetriever(graph_db=db_path, fts_db=db_path)
        raw_tuples = retriever.retrieve(query, top_k=top_k)

        # Resolve memory IDs to text
        memories = []
        if raw_tuples:
            conn = sqlite3.connect(db_path)
            places = ",".join("?" for _ in raw_tuples)
            ids = [mid for mid, _ in raw_tuples]
            rows = conn.execute(
                f"SELECT id, text, who FROM memory_nodes WHERE id IN ({places})", ids
            ).fetchall()
            conn.close()
            id_to_text = {r[0]: r[1] for r in rows}
            id_to_who = {r[0]: r[2] for r in rows}
            for mem_id, score in raw_tuples:
                text = id_to_text.get(mem_id, "")
                who = id_to_who.get(mem_id, "unknown")
                memories.append(f"[{who}] {text}")

        return memories
    except Exception as e:
        print(f"  RRF recall error: {e}", file=sys.stderr)
        # Fallback: direct vector search
        try:
            q_emb = embed(query)
            q_blob = struct.pack(f"{EMBEDDING_DIM}f", *q_emb)
            conn = sqlite3.connect(db_path)
            rows = conn.execute(
                "SELECT m.text, m.who FROM memories_vec v JOIN memory_nodes m ON m.id = v.memory_id "
                "WHERE v.embedding MATCH ? ORDER BY v.distance LIMIT ?",
                (q_blob, top_k),
            ).fetchall()
            conn.close()
            return [f"[{who}] {text}" for text, who in rows]
        except Exception as e2:
            print(f"  Fallback recall error: {e2}", file=sys.stderr)
            return []


def llm_answer(question: str, memories: list) -> str:
    """Answer using local Ollama (gemma4 on ddorta)."""
    import urllib.request
    memory_block = "\n".join(memories) if memories else "(no relevant memories)"
    prompt = (
        "You are a memory assistant. Answer the question using ONLY the memories provided.\n"
        "Rules:\n"
        "- Answer with the specific fact only (e.g. 'Business Administration', '45 minutes', 'Walmart')\n"
        "- No full sentences, no 'The answer is', no 'Based on the memories'\n"
        "- If the answer isn't in the memories, respond: I don't know\n\n"
        f"Memories:\n{memory_block}\n\n"
        f"Question: {question}\n"
        f"Answer:"
    )
    url = f"{LLM_BASE}/chat/completions"
    payload = json.dumps({
        "model": LLM_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "max_tokens": 64,
        "temperature": 0.1,
    }).encode()
    req = urllib.request.Request(
        url, data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode())
        return data["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"  LLM error: {e}", file=sys.stderr)
        return "I don't know"


def normalize(text: str) -> str:
    """Strip articles/filler for scoring."""
    _FILLER = re.compile(r'\b(a|an|the|and|or|but|is|are|was|were|in|on|at|to|for|of|with|by|from)\b', re.I)
    text = _FILLER.sub("", text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def score_answer(predicted: str, gold: str) -> dict:
    p_raw, g_raw = predicted.lower().strip(), gold.lower().strip()
    exact    = p_raw == g_raw
    contains = g_raw in p_raw

    pn, gn = normalize(predicted), normalize(gold)
    pt = set(pn.split()); gt = set(gn.split())
    if gt:
        prec = len(pt & gt) / len(pt) if pt else 0
        rec  = len(pt & gt) / len(gt)
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    else:
        f1 = 1.0 if not pt else 0.0

    fuzzy = difflib.SequenceMatcher(None, pn, gn).ratio()
    passed = exact or contains or f1 >= 0.5 or fuzzy >= 0.7

    return {"exact": exact, "contains": contains,
            "fuzzy": round(fuzzy, 3), "f1": round(f1, 3), "pass": passed}


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",   default="data/longmemeval_s_cleaned.json")
    parser.add_argument("--limit",  type=int, default=50)
    parser.add_argument("--top-k",  type=int, default=TOP_K_DEFAULT)
    parser.add_argument("--output", default="results_v4_50.json")
    args = parser.parse_args()

    items = json.load(open(args.data))
    if args.limit:
        items = items[:args.limit]

    print(f"LongMemEval v4 | {len(items)} items | embed=nomic-embed-text/ollama ({EMBEDDING_DIM}d) | "
          f"llm={LLM_MODEL} | top_k={args.top_k} | retrieval=RRF(5-signal)")

    results = []
    tmpdir  = tempfile.mkdtemp(prefix="nima_bench_v4_")
    t_start = time.time()

    try:
        for i, item in enumerate(items):
            item_id  = item.get("question_id", str(i))
            question = item.get("question", "")
            gold     = item.get("answer", "")
            q_type   = item.get("question_type", "unknown")
            sessions = item.get("haystack_sessions", [])

            db_path = os.path.join(tmpdir, f"{i}.db")
            n_chunks = ingest_into_db(db_path, sessions)
            memories  = recall_from_db(db_path, question, args.top_k)
            predicted = llm_answer(question, memories)
            scores    = score_answer(predicted, gold)

            results.append({
                "item_id": item_id, "question": question, "gold": gold,
                "predicted": predicted, "question_type": q_type,
                "chunks_ingested": n_chunks, "memories_recalled": len(memories),
                **scores,
            })

            elapsed = time.time() - t_start
            rate    = (i + 1) / elapsed
            eta     = (len(items) - i - 1) / rate if rate > 0 else 0
            flag    = "✅" if scores["pass"] else "❌"
            print(f"  [{i+1:>3}/{len(items)}] {flag} f1={scores['f1']:.2f}  "
                  f"{q_type[:16]:16s}  {question[:45]}  [eta {eta/60:.1f}m]")

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    # Print summary
    n_pass = sum(1 for r in results if r["pass"])
    n_total = len(results)
    avg_f1 = sum(r["f1"] for r in results) / n_total if n_total else 0

    print(f"\n{'='*60}")
    print(f"LongMemEval v4 Results ({n_total} items)")
    print(f"  Pass@{args.top_k}:  {n_pass}/{n_total} = {n_pass/n_total*100:.1f}%")
    print(f"  Mean F1:   {avg_f1:.3f}")
    print(f"  Total time: {time.time()-t_start:.0f}s")
    print(f"{'='*60}")
    print(f"\nSaved → {args.output}")


if __name__ == "__main__":
    main()
