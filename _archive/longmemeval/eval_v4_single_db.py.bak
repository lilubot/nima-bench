#!/usr/bin/env python3
"""
LongMemEval v4b — Single shared DB approach.
Uses one isolated benchmark DB for all items, cleaned between queries.
Avoids the memory overhead of 50 separate sqlite-vec instances.
"""
import sys, os, json, time, argparse, difflib, re, tempfile, struct, sqlite3

sys.path.insert(0, os.path.expanduser('~/.openclaw/workspace/nima-core'))
from nima_core.embeddings import embed, embed_batch, EMBEDDING_DIM
from nima_core.cognition.rrf_retriever import RRFRetriever

LLM_MODEL = os.environ.get("NIMA_LLM_MODEL", "ministral-3:8b-cloud")
LLM_BASE = os.environ.get("NIMA_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
TOP_K = 20
MAX_CHUNK_LEN = 400
MIN_CHUNK_LEN = 30

def create_benchmark_db(db_path: str) -> None:
    """Create isolated benchmark DB with NIMA 4.0 schema."""
    import sqlite_vec
    db = sqlite3.connect(db_path)
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.enable_load_extension(False)
    
    db.executescript("""
    CREATE TABLE IF NOT EXISTS memory_nodes (
        id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp INTEGER, layer TEXT,
        text TEXT, summary TEXT, who TEXT DEFAULT 'unknown', session_key TEXT,
        turn_id TEXT, fe_score REAL DEFAULT 0.5, strength REAL DEFAULT 1.0,
        is_ghost INTEGER DEFAULT 0, embedding BLOB
    );
    CREATE VIRTUAL TABLE memories_vec USING vec0(memory_id INTEGER PRIMARY KEY, embedding float[768]);
    """)
    db.commit()
    db.close()

def ingest_item(db_path: str, item_id: str, sessions: list) -> int:
    """Ingest a single benchmark item into the shared DB."""
    import sqlite_vec
    db = sqlite3.connect(db_path)
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.enable_load_extension(False)
    
    texts, rows = [], []
    base_ts = int(time.time() * 1000)
    
    for s_idx, session in enumerate(sessions):
        for t_idx, turn in enumerate(session):
            content = turn.get("content", "").strip()
            if not content:
                continue
            role = turn.get("role", "user")
            who = "self" if role == "assistant" else "user"
            layer = "output" if role == "assistant" else "input"
            
            import re
            sentences = re.split(r'(?<=[.!?])\s+', content)
            chunks, buf = [], ""
            for s in sentences:
                combined = (buf + ' ' + s).strip() if buf else s
                if len(combined) > MAX_CHUNK_LEN:
                    if buf:
                        chunks.append(buf)
                    buf = s
                else:
                    buf = combined
            if buf and len(buf) >= MIN_CHUNK_LEN:
                chunks.append(buf)
            if not chunks:
                chunks = [content[:MAX_CHUNK_LEN]]
            
            for c_idx, chunk in enumerate(chunks):
                ts = base_ts + s_idx * 100000 + t_idx * 1000 + c_idx
                texts.append(chunk)
                rows.append((ts, layer, chunk, chunk[:200], who, item_id, f"{item_id}_{t_idx}"))
    
    if not texts:
        db.close()
        return 0
    
    embeddings = embed_batch(texts)
    for (ts, layer, text, summary, who, session_key, turn_id), emb in zip(rows, embeddings):
        blob = struct.pack(f"{EMBEDDING_DIM}f", *emb)
        cur = db.execute(
            "INSERT INTO memory_nodes (timestamp, layer, text, summary, who, session_key, turn_id, fe_score, embedding) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, 0.6, ?)",
            (ts, layer, text, summary, who, session_key, turn_id, blob)
        )
        db.execute("INSERT INTO memories_vec (memory_id, embedding) VALUES (?, ?)", (cur.lastrowid, blob))
    
    db.commit()
    db.close()
    return len(texts)

def clear_item(db_path: str, item_id: str) -> None:
    """Remove memories for this item to prepare for next."""
    import sqlite_vec
    db = sqlite3.connect(db_path)
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.enable_load_extension(False)
    ids = [r[0] for r in db.execute("SELECT id FROM memory_nodes WHERE session_key = ?", (item_id,)).fetchall()]
    if ids:
        placeholders = ','.join('?' * len(ids))
        db.execute(f"DELETE FROM memories_vec WHERE memory_id IN ({placeholders})", ids)
        db.execute(f"DELETE FROM memory_nodes WHERE id IN ({placeholders})", ids)
        db.commit()
    db.close()

def recall(db_path: str, query: str, top_k: int) -> list:
    """Use RRFRetriever on the shared DB."""
    retriever = RRFRetriever(graph_db=db_path, fts_db=db_path)
    raw = retriever.retrieve(query, top_k=top_k)
    if not raw:
        return []
    db = sqlite3.connect(db_path)
    ids = [mid for mid, _ in raw]
    placeholders = ','.join('?' * len(ids))
    rows = db.execute(f"SELECT id, text, who FROM memory_nodes WHERE id IN ({placeholders})", ids).fetchall()
    db.close()
    id_map = {r[0]: (r[1], r[2]) for r in rows}
    return [f"[{id_map.get(mid, ('', 'unknown'))[1]}] {id_map.get(mid, ('', ''))[0]}" for mid, _ in raw if mid in id_map]

def llm_answer(question: str, memories: list) -> str:
    import urllib.request
    memory_block = "\n".join(memories) if memories else "(no relevant memories)"
    prompt = ("Answer using ONLY the memories. Be brief (fact only).\n\n"
              f"Memories:\n{memory_block}\n\nQuestion: {question}\nAnswer:")
    try:
        req = urllib.request.Request(
            f"{LLM_BASE}/chat/completions",
            data=json.dumps({"model": LLM_MODEL, "messages": [{"role": "user", "content": prompt}],
                           "stream": False, "max_tokens": 64, "temperature": 0.1}).encode(),
            headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode())["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return "I don't know"

def score(pred: str, gold: str) -> dict:
    p, g = pred.lower().strip(), gold.lower().strip()
    exact, contains = p == g, g in p
    pn = re.sub(r'\b(a|an|the|and|or|but|is|are|was|were|in|on|at|to|for|of|with|by|from)\b', '', p)
    gn = re.sub(r'\b(a|an|the|and|or|but|is|are|was|were|in|on|at|to|for|of|with|by|from)\b', '', g)
    pt, gt = set(pn.split()), set(gn.split())
    f1 = 2 * len(pt & gt) / (len(pt) + len(gt)) if pt or gt else 0.0
    fuzzy = difflib.SequenceMatcher(None, pn, gn).ratio()
    return {"exact": exact, "contains": contains, "fuzzy": round(fuzzy, 3), "f1": round(f1, 3), "pass": exact or contains or f1 >= 0.5 or fuzzy >= 0.7}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/longmemeval_s_cleaned.json")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--output", default="results_v4b_50.json")
    args = parser.parse_args()

    items = json.load(open(args.data))[:args.limit]
    print(f"LongMemEval v4b | {len(items)} items | {LLM_MODEL} | RRF(5-signal)")

    db_path = tempfile.mktemp(suffix="_nima_bench.db")
    create_benchmark_db(db_path)
    
    results, t_start = [], time.time()
    for i, item in enumerate(items):
        qid, question, gold, qtype = item.get("question_id", str(i)), item.get("question", ""), item.get("answer", ""), item.get("question_type", "unknown")
        sessions = item.get("haystack_sessions", [])
        
        n_chunks = ingest_item(db_path, qid, sessions)
        memories = recall(db_path, question, TOP_K)
        predicted = llm_answer(question, memories)
        scores = score(predicted, gold)
        
        results.append({"item_id": qid, "question": question, "gold": gold, "predicted": predicted,
                       "question_type": qtype, "chunks_ingested": n_chunks, "memories_recalled": len(memories), **scores})
        
        # Don't clear — accumulate for realistic corpus size
        
        elapsed = time.time() - t_start
        eta = (len(items) - i - 1) * (elapsed / (i + 1)) / 60 if i > 0 else 0
        print(f"  [{i+1:>3}/{len(items)}] {'✅' if scores['pass'] else '❌'} f1={scores['f1']:.2f} {qtype[:16]:16s} {question[:40]:40s} [eta {eta:.1f}m]")

    os.remove(db_path)
    json.dump(results, open(args.output, "w"), indent=2)
    
    n_pass = sum(r["pass"] for r in results)
    print(f"\n{'='*50}\nPass@{TOP_K}: {n_pass}/{len(results)} = {n_pass/len(results)*100:.1f}%\nMean F1: {sum(r['f1'] for r in results)/len(results):.3f}\nTime: {time.time()-t_start:.0f}s\nSaved: {args.output}")

if __name__ == "__main__":
    main()
