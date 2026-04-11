#!/usr/bin/env python3
"""
Quick recall-only eval — no LLM, just check if gold answer is in retrieved memories.
Uses nima_core.embeddings (nomic-embed-text via Ollama, 768-dim).
"""
import sys, os, json, time, tempfile, shutil, re
sys.path.insert(0, os.path.expanduser('~/.openclaw/workspace/nima-core'))
import real_ladybug as lb
from nima_core.embeddings import EMBEDDING_DIM
from embed_utils import embed_texts_safe

# Ollama/nomic-embed-text: 768 dimensions
EMBED_DIM = EMBEDDING_DIM  # 768 from nima_core.embeddings

def create_db(path):
    if os.path.exists(path): os.remove(path)
    db = lb.Database(path)
    conn = lb.Connection(db)
    conn.execute(f"""
        CREATE NODE TABLE MemoryNode (
            id SERIAL, timestamp INT64, layer STRING, text STRING, who STRING,
            session_idx INT64, turn_idx INT64, embedding FLOAT[{EMBED_DIM}], PRIMARY KEY (id)
        )
    """)
    conn.close(); db.close()

def ingest(db_path, sessions):
    texts, metas = [], []
    for s_idx, session in enumerate(sessions):
        for t_idx, turn in enumerate(session):
            text = turn.get("content", "").strip()
            if not text: continue
            role = turn.get("role", "user")
            # Truncate very long texts to avoid Ollama embed errors
            texts.append(text)
            metas.append({
                "text": text, "who": "self" if role == "assistant" else "user",
                "layer": "output" if role == "assistant" else "input",
                "s_idx": s_idx, "t_idx": t_idx,
                "ts": int(time.time() * 1000) + s_idx * 100000 + t_idx * 1000
            })
    if not texts: return 0

    # Batch embed to avoid Ollama payload limits
    # Embed with robust error handling
    embs = embed_texts_safe(texts)

    db = lb.Database(db_path)
    conn = lb.Connection(db)
    for m, emb in zip(metas, embs):
        conn.execute(
            "CREATE (n:MemoryNode {timestamp: $ts, layer: $layer, text: $text, who: $who, session_idx: $si, turn_idx: $ti, embedding: $emb})",
            {"ts": m["ts"], "layer": m["layer"], "text": m["text"], "who": m["who"], "si": m["s_idx"], "ti": m["t_idx"], "emb": emb}
        )
    conn.close(); db.close()
    return len(texts)

def build_index(db_path):
    db = lb.Database(db_path)
    conn = lb.Connection(db)
    try:
        conn.execute("LOAD VECTOR")
        conn.execute("CALL CREATE_VECTOR_INDEX('MemoryNode', 'embedding_idx', 'embedding')")
    except Exception as e:
        print(f"  index error: {e}")
    conn.close(); db.close()

def recall(db_path, query, top_k=20):
    q_emb = embed_texts_safe([query])[0]
    db = lb.Database(db_path)
    conn = lb.Connection(db)
    conn.execute("LOAD VECTOR")
    rows = conn.execute(
        "CALL QUERY_VECTOR_INDEX('MemoryNode', 'embedding_idx', $emb, $k) RETURN node.text, node.who",
        {"emb": q_emb, "k": top_k}
    ).get_as_df()
    texts = [row['node.text'] for _, row in rows.iterrows()]
    conn.close(); db.close()
    return texts

def score(gold, memories):
    # Handle integer or non-string gold answers
    g = str(gold).lower()
    # Check exact containment
    for m in memories:
        if g in m.lower():
            return True, 1.0, "contains"
    # Check word overlap
    g_words = set(g.split())
    best_f1 = 0
    for m in memories:
        m_words = set(m.lower().split())
        if g_words and m_words:
            prec = len(g_words & m_words) / len(m_words)
            rec = len(g_words & m_words) / len(g_words)
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
            best_f1 = max(best_f1, f1)
    return best_f1 >= 0.5, best_f1, "f1"

def main():
    import argparse
    parser = argparse.ArgumentParser(description="NIMA recall-only benchmark")
    parser.add_argument("--limit", type=int, default=0, help="Number of items to test (0=all 500)")
    parser.add_argument("--quiet", action="store_true", help="Only print summary")
    args = parser.parse_args()

    data = json.load(open("data/longmemeval_s_cleaned.json"))
    if args.limit > 0:
        data = data[:args.limit]

    tmpdir = tempfile.mkdtemp()
    passed = total = 0
    if not args.quiet:
        print(f"Recall-only eval (no LLM) — {len(data)} items | top_k=20 | embed=nomic-embed-text")

    for i, item in enumerate(data):
        try:
            q, gold = item["question"], item["answer"]
            db_path = os.path.join(tmpdir, f"{i}.lbug")
            create_db(db_path)
            n = ingest(db_path, item["haystack_sessions"])
            build_index(db_path)
            memories = recall(db_path, q, 20)
            ok, f1, method = score(gold, memories)
            if not args.quiet:
                flag = "✅" if ok else "❌"
                gold_str = str(gold)[:30]
                print(f"  [{i+1}/{len(data)}] {flag} {method}={f1:.2f} | {q[:50]}... | Gold: {gold_str}")
            if ok: passed += 1
            total += 1
        except Exception as e:
            if not args.quiet:
                print(f"  [{i+1}/{len(data)}] ❌ ERROR: {e}")
            total += 1

    shutil.rmtree(tmpdir)
    pct = passed/total*100 if total > 0 else 0
    print(f"\nRecall Pass@20: {passed}/{total} = {pct:.1f}%")
    # Emit machine-parseable summary for autoresearch
    print(f"METRIC recall_pass={passed} total={total} pct={pct:.2f}")

if __name__ == "__main__":
    main()
