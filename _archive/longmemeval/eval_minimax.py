#!/usr/bin/env python3
"""LongMemEval eval using MiniMax for LLM + Voyage for embeddings."""
import sys, os, json, time, argparse, difflib, re, tempfile, shutil

LLM_KEY       = os.environ.get("MINIMAX_API_KEY", "")
LLM_BASE      = "https://api.minimax.io"
LLM_MODEL     = os.environ.get("MINIMAX_MODEL", "MiniMax-M2.7")
VOYAGE_KEY    = os.environ.get("VOYAGE_API_KEY", "")
EMBED_MODEL   = "voyage-3-lite"
EMBED_BATCH   = 128
TOP_K_DEFAULT = 20

import real_ladybug as lb
from voyageai import Client as VoyageClient
vc = VoyageClient(api_key=VOYAGE_KEY)
EMBED_DIM = 512

def create_db(path):
    if os.path.exists(path): os.remove(path)
    db = lb.Database(path)
    conn = lb.Connection(db)
    conn.execute(f"CREATE NODE TABLE MemoryNode (id SERIAL, timestamp INT64, layer STRING, text STRING, who STRING, session_idx INT64, turn_idx INT64, embedding FLOAT[{EMBED_DIM}], PRIMARY KEY (id))")
    conn.close(); db.close()

def ingest(db_path, sessions):
    texts, metas = [], []
    for s_idx, session in enumerate(sessions):
        for t_idx, turn in enumerate(session):
            text = turn.get("content", "").strip()
            if not text: continue
            role = turn.get("role", "user")
            texts.append(text)
            metas.append({"text": text, "who": "self" if role == "assistant" else "user", "layer": "output" if role == "assistant" else "input", "s_idx": s_idx, "t_idx": t_idx, "ts": int(time.time() * 1000) + s_idx * 100000 + t_idx * 1000})
    if not texts: return 0
    embs = vc.embed(texts, model=EMBED_MODEL, input_type="document").embeddings
    db = lb.Database(db_path)
    conn = lb.Connection(db)
    for m, emb in zip(metas, embs):
        conn.execute("CREATE (n:MemoryNode {timestamp: $ts, layer: $layer, text: $text, who: $who, session_idx: $si, turn_idx: $ti, embedding: $emb})", {"ts": m["ts"], "layer": m["layer"], "text": m["text"], "who": m["who"], "si": m["s_idx"], "ti": m["t_idx"], "emb": emb})
    conn.close(); db.close()
    return len(texts)

def build_index(db_path):
    db = lb.Database(db_path)
    conn = lb.Connection(db)
    try:
        conn.execute("LOAD VECTOR")
        conn.execute("CALL CREATE_VECTOR_INDEX('MemoryNode', 'embedding_idx', 'embedding')")
    except Exception as e:
        print(f"  index warning: {e}", file=sys.stderr)
    conn.close(); db.close()

def recall(db_path, query, top_k=20):
    q_emb = vc.embed([query], model=EMBED_MODEL, input_type="query").embeddings[0]
    db = lb.Database(db_path)
    conn = lb.Connection(db)
    conn.execute("LOAD VECTOR")
    rows = conn.execute("CALL QUERY_VECTOR_INDEX('MemoryNode', 'embedding_idx', $emb, $k) RETURN node.text, node.who", {"emb": q_emb, "k": top_k}).get_as_df()
    texts = [f"[{row['node.who']}] {row['node.text']}" for _, row in rows.iterrows()]
    conn.close(); db.close()
    return texts

def strip_thinking(text):
    """Remove <think> blocks from MiniMax output."""
    import re
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()
    return text

def llm_minimax(question, memories):
    memory_block = "\n".join(memories) if memories else "(no memories)"
    prompt = f"Answer the question using ONLY the memories. Answer with just the specific fact. No filler.\n\nMemories:\n{memory_block}\n\nQuestion: {question}\nAnswer:"
    import requests
    headers = {"Authorization": f"Bearer {LLM_KEY}", "Content-Type": "application/json"}
    payload = {
        "model": LLM_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 100,
        "temperature": 0.0
    }
    try:
        resp = requests.post(f"{LLM_BASE}/v1/chat/completions", headers=headers, json=payload, timeout=30)
        data = resp.json()
        if "choices" in data:
            return data["choices"][0]["message"]["content"].strip()
        return f"ERROR: {data.get('error', data)}"
    except Exception as e:
        return f"ERROR: {e}"

_FILLER = re.compile(r'\b(the|a|an|is|was|are|were|i|my|me|it|its|this|that|of|in|at|on|to|for|with|about|from|by|have|has|had|be|been|am|will|would|could|should|did|do|does)\b', re.I)
def normalize(text):
    text = text.lower().strip().rstrip(".")
    text = _FILLER.sub("", text)
    return re.sub(r'\s+', ' ', text).strip()

def score_answer(predicted, gold):
    p_raw, g_raw = predicted.lower().strip(), gold.lower().strip()
    exact = p_raw == g_raw
    contains = g_raw in p_raw
    pn, gn = normalize(predicted), normalize(gold)
    pt, gt = set(pn.split()), set(gn.split())
    if gt:
        prec = len(pt & gt) / len(pt) if pt else 0
        rec = len(pt & gt) / len(gt)
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    else:
        f1 = 1.0 if not pt else 0.0
    fuzzy = difflib.SequenceMatcher(None, pn, gn).ratio()
    passed = exact or contains or f1 >= 0.5 or fuzzy >= 0.7
    return {"exact": exact, "contains": contains, "fuzzy": round(fuzzy, 3), "f1": round(f1, 3), "pass": passed}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/longmemeval_s_cleaned.json")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--top-k", type=int, default=TOP_K_DEFAULT)
    parser.add_argument("--output", default="results_minimax.json")
    args = parser.parse_args()

    if not VOYAGE_KEY or not LLM_KEY:
        print("ERROR: VOYAGE_API_KEY and MINIMAX_API_KEY required", file=sys.stderr)
        sys.exit(1)

    items = json.load(open(args.data))[:args.limit]
    print(f"LongMemEval | MiniMax LLM | Voyage Embed | top_k={args.top_k}")

    results = []
    tmpdir = tempfile.mkdtemp(prefix="nima_bench_")
    t_start = time.time()

    try:
        for i, item in enumerate(items):
            item_id, question, gold = item.get("question_id", str(i)), item.get("question", ""), item.get("answer", "")
            q_type = item.get("question_type", "unknown")
            sessions = item.get("haystack_sessions", [])

            db_path = os.path.join(tmpdir, f"{i}.lbug")
            create_db(db_path)
            n = ingest(db_path, sessions)
            build_index(db_path)

            memories = recall(db_path, question, args.top_k)
            predicted = llm_minimax(question, memories)
            scores = score_answer(predicted, gold)

            results.append({"item_id": item_id, "question": question, "gold": gold, "predicted": predicted,
                "question_type": q_type, "turns_ingested": n, "memories_recalled": len(memories), **scores})

            elapsed = time.time() - t_start
            rate = (i + 1) / elapsed
            eta = (len(items) - i - 1) / rate if rate > 0 else 0
            flag = "✅" if scores["pass"] else "❌"
            print(f"  [{i+1:>3}/{len(items)}] {flag} f1={scores['f1']:.2f}  {q_type[:16]:16s}  {question[:45]}  [eta {eta/60:.1f}m]")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    passed = sum(1 for r in results if r["pass"])
    print(f"\n{'='*60}")
    print(f"  Pass rate: {passed}/{len(results)} = {passed/len(results)*100:.1f}%")
    print(f"  Supermemory: 81.6%  |  NIMA: {passed/len(results)*100:.1f}%")
    print(f"{'='*60}")
    print(f"\nSaved → {args.output}  ({time.time()-t_start:.0f}s)")

if __name__ == "__main__":
    main()
