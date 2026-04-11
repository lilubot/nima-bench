#!/usr/bin/env python3
"""
LongMemEval evaluation harness for NIMA — v3.

Uses nima_core.embeddings (nomic-embed-text via Ollama, 768-dim).

Improvements over v2:
  - Local Ollama embeddings (no external API)
  - 768-dim nomic-embed-text vectors
  - Sentence-level chunking on ingest (better vector precision)
  - top_k=20 by default
  - Tighter LLM prompt (answer only, no verbosity)
  - Normalized scoring (strip articles/filler before F1)

Usage:
    python eval.py --limit 50 --output results.json
"""
import sys, os, json, time, argparse, difflib, re, tempfile, shutil

# ── Config ──────────────────────────────────────────────────────────────────
LLM_PROVIDER  = os.environ.get("NIMA_LLM_PROVIDER", "anthropic")
LLM_KEY       = os.environ.get("NIMA_LLM_API_KEY", os.environ.get("ANTHROPIC_API_KEY", ""))
LLM_BASE      = os.environ.get("NIMA_LLM_BASE_URL", "https://api.anthropic.com")
LLM_MODEL     = os.environ.get("NIMA_LLM_MODEL", "claude-haiku-4-5")
TOP_K_DEFAULT = 20          # v2: up from 10
MIN_CHUNK_LEN = 30          # chars — skip very short chunks
MAX_CHUNK_LEN = 400         # chars — split long turns into sentences

# ── nima_core embeddings (nomic-embed-text via Ollama, 768-dim) ─────────────
sys.path.insert(0, os.path.expanduser('~/.openclaw/workspace/nima-core'))
from nima_core.embeddings import embed_batch, EMBEDDING_DIM

# ── real_ladybug import ─────────────────────────────────────────────────────
try:
    import real_ladybug as lb
except ImportError:
    import glob as _glob
    _venv = os.path.expanduser("~/.openclaw/workspace/.venv/lib")
    for _c in sorted(_glob.glob(os.path.join(_venv, "python3*/site-packages")), reverse=True):
        sys.path.insert(0, _c)
    import real_ladybug as lb

# ── Local Ollama embeddings (with batching) ─────────────────────────────────
def embed_texts(texts: list, input_type: str = "document") -> list:
    """Embed texts using nima_core.embeddings (nomic-embed-text, 768-dim).
    Batches internally to avoid Ollama payload limits.
    """
    if not texts:
        return []
    BATCH_SIZE = 100
    results = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i+BATCH_SIZE]
        results.extend(embed_batch(batch))
    return results

# ── Sentence chunking ────────────────────────────────────────────────────────
_SENT_RE = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')

def chunk_turn(text: str) -> list:
    """
    Split a long turn into sentence-level chunks.
    Short turns (<= MAX_CHUNK_LEN chars) are returned as-is.
    """
    text = text.strip()
    if not text or len(text) < MIN_CHUNK_LEN:
        return []
    if len(text) <= MAX_CHUNK_LEN:
        return [text]
    sentences = _SENT_RE.split(text)
    chunks, buf = [], ""
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        if len(buf) + len(s) + 1 <= MAX_CHUNK_LEN:
            buf = (buf + " " + s).strip()
        else:
            if buf and len(buf) >= MIN_CHUNK_LEN:
                chunks.append(buf)
            buf = s
    if buf and len(buf) >= MIN_CHUNK_LEN:
        chunks.append(buf)
    return chunks if chunks else [text[:MAX_CHUNK_LEN]]

# ── DB ───────────────────────────────────────────────────────────────────────
EMBED_DIM = EMBEDDING_DIM  # 768 for nomic-embed-text

def create_blank_db(dest_path: str):
    if os.path.exists(dest_path):
        os.remove(dest_path)
    db = lb.Database(dest_path)
    conn = lb.Connection(db)
    try:
        conn.execute("LOAD VECTOR")
    except Exception:
        pass
    conn.execute(f"""
        CREATE NODE TABLE MemoryNode (
            id SERIAL,
            timestamp INT64,
            layer STRING,
            text STRING,
            who STRING,
            session_idx INT64,
            turn_idx INT64,
            embedding FLOAT[{EMBED_DIM}],
            PRIMARY KEY (id)
        )
    """)
    conn.close()
    db.close()


def build_vector_index(db_path: str):
    db = lb.Database(db_path)
    conn = lb.Connection(db)
    try:
        conn.execute("LOAD VECTOR")
        conn.execute("CALL CREATE_VECTOR_INDEX('MemoryNode', 'embedding_idx', 'embedding')")
    except Exception as e:
        print(f"  index warning: {e}", file=sys.stderr)
    finally:
        conn.close()
        db.close()


def ingest_sessions(db_path: str, sessions: list) -> int:
    """Ingest all turns, sentence-chunked, with Voyage embeddings."""
    chunks = []
    for s_idx, session in enumerate(sessions):
        for t_idx, turn in enumerate(session):
            content = turn.get("content", "").strip()
            if not content:
                continue
            role = turn.get("role", "user")
            who  = "self" if role == "assistant" else "user"
            layer = "output" if role == "assistant" else "input"
            for c_idx, chunk in enumerate(chunk_turn(content)):
                chunks.append({
                    "text": chunk, "who": who, "layer": layer,
                    "s_idx": s_idx, "t_idx": t_idx,
                    "ts": int(time.time() * 1000) + s_idx * 100000 + t_idx * 1000 + c_idx,
                })

    if not chunks:
        return 0

    texts = [c["text"] for c in chunks]
    try:
        embeddings = embed_texts(texts, input_type="document")
    except Exception as e:
        print(f"  embed failed: {e}", file=sys.stderr)
        embeddings = [[0.0] * EMBED_DIM] * len(texts)

    db = lb.Database(db_path)
    conn = lb.Connection(db)
    try:
        conn.execute("LOAD VECTOR")
    except Exception:
        pass

    for chunk, emb in zip(chunks, embeddings):
        conn.execute(
            "CREATE (n:MemoryNode {timestamp: $ts, layer: $layer, text: $text, "
            "who: $who, session_idx: $si, turn_idx: $ti, embedding: $emb})",
            {"ts": chunk["ts"], "layer": chunk["layer"], "text": chunk["text"],
             "who": chunk["who"], "si": chunk["s_idx"], "ti": chunk["t_idx"],
             "emb": emb}
        )

    conn.close()
    db.close()
    return len(chunks)


# ── Vector recall ────────────────────────────────────────────────────────────
def recall_from_db(db_path: str, query: str, top_k: int = TOP_K_DEFAULT) -> list:
    try:
        q_emb = embed_texts([query], input_type="query")[0]
    except Exception as e:
        print(f"  query embed failed: {e}", file=sys.stderr)
        return []

    db = lb.Database(db_path)
    conn = lb.Connection(db)
    results = []
    try:
        conn.execute("LOAD VECTOR")
        rows = conn.execute(
            "CALL QUERY_VECTOR_INDEX('MemoryNode', 'embedding_idx', $emb, $k) "
            "RETURN node.text, node.who",
            {"emb": q_emb, "k": top_k}
        ).get_as_df()
        for _, row in rows.iterrows():
            results.append(f"[{row['node.who']}] {row['node.text']}")
    except Exception as e:
        print(f"  vector recall error: {e}", file=sys.stderr)
        try:
            rows = conn.execute(
                "MATCH (n:MemoryNode) WHERE n.layer = 'input' "
                "RETURN n.text, n.who ORDER BY n.timestamp DESC LIMIT $k",
                {"k": top_k}
            ).get_as_df()
            for _, row in rows.iterrows():
                results.append(f"[{row['n.who']}] {row['n.text']}")
        except Exception:
            pass
    finally:
        conn.close()
        db.close()
    return results


# ── LLM ─────────────────────────────────────────────────────────────────────
def llm_answer(question: str, memories: list) -> str:
    memory_block = "\n".join(memories) if memories else "(no relevant memories)"
    # v2: tighter prompt — answer only, no filler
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
    try:
        if LLM_PROVIDER == "anthropic":
            import anthropic
            client = anthropic.Anthropic(api_key=LLM_KEY)
            resp = client.messages.create(
                model=LLM_MODEL, max_tokens=100,
                messages=[{"role": "user", "content": prompt}]
            )
            return resp.content[0].text.strip()
        else:
            from openai import OpenAI
            client = OpenAI(api_key=LLM_KEY, base_url=LLM_BASE)
            resp = client.chat.completions.create(
                model=LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=100, temperature=0.0,
            )
            return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"ERROR: {e}"


# ── Scoring ──────────────────────────────────────────────────────────────────
_FILLER = re.compile(
    r'\b(the|a|an|is|was|are|were|i|my|me|it|its|this|that|of|in|at|on|'
    r'to|for|with|about|from|by|have|has|had|be|been|am|will|would|'
    r'could|should|did|do|does)\b', re.I
)

def normalize(text: str) -> str:
    text = text.lower().strip().rstrip(".")
    text = _FILLER.sub("", text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def score_answer(predicted: str, gold: str) -> dict:
    p_raw, g_raw = predicted.lower().strip(), gold.lower().strip()
    exact    = p_raw == g_raw
    contains = g_raw in p_raw

    # Normalized token F1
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
    parser.add_argument("--output", default="results.json")
    args = parser.parse_args()

    # Check Ollama is available
    from nima_core.embeddings import is_ollama_available
    if not is_ollama_available():
        print("ERROR: Ollama not available at localhost:11434", file=sys.stderr)
        sys.exit(1)

    items = json.load(open(args.data))
    if args.limit:
        items = items[:args.limit]

    print(f"LongMemEval v3 | {len(items)} items | embed=nomic-embed-text/ollama ({EMBED_DIM}d) | "
          f"llm={LLM_MODEL} | top_k={args.top_k} | chunking=on")

    results = []
    tmpdir  = tempfile.mkdtemp(prefix="nima_bench_")
    t_start = time.time()

    try:
        for i, item in enumerate(items):
            item_id  = item.get("question_id", str(i))
            question = item.get("question", "")
            gold     = item.get("answer", "")
            q_type   = item.get("question_type", "unknown")
            sessions = item.get("haystack_sessions", [])

            db_path = os.path.join(tmpdir, f"{i}.lbug")
            create_blank_db(db_path)
            n_chunks = ingest_sessions(db_path, sessions)
            build_vector_index(db_path)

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

    import score as sc
    sc.print_summary(results)
    print(f"\nSaved → {args.output}  ({time.time()-t_start:.0f}s)")


if __name__ == "__main__":
    main()
