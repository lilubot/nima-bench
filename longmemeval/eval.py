#!/usr/bin/env python3
"""
LongMemEval evaluation harness for NIMA.

Pipeline:
  1. Ingest haystack sessions → LadybugDB with Voyage embeddings
  2. Recall via vector similarity (same as production)
  3. LLM answer generation (Anthropic Haiku)
  4. Score vs gold answer

Usage:
    python eval.py --limit 50 --output results.json
"""
import sys, os, json, time, argparse, difflib, tempfile, shutil, math

# ── Config ──────────────────────────────────────────────────────────────────
LLM_PROVIDER  = os.environ.get("NIMA_LLM_PROVIDER", "anthropic")
LLM_KEY       = os.environ.get("NIMA_LLM_API_KEY", os.environ.get("ANTHROPIC_API_KEY", ""))
LLM_BASE      = os.environ.get("NIMA_LLM_BASE_URL", "https://api.anthropic.com")
LLM_MODEL     = os.environ.get("NIMA_LLM_MODEL", "claude-haiku-4-5")
VOYAGE_KEY    = os.environ.get("VOYAGE_API_KEY", "")
EMBED_MODEL   = os.environ.get("NIMA_EMBED_MODEL", "voyage-3-lite")
EMBED_BATCH   = int(os.environ.get("NIMA_EMBED_BATCH", "64"))
TOP_K_DEFAULT = 10

# ── real_ladybug import ─────────────────────────────────────────────────────
try:
    import real_ladybug as lb
except ImportError:
    import glob as _glob
    _venv = os.path.expanduser("~/.openclaw/workspace/.venv/lib")
    for _c in sorted(_glob.glob(os.path.join(_venv, "python3*/site-packages")), reverse=True):
        sys.path.insert(0, _c)
    import real_ladybug as lb

# ── Voyage embeddings ───────────────────────────────────────────────────────
_voyage_client = None
def get_voyage():
    global _voyage_client
    if _voyage_client is None:
        import voyageai
        _voyage_client = voyageai.Client(api_key=VOYAGE_KEY)
    return _voyage_client

def embed_texts(texts: list, input_type: str = "document") -> list:
    """Batch embed texts with Voyage. Returns list of embedding vectors."""
    vc = get_voyage()
    all_embeddings = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = texts[i:i+EMBED_BATCH]
        result = vc.embed(batch, model=EMBED_MODEL, input_type=input_type)
        all_embeddings.extend(result.embeddings)
    return all_embeddings

# ── DB setup with vector column ─────────────────────────────────────────────
EMBED_DIM = 512  # voyage-3-lite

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
    """Build HNSW vector index after all nodes are inserted."""
    db = lb.Database(db_path)
    conn = lb.Connection(db)
    try:
        conn.execute("LOAD VECTOR")
        conn.execute("CALL CREATE_VECTOR_INDEX('MemoryNode', 'embedding_idx', 'embedding')")
    except Exception as e:
        print(f"  index build warning: {e}", file=sys.stderr)
    finally:
        conn.close()
        db.close()


def ingest_sessions(db_path: str, sessions: list, item_id: str) -> int:
    """Ingest all turns with Voyage embeddings."""
    # Collect all turns first for batch embedding
    turns = []
    for s_idx, session in enumerate(sessions):
        for t_idx, turn in enumerate(session):
            content = turn.get("content", "").strip()
            if not content:
                continue
            role = turn.get("role", "user")
            turns.append({
                "text": content,
                "who": "self" if role == "assistant" else "user",
                "layer": "output" if role == "assistant" else "input",
                "s_idx": s_idx,
                "t_idx": t_idx,
                "ts": int(time.time() * 1000) + s_idx * 100000 + t_idx * 1000,
            })

    if not turns:
        return 0

    # Batch embed all turns
    texts = [t["text"] for t in turns]
    try:
        embeddings = embed_texts(texts, input_type="document")
    except Exception as e:
        print(f"  embedding failed: {e} — using zero vectors", file=sys.stderr)
        embeddings = [[0.0] * EMBED_DIM] * len(texts)

    # Write to DB
    db = lb.Database(db_path)
    conn = lb.Connection(db)
    try:
        conn.execute("LOAD VECTOR")
    except Exception:
        pass

    for turn, emb in zip(turns, embeddings):
        emb_str = "[" + ",".join(f"{v:.6f}" for v in emb) + "]"
        conn.execute(
            f"CREATE (n:MemoryNode {{timestamp: $ts, layer: $layer, text: $text, "
            f"who: $who, session_idx: $si, turn_idx: $ti, embedding: {emb_str}}})",
            {"ts": turn["ts"], "layer": turn["layer"], "text": turn["text"],
             "who": turn["who"], "si": turn["s_idx"], "ti": turn["t_idx"]}
        )

    conn.close()
    db.close()
    return len(turns)


# ── Vector recall ────────────────────────────────────────────────────────────
def recall_from_db(db_path: str, query: str, top_k: int = TOP_K_DEFAULT) -> list:
    """Vector similarity recall via HNSW index — same as production."""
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
        # Fallback: recency scan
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


# ── LLM answer generation ────────────────────────────────────────────────────
def llm_answer(question: str, memories: list) -> str:
    memory_block = "\n".join(memories) if memories else "(no relevant memories found)"
    prompt = (
        f"You are answering a question based on conversation history.\n\n"
        f"Relevant memories:\n{memory_block}\n\n"
        f"Question: {question}\n\n"
        f"Answer concisely and directly. If the answer is not in the memories, say 'I don't know'."
    )
    try:
        if LLM_PROVIDER == "anthropic":
            import anthropic
            client = anthropic.Anthropic(api_key=LLM_KEY)
            resp = client.messages.create(
                model=LLM_MODEL, max_tokens=200,
                messages=[{"role": "user", "content": prompt}]
            )
            return resp.content[0].text.strip()
        else:
            from openai import OpenAI
            client = OpenAI(api_key=LLM_KEY, base_url=LLM_BASE)
            resp = client.chat.completions.create(
                model=LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200, temperature=0.0,
            )
            return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"ERROR: {e}"


# ── Scoring ──────────────────────────────────────────────────────────────────
def score_answer(predicted: str, gold: str) -> dict:
    p, g = predicted.lower().strip(), gold.lower().strip()
    exact    = p == g
    contains = g in p
    fuzzy    = difflib.SequenceMatcher(None, p, g).ratio()
    pt = set(p.split()); gt = set(g.split())
    if gt:
        prec = len(pt & gt) / len(pt) if pt else 0
        rec  = len(pt & gt) / len(gt)
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    else:
        f1 = 0.0
    return {"exact": exact, "contains": contains, "fuzzy": round(fuzzy, 3),
            "f1": round(f1, 3), "pass": contains or f1 >= 0.5}


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",   default="data/longmemeval_s_cleaned.json")
    parser.add_argument("--limit",  type=int, default=50)
    parser.add_argument("--top-k",  type=int, default=TOP_K_DEFAULT)
    parser.add_argument("--output", default="results.json")
    args = parser.parse_args()

    if not VOYAGE_KEY:
        print("ERROR: VOYAGE_API_KEY not set", file=sys.stderr)
        sys.exit(1)

    items = json.load(open(args.data))
    if args.limit:
        items = items[:args.limit]

    print(f"LongMemEval | {len(items)} items | embed={EMBED_MODEL} | llm={LLM_MODEL} | top_k={args.top_k}")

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
            n_turns = ingest_sessions(db_path, sessions, item_id)
            build_vector_index(db_path)

            memories  = recall_from_db(db_path, question, args.top_k)
            predicted = llm_answer(question, memories)
            scores    = score_answer(predicted, gold)

            results.append({
                "item_id": item_id, "question": question, "gold": gold,
                "predicted": predicted, "question_type": q_type,
                "turns_ingested": n_turns, "memories_recalled": len(memories),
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
    print(f"Saved → {args.output}  ({time.time()-t_start:.0f}s)")


if __name__ == "__main__":
    main()
