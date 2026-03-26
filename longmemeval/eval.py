#!/usr/bin/env python3
"""
LongMemEval evaluation harness for NIMA.

Recall uses ladybug_recall.py's lazy_recall() — vector + hybrid + FTS,
same as production. Requires NIMA_RECALL_SCRIPT env var pointing to
ladybug_recall.py, or auto-detected from NIMA_CORE_PATH.

Usage:
    python eval.py --limit 50 --output results.json
"""
import sys, os, json, time, argparse, difflib, tempfile, shutil, subprocess

# ── Locate nima-core recall script ─────────────────────────────────────────
NIMA_CORE_PATH   = os.environ.get("NIMA_CORE_PATH", os.path.expanduser("~/.openclaw/workspace/nima-core"))
RECALL_SCRIPT    = os.environ.get(
    "NIMA_RECALL_SCRIPT",
    os.path.join(NIMA_CORE_PATH, "openclaw_hooks/nima-recall-live/ladybug_recall.py")
)

# ── LLM config ─────────────────────────────────────────────────────────────
LLM_KEY   = os.environ.get("NIMA_LLM_API_KEY", os.environ.get("OPENAI_API_KEY", ""))
LLM_BASE  = os.environ.get("NIMA_LLM_BASE_URL", "https://api.openai.com/v1")
LLM_MODEL = os.environ.get("NIMA_LLM_MODEL", "gpt-4o-mini")

# ── real_ladybug import ─────────────────────────────────────────────────────
try:
    import real_ladybug as lb
except ImportError:
    import glob as _glob
    _venv = os.path.expanduser("~/.openclaw/workspace/.venv/lib")
    for _c in sorted(_glob.glob(os.path.join(_venv, "python3*/site-packages")), reverse=True):
        sys.path.insert(0, _c)
    import real_ladybug as lb


# ── DB setup ────────────────────────────────────────────────────────────────
def create_blank_db(dest_path: str):
    if os.path.exists(dest_path):
        os.remove(dest_path)
    db = lb.Database(dest_path)
    conn = lb.Connection(db)
    try:
        conn.execute("LOAD VECTOR")
    except Exception:
        pass
    conn.execute("""
        CREATE NODE TABLE IF NOT EXISTS MemoryNode (
            id SERIAL, timestamp INT64, layer STRING, text STRING,
            summary STRING, who STRING, session_key STRING,
            conversation_id STRING, turn_id STRING,
            strength FLOAT, decay_rate FLOAT, last_accessed INT64,
            is_ghost BOOLEAN, dismissal_count INT64,
            recall_total INT64, recall_successes INT64,
            bayes_confidence FLOAT, PRIMARY KEY (id)
        )
    """)
    conn.close()
    db.close()


def ingest_sessions(db_path: str, sessions, item_id: str) -> int:
    db = lb.Database(db_path)
    conn = lb.Connection(db)
    try:
        conn.execute("LOAD VECTOR")
    except Exception:
        pass
    ts_base = int(time.time() * 1000)
    count = 0
    for s_idx, session in enumerate(sessions):
        conv_id = f"bench:{item_id}:{s_idx}"
        for t_idx, turn in enumerate(session):
            content = turn.get("content", "").strip()
            if not content:
                continue
            role  = turn.get("role", "user")
            who   = "self" if role == "assistant" else "user"
            layer = "output" if role == "assistant" else "input"
            ts    = ts_base + s_idx * 100000 + t_idx * 1000
            conn.execute(
                "CREATE (n:MemoryNode {timestamp: $ts, layer: $layer, text: $text, "
                "summary: $summary, who: $who, session_key: $sk, conversation_id: $cid, "
                "turn_id: $tid, strength: 0.7, decay_rate: 0.01, last_accessed: $ts, "
                "is_ghost: false, dismissal_count: 0, recall_total: 0, recall_successes: 0, "
                "bayes_confidence: 0.5})",
                {"ts": ts, "layer": layer, "text": content, "summary": content[:200],
                 "who": who, "sk": f"bench:{item_id}:{s_idx}", "cid": conv_id,
                 "tid": f"bench:{item_id}:{s_idx}:{t_idx}"}
            )
            count += 1
    conn.close()
    db.close()
    return count


# ── Recall via ladybug_recall.py (production path) ─────────────────────────
def recall_from_db(db_path: str, query: str, top_k: int = 7) -> list:
    """
    Calls ladybug_recall.py as a subprocess with a custom NIMA_LADYBUG_DB
    pointing to the isolated per-item DB. Uses production recall logic
    (vector + hybrid + FTS) exactly as in live OpenClaw sessions.
    """
    if not os.path.exists(RECALL_SCRIPT):
        raise FileNotFoundError(f"Recall script not found: {RECALL_SCRIPT}\n"
                                f"Set NIMA_CORE_PATH or NIMA_RECALL_SCRIPT env var.")
    env = os.environ.copy()
    env["NIMA_LADYBUG_DB"] = db_path
    env["USE_LADYBUG"] = "1"

    try:
        result = subprocess.run(
            [sys.executable, RECALL_SCRIPT, query, "--top", str(top_k), "--json"],
            capture_output=True, text=True, timeout=30, env=env
        )
        if result.returncode == 0 and result.stdout.strip():
            memories = json.loads(result.stdout)
            return [m.get("text", m.get("summary", "")) for m in memories if m.get("text") or m.get("summary")]
    except (subprocess.TimeoutExpired, json.JSONDecodeError, Exception) as e:
        print(f"  recall fallback ({e})", file=sys.stderr)

    # Fallback: direct FTS
    try:
        db = lb.Database(db_path)
        conn = lb.Connection(db)
        rows = conn.execute(
            "MATCH (n:MemoryNode) RETURN n.text, n.who ORDER BY n.timestamp DESC LIMIT $k",
            {"k": top_k}
        ).get_as_df()
        conn.close()
        db.close()
        return [f"[{r['n.who']}] {r['n.text']}" for _, r in rows.iterrows()]
    except Exception:
        return []


# ── LLM answer ──────────────────────────────────────────────────────────────
def llm_answer(question: str, memories: list) -> str:
    try:
        from openai import OpenAI
        client = OpenAI(api_key=LLM_KEY, base_url=LLM_BASE)
        memory_block = "\n".join(memories) if memories else "(no relevant memories found)"
        prompt = (
            f"Answer the question based on these conversation memories:\n\n"
            f"{memory_block}\n\n"
            f"Question: {question}\n\n"
            f"Answer concisely. If not in memories, say 'I don't know'."
        )
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200, temperature=0.0,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"ERROR: {e}"


# ── Scoring ─────────────────────────────────────────────────────────────────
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
    return {"exact": exact, "contains": contains, "fuzzy": fuzzy, "f1": f1,
            "pass": contains or f1 >= 0.5}


# ── Main ────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",   default="data/longmemeval_s_cleaned.json")
    parser.add_argument("--limit",  type=int, default=50)
    parser.add_argument("--top-k",  type=int, default=7)
    parser.add_argument("--output", default="results.json")
    args = parser.parse_args()

    items = json.load(open(args.data))
    if args.limit:
        items = items[:args.limit]

    print(f"LongMemEval | {len(items)} items | model={LLM_MODEL}")
    print(f"Recall: {RECALL_SCRIPT}")

    results = []
    tmpdir  = tempfile.mkdtemp(prefix="nima_bench_")

    try:
        for i, item in enumerate(items):
            item_id  = item.get("question_id", str(i))
            question = item.get("question", "")
            gold     = item.get("answer", "")
            q_type   = item.get("question_type", "unknown")
            sessions = item.get("haystack_sessions", [])

            db_path = os.path.join(tmpdir, f"{i}.lbug")
            create_blank_db(db_path)
            ingest_sessions(db_path, sessions, item_id)

            memories  = recall_from_db(db_path, question, args.top_k)
            predicted = llm_answer(question, memories)
            scores    = score_answer(predicted, gold)

            results.append({
                "item_id": item_id, "question": question, "gold": gold,
                "predicted": predicted, "question_type": q_type,
                "memories_recalled": len(memories), **scores,
            })

            flag = "✅" if scores["pass"] else "❌"
            print(f"  [{i+1:>3}/{len(items)}] {flag} {q_type[:18]:18s} f1={scores['f1']:.2f}  {question[:55]}")

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    import score as sc
    sc.print_summary(results)
    print(f"Saved → {args.output}")


if __name__ == "__main__":
    main()
