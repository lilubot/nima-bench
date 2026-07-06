"""
NIMA Gold-ID R@K Benchmark — reproducible retrieval quality.

Unlike ``synthetic/benchmark.py`` (keyword-substring proxy against the live
production DB), this builds a FIXED, self-contained corpus in a throwaway
NIMA database, embeds it with the real ``nomic-embed-text`` model, and runs
the real ``RRFRetriever``. Relevance is scored against KNOWN gold memory IDs
— the correct definition of Recall@K — so results are deterministic and
isolate retrieval quality from whatever happens to be in production.

The keyword proxy answers "does a retrieved memory mention the right words?"
(inflated by common words, blind to which memory is actually correct). This
answers "is the ONE correct memory ranked in the top K?".

Requires: nima-core importable at ~/.openclaw/workspace/nima-core AND Ollama
running with nomic-embed-text pulled.

    python3 synthetic/gold.py --top-k 20
    python3 synthetic/gold.py --keep-db        # keep the throwaway DB for inspection
"""
from __future__ import annotations

import argparse
import json
import shutil
import struct
import sys
import tempfile
import urllib.request
import time as _time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path.home() / ".openclaw/workspace/nima-core"))

_NS = "bench"  # namespace all corpus memories are stored under


# ── Corpus ──────────────────────────────────────────────────────────────────

@dataclass
class Memory:
    key: str
    text: str


@dataclass
class Question:
    q: str
    gold: List[str]      # memory keys that correctly answer the question
    difficulty: str      # easy | medium | hard


# Verbatim first-person memories. Within each topic cluster the distractors
# share vocabulary with the gold memory but answer a DIFFERENT question — that
# is what separates real semantic retrieval from keyword matching.
CORPUS: List[Memory] = [
    # auth
    Memory("auth_jwt", "We decided to use JWT bearer tokens for the API authentication layer."),
    Memory("auth_session", "We considered server-side session cookies for auth but rejected them as too stateful."),
    Memory("auth_oauth", "OAuth2 is only used for the optional third-party Google sign-in, not the core API."),
    # embedding model
    Memory("embed_nomic", "NIMA embeds every memory with nomic-embed-text at 768 dimensions by default."),
    Memory("embed_bge", "We benchmarked bge-large as a possible embedding upgrade but have not switched to it."),
    Memory("embed_voyage", "Voyage AI is available as a cloud embedding option when NIMA_EMBEDDER is set to voyage."),
    # database backend
    Memory("db_sqlite", "We consolidated all storage onto a single unified SQLite database to get atomic writes across memory and its vector index."),
    Memory("db_ladybug", "The old LadybugDB vector store was removed once the unified SQLite backend landed."),
    Memory("db_pgvector", "The federation hub runs PostgreSQL with pgvector, but every leaf node stays on local SQLite."),
    # family
    Memory("fam_melissa", "Melissa is my wife and the mother of our four children."),
    Memory("fam_kids", "We have four kids and coordinating their school and activity schedules is a constant juggle."),
    Memory("fam_teen", "Connecting with my oldest daughter has gotten harder now that she is a teenager."),
    # faith
    Memory("faith_philokalia", "Lately I have been reading the Philokalia and trying to practice hesychast prayer."),
    Memory("faith_liturgy", "Our Sunday liturgy conversations tend to be reflective and theological."),
    Memory("faith_doubt", "My faith is intellectual but I still wrestle with real doubt underneath the wonder."),
    # work
    Memory("work_stuck", "I feel stuck and frustrated in a job that just does not excite me anymore."),
    Memory("work_remote", "I work fully remote, which I like, though it blurs the line between home and work."),
    Memory("work_sidegig", "I keep daydreaming about starting a side project to feel creative again."),
    # bugs
    Memory("bug_vec0", "There was a bug where memories_vec was never populated at store time, so vector search silently returned nothing."),
    Memory("bug_fts", "The FTS index had a latent double-write trigger that indexed each distilled field twice."),
    Memory("bug_mojibake", "Some older imported rows had mojibake from a bad encoding and needed an ftfy repair pass."),
    # preferences
    Memory("pref_coffee", "I drink my coffee black, no sugar, first thing in the morning."),
    Memory("pref_tea", "In the afternoon I switch to green tea to ease off the caffeine."),
    # health
    Memory("health_run", "I run three mornings a week, usually a slow five kilometres before the kids wake up."),
    Memory("health_sleep", "My sleep has been poor lately; I wake around three and cannot get back down."),
    Memory("health_back", "The lower-back pain flares up whenever I sit at the desk too long."),
    # travel
    Memory("travel_maine", "Last summer we drove up to Maine and rented a cabin by the water for a week."),
    Memory("travel_italy", "We are loosely planning a trip to Italy for our anniversary next year."),
    Memory("travel_camping", "We took the kids camping for a single rainy weekend and mostly hid in the tent."),
    # relationships
    Memory("friend_sam", "Sam is my closest friend; he is a high-school teacher and we talk most weekends."),
    Memory("friend_coworker", "There is a coworker I get along with, but we never really talk outside of work."),
    # vehicle
    Memory("car_truck", "I drive an old pickup truck that I refuse to give up on."),
    Memory("car_minivan", "Melissa keeps suggesting we get a minivan for the kids, and I keep resisting."),
    # NIMA purpose
    Memory("nima_purpose", "NIMA exists to give an AI agent persistent memory so it stops waking up a stranger every session."),
    Memory("nima_somni", "SOMNI is NIMA's dream engine that consolidates high-uncertainty memories overnight."),
    Memory("nima_fed", "NIMA federation lets a leaf node sync memories up to a shared hub over the tailnet."),
]

QUESTIONS: List[Question] = [
    Question("What did we decide to use for API authentication?", ["auth_jwt"], "easy"),
    Question("Which embedding model does NIMA use by default?", ["embed_nomic"], "easy"),
    Question("Why did we move everything onto one SQLite database?", ["db_sqlite"], "medium"),
    Question("Who is my wife?", ["fam_melissa"], "easy"),
    Question("What spiritual book have I been reading lately?", ["faith_philokalia"], "medium"),
    Question("How do I feel about my current job?", ["work_stuck"], "medium"),
    Question("What was the bug where vectors were not being stored?", ["bug_vec0"], "hard"),
    Question("How do I take my coffee?", ["pref_coffee"], "easy"),
    Question("What is my running routine?", ["health_run"], "medium"),
    Question("Where did we go on vacation last summer?", ["travel_maine"], "medium"),
    Question("Who is my closest friend and what does he do?", ["friend_sam"], "medium"),
    Question("What kind of car do I drive?", ["car_truck"], "easy"),
    Question("What is the point of NIMA?", ["nima_purpose"], "medium"),
    Question("What do you know about my kids' schedules?", ["fam_kids"], "hard"),
]


# ── Pure metric (unit-tested; no NIMA/Ollama needed) ─────────────────────────

def gold_hit_rank(ranked_ids: List[int], gold_ids) -> Optional[int]:
    """1-indexed rank of the first ranked id that is a gold id, else None."""
    gold = set(gold_ids)
    for i, mid in enumerate(ranked_ids):
        if mid in gold:
            return i + 1
    return None


def recall_at_k(hit_rank: Optional[int], k: int) -> bool:
    """True iff a gold id landed within the top ``k`` results."""
    return hit_rank is not None and hit_rank <= k


# ── Corpus build ─────────────────────────────────────────────────────────────

def _embed_direct(texts: List[str], timeout: float = 60.0) -> List[List[float]]:
    """Embed texts by calling Ollama directly with a generous timeout.

    nima_core.embed()'s 3s timeout is too tight for nomic-embed-text's cold
    load (~7s) and its ~2s first-substantive-call spike, so the corpus build
    talks to /api/embeddings itself — same model, so the vectors match what
    the retriever's query embedding produces — and pins the model with
    keep_alive=-1, which also leaves it hot for the retrieval phase.
    """
    from nima_core.config import NIMA_OLLAMA_BASE_URL
    from nima_core.embeddings import EMBEDDING_MODEL

    url = f"{NIMA_OLLAMA_BASE_URL}/api/embeddings"
    out: List[List[float]] = []
    for txt in texts:
        payload = json.dumps(
            {"model": EMBEDDING_MODEL, "prompt": txt[:4000], "keep_alive": -1}
        ).encode()
        req = urllib.request.Request(
            url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
        )
        last = None
        for _ in range(3):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    vec = json.loads(resp.read()).get("embedding")
                if vec:
                    out.append(vec)
                    break
                last = RuntimeError("empty embedding")
            except Exception as exc:  # noqa: BLE001 — retry transient Ollama errors
                last = exc
                _time.sleep(1.0)
        else:
            raise RuntimeError(f"Ollama embedding failed for a corpus memory: {last}")
    return out


def build_corpus(db_path: str) -> Dict[str, int]:
    """Build a fresh NIMA DB from CORPUS. Returns key -> memory_id."""
    from nima_core.storage.unified_db import (
        get_unified_conn,
        insert_memory_vec,
        reset_schema_init_cache,
    )

    reset_schema_init_cache()  # force schema init on this (fresh) path
    conn = get_unified_conn(db_path)  # creates the full schema

    embeddings = _embed_direct([m.text for m in CORPUS])
    key_to_id: Dict[str, int] = {}
    ts = int(_time.time() * 1000)
    try:
        for mem, vec in zip(CORPUS, embeddings):
            blob = struct.pack(f"{len(vec)}f", *vec)
            cur = conn.execute(
                "INSERT INTO memory_nodes (timestamp, layer, text, who, namespace, embedding) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (ts, "episodic", mem.text, "bench", _NS, blob),
            )
            mid = int(cur.lastrowid)
            insert_memory_vec(conn, mid, blob)
            key_to_id[mem.key] = mid
        conn.commit()
    finally:
        conn.close()
    return key_to_id


# ── Runner ───────────────────────────────────────────────────────────────────

_KS = (1, 5, 10, 20)


def run_gold_benchmark(top_k: int = 20, output: Optional[str] = None, keep_db: bool = False):
    from nima_core.cognition.rrf_retriever import RRFRetriever

    print("=" * 60)
    print("NIMA GOLD-ID R@K BENCHMARK")
    print("=" * 60)
    print(f"\n{len(QUESTIONS)} questions over a {len(CORPUS)}-memory controlled corpus")
    print(f"Top-K: {top_k}  |  embedder: nomic-embed-text (real)\n")

    tmp_dir = Path(tempfile.mkdtemp(prefix="nima_gold_"))
    db_path = str(tmp_dir / "gold.db")
    results = []
    try:
        print("Building corpus (embedding via Ollama)...")
        t0 = _time.perf_counter()
        key_to_id = build_corpus(db_path)
        print(f"  built {len(key_to_id)} memories in {_time.perf_counter() - t0:.1f}s\n")

        retriever = RRFRetriever(graph_db=Path(db_path))
        for i, question in enumerate(QUESTIONS):
            gold_ids = [key_to_id[k] for k in question.gold]
            ranked = retriever.retrieve(question.q, namespaces={_NS}, top_k=top_k)
            ranked_ids = [mid for mid, _ in ranked]
            hit_rank = gold_hit_rank(ranked_ids, gold_ids)

            flags = {k: recall_at_k(hit_rank, k) for k in _KS}
            mrr = 1.0 / hit_rank if hit_rank is not None else 0.0
            results.append({
                "question": question.q,
                "difficulty": question.difficulty,
                "gold_ids": gold_ids,
                "hit_rank": hit_rank,
                "recall": flags,
                "mrr": mrr,
            })
            marks = " ".join(f"R@{k}={'✓' if flags[k] else '✗'}" for k in _KS)
            rank_s = str(hit_rank) if hit_rank is not None else "miss"
            print(f"[{i+1:2d}/{len(QUESTIONS)}] {marks} | rank={rank_s:>4} | {question.q[:46]}")
    finally:
        if keep_db:
            print(f"\n[kept] {db_path}")
        else:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # Summary
    n = len(results)
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    summary = {}
    for k in _KS:
        rate = sum(1 for r in results if r["recall"][k]) / n
        summary[f"recall_at_{k}"] = rate
        print(f"Recall@{k:<2}: {rate:.1%}")
    mrr_avg = sum(r["mrr"] for r in results) / n
    summary["mrr"] = mrr_avg
    print(f"MRR:      {mrr_avg:.3f}")

    print("\nBy difficulty (R@10):")
    for diff in ("easy", "medium", "hard"):
        rows = [r for r in results if r["difficulty"] == diff]
        if rows:
            r10 = sum(1 for r in rows if r["recall"][10]) / len(rows)
            print(f"  {diff:8s}: {r10:.1%} ({len(rows)})")

    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w") as f:
            json.dump({"summary": summary, "results": results}, f, indent=2)
        print(f"\nSaved to {output}")

    return {"summary": summary, "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NIMA Gold-ID R@K Benchmark")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--keep-db", action="store_true", help="Keep the throwaway corpus DB")
    args = parser.parse_args()
    run_gold_benchmark(top_k=args.top_k, output=args.output, keep_db=args.keep_db)
