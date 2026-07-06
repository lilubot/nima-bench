"""
NIMA Synthetic R@K Benchmark — MemPalace-style Retrieval Quality

Tests pure RETRIEVAL quality (like MemPalace's LongMemEval):
- Given a question, is the correct memory in the top K?
- No LLM answering involved — just retrieval
- Tests against NIMA's PRODUCTION DB with real memories

This is the "raw retrieval" layer — independent of LLM synthesis.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Tuple, Optional

sys.path.insert(0, str(Path.home() / ".openclaw/workspace/nima-core"))

try:
    from nima_core.cognition.rrf_retriever import RRFRetriever
    from nima_core.config import NIMA_DB_PATH
    from nima_core.mcp_server.namespace_resolver import NAMESPACE_ADMIN_ALL
except ImportError:  # keep module + pure metrics importable without the NIMA stack
    RRFRetriever = None
    NIMA_DB_PATH = None
    NAMESPACE_ADMIN_ALL = None


# ── Manual Test Questions ──────────────────────────────────────────────────

@dataclass
class RetrievalTest:
    """A retrieval test with known answer memory."""
    question: str
    answer_keywords: List[str]  # Words that should appear in retrieved memories
    session_context: str  # Brief context for what we're testing
    difficulty: str  # easy | medium | hard


TESTS = [
    # NIMA Technical — verifies vec0 fix (RRFRetriever on real DB)
    RetrievalTest(
        question="How does the RRF retrieval pipeline work in NIMA?",
        answer_keywords=["rrf", "retriever", "vector", "keyword", "fusion", "reciprocal"],
        session_context="NIMA RRFRetriever architecture",
        difficulty="easy"
    ),
    RetrievalTest(
        question="What is the hive routing system architecture?",
        answer_keywords=["hive", "routing", "tier", "dispatch", "agent"],
        session_context="Lilu's multi-agent orchestration",
        difficulty="easy"
    ),
    RetrievalTest(
        question="Tell me about the Philokalia conversation",
        answer_keywords=["philokalia", "prayer", "contemplation", "hesychasm", "faith"],
        session_context="David's spiritual reading",
        difficulty="medium"
    ),
    # vec0 + sqlite-vec — tests vector retrieval specifically
    RetrievalTest(
        question="How does sqlite-vec integrate with NIMA's storage?",
        answer_keywords=["vec0", "vec", "embedding", "vector", "sqlite", "search"],
        session_context="NIMA vector search via sqlite-vec",
        difficulty="medium"
    ),
    RetrievalTest(
        question="What memories exist about LadybugDB?",
        answer_keywords=["ladybug", "lbug", "graph", "database", "storage"],
        session_context="Previous vs current NIMA storage",
        difficulty="easy"
    ),
    # Benchmark and evaluation
    RetrievalTest(
        question="How did the LongMemEval benchmark perform?",
        answer_keywords=["benchmark", "longmemeval", "recall", "pass@k", "score"],
        session_context="NIMA benchmark results",
        difficulty="medium"
    ),
    RetrievalTest(
        question="What is Memory Darwinism in NIMA?",
        answer_keywords=["darwinism", "prune", "survival", "memory", "scoring"],
        session_context="NIMA memory lifecycle management",
        difficulty="medium"
    ),
    RetrievalTest(
        question="How does SOMNI's dream consolidation work?",
        answer_keywords=["somni", "dream", "consolidation", "uncertainty", "reactivation"],
        session_context="NIMA dream engine",
        difficulty="hard"
    ),
    RetrievalTest(
        question="What is the NIMA affective architecture?",
        answer_keywords=["affect", "emotion", "panksepp", "feeling", "vsa"],
        session_context="NIMA emotional processing",
        difficulty="medium"
    ),
    RetrievalTest(
        question="What happened with the vec0 population bug?",
        answer_keywords=["vec0", "population", "embeddings", "memories_vec", "fix"],
        session_context="vec0 bug discovered and fixed",
        difficulty="medium"
    ),
]


@dataclass
class RetrievalResult:
    question: str
    answer_keywords: List[str]
    retrieved_memories: List[Tuple[int, str, float]]  # (id, text, score)
    keywords_found: List[str]
    keywords_missing: List[str]
    recall_at_1: bool
    recall_at_5: bool
    recall_at_10: bool
    recall_at_20: bool
    mrr: float  # Mean reciprocal rank


def check_keywords_in_memories(memories: List[str], keywords: List[str]) -> Tuple[List[str], List[str]]:
    """Check which keywords appear in the memory texts."""
    texts_lower = [m.lower() for m in memories]
    found, missing = [], []
    for kw in keywords:
        if any(kw.lower() in t for t in texts_lower):
            found.append(kw)
        else:
            missing.append(kw)
    return found, missing


def first_hit_rank(ranked_texts: List[str], keywords: List[str]) -> Optional[int]:
    """1-indexed rank of the first text containing any keyword, else None.

    Rank-aware proxy for R@K: ``ranked_texts`` must be in retrieval order.
    Case-insensitive substring match.
    """
    kws = [k.lower() for k in keywords]
    for i, text in enumerate(ranked_texts):
        low = text.lower()
        if any(k in low for k in kws):
            return i + 1
    return None


def run_retrieval_test(test: RetrievalTest, retriever: RRFRetriever, top_k: int = 20, namespaces=None) -> RetrievalResult:
    """Run a single retrieval test."""
    retrieved = retriever.retrieve(test.question, namespaces=namespaces, top_k=top_k)
    
    # Get memory texts
    conn = sqlite3.connect(NIMA_DB_PATH)
    ids = [mid for mid, _ in retrieved]
    
    if ids:
        placeholders = ','.join('?' * len(ids))
        rows = conn.execute(
            f"SELECT id, text FROM memory_nodes WHERE id IN ({placeholders})", ids
        ).fetchall()
        id_to_text = {r[0]: r[1] for r in rows}
    else:
        id_to_text = {}
    
    memories = [id_to_text.get(mid, "") for mid, _ in retrieved]
    scores = [score for _, score in retrieved]
    
    found, missing = check_keywords_in_memories(memories, test.answer_keywords)
    
    # Rank-based R@K: position (1-indexed) of the first retrieved memory
    # whose text contains any answer keyword. The old code checked how many
    # results came back (len >= K), not their rank — so with top_k=20 every
    # R@K collapsed to the same value. This measures actual rank.
    hit_rank = first_hit_rank(memories, test.answer_keywords)
    recall_at_1 = hit_rank is not None and hit_rank <= 1
    recall_at_5 = hit_rank is not None and hit_rank <= 5
    recall_at_10 = hit_rank is not None and hit_rank <= 10
    recall_at_20 = hit_rank is not None and hit_rank <= 20
    mrr = 1.0 / hit_rank if hit_rank is not None else 0.0
    
    conn.close()
    
    return RetrievalResult(
        question=test.question,
        answer_keywords=test.answer_keywords,
        retrieved_memories=[(mid, memories[i], scores[i]) for i, mid in enumerate(ids)],
        keywords_found=found,
        keywords_missing=missing,
        recall_at_1=recall_at_1,
        recall_at_5=recall_at_5,
        recall_at_10=recall_at_10,
        recall_at_20=recall_at_20,
        mrr=mrr
    )


def run_synthetic_benchmark(tests: List[RetrievalTest] = None, top_k: int = 20, output: str = None):
    """Run the full synthetic retrieval benchmark."""
    if tests is None:
        tests = TESTS
    if RRFRetriever is None or NIMA_DB_PATH is None:
        raise RuntimeError(
            "NIMA is not importable — expected nima-core at "
            "~/.openclaw/workspace/nima-core. The synthetic benchmark runs "
            "against the live NIMA DB."
        )
    
    print("=" * 60)
    print("NIMA SYNTHETIC R@K BENCHMARK")
    print("=" * 60)
    print(f"\n{len(tests)} retrieval tests")
    print(f"Top-K: {top_k}")
    print(f"DB: {NIMA_DB_PATH}")
    print()
    
    # Count memories in DB
    conn = sqlite3.connect(NIMA_DB_PATH)
    count = conn.execute("SELECT COUNT(*) FROM memory_nodes").fetchone()[0]
    conn.close()
    print(f"Production DB: {count:,} memories\n")
    
    retriever = RRFRetriever()
    results = []
    
    for i, test in enumerate(tests):
        print(f"[{i+1}/{len(tests)}] {test.question[:50]}...")
        result = run_retrieval_test(test, retriever, top_k=top_k, namespaces={NAMESPACE_ADMIN_ALL})
        results.append(result)
        
        r1 = "✓" if result.recall_at_1 else "✗"
        r5 = "✓" if result.recall_at_5 else "✗"
        r10 = "✓" if result.recall_at_10 else "✗"
        r20 = "✓" if result.recall_at_20 else "✗"
        print(f"  R@1={r1} R@5={r5} R@10={r10} R@20={r20} | MRR={result.mrr:.2f}")
        print(f"  Found: {result.keywords_found}")
        if result.keywords_missing:
            print(f"  Missing: {result.keywords_missing}")
        print()
    
    # Summary
    print("=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    
    r1_rate = sum(1 for r in results if r.recall_at_1) / len(results)
    r5_rate = sum(1 for r in results if r.recall_at_5) / len(results)
    r10_rate = sum(1 for r in results if r.recall_at_10) / len(results)
    r20_rate = sum(1 for r in results if r.recall_at_20) / len(results)
    mrr_avg = sum(r.mrr for r in results) / len(results)
    
    print(f"\nRecall@1:  {r1_rate:.1%}")
    print(f"Recall@5:  {r5_rate:.1%}")
    print(f"Recall@10: {r10_rate:.1%}")
    print(f"Recall@20: {r20_rate:.1%}")
    print(f"MRR:      {mrr_avg:.3f}")
    
    # By difficulty
    by_difficulty = {}
    for r, t in zip(results, tests):
        if t.difficulty not in by_difficulty:
            by_difficulty[t.difficulty] = []
        by_difficulty[t.difficulty].append(r)
    
    print("\nBy Difficulty:")
    for diff in ["easy", "medium", "hard"]:
        if diff in by_difficulty:
            r20 = sum(1 for x in by_difficulty[diff] if x.recall_at_20) / len(by_difficulty[diff])
            print(f"  {diff:8s}: R@20={r20:.1%} ({len(by_difficulty[diff])} tests)")
    
    if output:
        with open(output, 'w') as f:
            json.dump({
                "summary": {
                    "recall_at_1": r1_rate,
                    "recall_at_5": r5_rate,
                    "recall_at_10": r10_rate,
                    "recall_at_20": r20_rate,
                    "mrr": mrr_avg
                },
                "results": [asdict(r) for r in results]
            }, f, indent=2)
        print(f"\nSaved to {output}")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--db", type=str, default=None)
    args = parser.parse_args()
    
    run_synthetic_benchmark(top_k=args.top_k, output=args.output)
