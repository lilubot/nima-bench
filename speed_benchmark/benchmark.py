"""
NIMA Speed Benchmark — SQLite vec Extension Retrieval Performance

Tests retrieval speed across different configurations:
- Vector-only search
- Vector + FTS hybrid
- Vector + graph traversal
- Full RRF pipeline

Tests scale: 1K → 10K → 100K → 500K memories
"""
import argparse
import json
import random
import sqlite3
import struct
import sys
import time
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path.home() / ".openclaw/workspace/nima-core"))

import numpy as np

# ── Benchmark Harness ────────────────────────────────────────────────────────

def create_test_db(path: str, n_memories: int, with_graph: bool = True, with_fts: bool = False) -> None:
    """Create a test DB with n_memories and optional graph/fts."""
    conn = sqlite3.connect(path)
    conn.enable_load_extension(True)
    try:
        import sqlite_vec
        sqlite_vec.load(conn)
    except ImportError:
        print("  ⚠️  sqlite-vec not available — vector search disabled")
        conn.enable_load_extension(False)
    
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS memory_nodes (
            id INTEGER PRIMARY KEY,
            text TEXT,
            embedding BLOB,
            lobe TEXT,
            region TEXT,
            fe_score REAL DEFAULT 0.5,
            timestamp INTEGER
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS memories_vec 
            USING vec0(embedding float[768]);
    """)
    
    if with_graph:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS hebbian_edges (
                node_a INTEGER, node_b INTEGER, weight REAL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS memory_edges (
                source_id INTEGER, target_id INTEGER, relation TEXT, weight REAL
            );
        """)
    
    if with_fts:
        conn.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(text, content=memory_nodes, content_rowid=id);
        """)
    
    # Generate random embeddings
    random.seed(42)
    embeddings = np.random.randn(n_memories, 768).astype('<f4')
    
    texts = [f"Memory {i}: " + " ".join(random.choices(["apple", "banana", "cherry", "data", "emotion", 
        "family", "garden", "health", "idea", "journey", "knowledge", "learning", "memory", "nature",
        "opinion", "people", "question", "reason", "science", "thought", "understanding", "value",
        "wisdom", "xylophone", "yesterday", "zealand"], k=20)) for i in range(n_memories)]
    
    lobes = ["identity", "finance", "travel", "home", "family", "lifestyle", "work", "health", "education", "shopping"]
    regions = ["music", "shopping", "travel", "food", "work", "social", "health", "education", "hobbies", "general"]
    
    print(f"  Inserting {n_memories:,} memories...")
    for i in range(n_memories):
        embedding_bytes = embeddings[i].tobytes()
        conn.execute(
            "INSERT INTO memory_nodes (text, embedding, lobe, region, fe_score, timestamp) VALUES (?, ?, ?, ?, ?, ?)",
            (texts[i], embedding_bytes, random.choice(lobes), random.choice(regions), 
             random.uniform(0.3, 0.9), random.randint(1700000000, 1800000000))
        )
        conn.execute(
            "INSERT INTO memories_vec (embedding) VALUES (?)",
            (embedding_bytes,)
        )
        
        if with_fts:
            conn.execute("INSERT INTO memory_fts(rowid, text) VALUES (?, ?)", (i + 1, texts[i]))
        
        if i % 10000 == 0 and i > 0:
            print(f"    {i:,}/{n_memories:,}")
    
    # Create some graph edges
    if with_graph:
        print("  Creating graph edges...")
        for _ in range(n_memories // 10):
            a = random.randint(1, n_memories)
            b = random.randint(1, n_memories)
            if a != b:
                conn.execute(
                    "INSERT INTO hebbian_edges (node_a, node_b, weight) VALUES (?, ?, ?)",
                    (a, b, random.uniform(0.1, 0.9))
                )
    
    conn.commit()
    conn.close()
    print(f"  ✓ Created {path} ({Path(path).stat().st_size / 1024 / 1024:.1f} MB)")


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def benchmark_vector_only(db_path: str, query_vec: np.ndarray, top_k: int = 20, runs: int = 3) -> dict:
    """Pure vector similarity search via sqlite-vec."""
    conn = sqlite3.connect(db_path)
    conn.enable_load_extension(True)
    import sqlite_vec
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        rows = conn.execute("""
            SELECT node_id, distance 
            FROM memories_vec 
            WHERE embedding MATCH ?
            ORDER BY distance 
            LIMIT ?
        """, (query_vec.tobytes(), top_k)).fetchall()
        times.append(time.perf_counter() - start)
    
    conn.close()
    return {"avg_ms": round(np.mean(times) * 1000, 2), "min_ms": round(np.min(times) * 1000, 2), "max_ms": round(np.max(times) * 1000, 2)}


def benchmark_vector_with_graph(db_path: str, query_vec: np.ndarray, top_k: int = 20, runs: int = 3) -> dict:
    """Vector search + graph neighbor boost."""
    conn = sqlite3.connect(db_path)
    conn.enable_load_extension(True)
    import sqlite_vec
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        
        # Get top candidates
        candidates = conn.execute("""
            SELECT m.id, m.fe_score, m.embedding
            FROM memory_nodes m
            JOIN memories_vec v ON m.id = v.memory_id
            WHERE v.embedding MATCH ?
            ORDER BY v.distance
            LIMIT ?
        """, (query_vec.tobytes(), top_k * 5)).fetchall()
        
        if not candidates:
            times.append(time.perf_counter() - start)
            conn.close()
            return {"avg_ms": round(times[-1] * 1000, 2), "min_ms": round(np.min(times) * 1000, 2), "max_ms": round(np.max(times) * 1000, 2)}
        
        # Get graph neighbors for re-ranking
        ids = [r[0] for r in candidates]
        placeholders = ','.join('?' * len(ids))
        
        neighbors = conn.execute(f"""
            SELECT node_a, SUM(weight) as total_weight
            FROM hebbian_edges
            WHERE node_a IN ({placeholders}) OR node_b IN ({placeholders})
            GROUP BY node_a
        """, ids + ids).fetchall()
        
        neighbor_boost = {row[0]: row[1] for row in neighbors}
        
        # Re-score
        scored = []
        for row in candidates:
            mem_id, fe_score, emb_bytes = row
            emb = np.frombuffer(emb_bytes, dtype='<f4')
            vec_sim = cosine_sim(query_vec, emb)
            graph_boost = neighbor_boost.get(mem_id, 0) * 0.1
            combined = vec_sim * fe_score + graph_boost
            scored.append((mem_id, combined))
        
        scored.sort(key=lambda x: x[1], reverse=True)
        times.append(time.perf_counter() - start)
    
    conn.close()
    return {"avg_ms": round(np.mean(times) * 1000, 2), "min_ms": round(np.min(times) * 1000, 2), "max_ms": round(np.max(times) * 1000, 2)}


def benchmark_full_rrf(db_path: str, query: str, query_vec: np.ndarray, top_k: int = 20, runs: int = 3) -> dict:
    """Full RRF pipeline: vector + keyword + graph + recency."""
    conn = sqlite3.connect(db_path)
    conn.enable_load_extension(True)
    import sqlite_vec
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    
    k_rrf = 60
    times = []
    
    for _ in range(runs):
        start = time.perf_counter()
        
        # Vector search
        try:
            vec_rows = conn.execute("""
                SELECT m.id, m.text, m.fe_score, v.distance, m.timestamp
                FROM memory_nodes m
                JOIN memories_vec v ON m.id = v.memory_id
                WHERE v.embedding MATCH ?
                LIMIT ?
            """, (query_vec.tobytes(), top_k * 3)).fetchall()
        except:
            vec_rows = []
        
        # Keyword search
        keywords = [w for w in query.lower().split() if len(w) > 3]
        if keywords:
            kw_rows = conn.execute(f"""
                SELECT id, text, fe_score, timestamp
                FROM memory_nodes
                WHERE text LIKE ?
                LIMIT ?
            """, (f"%{keywords[0]}%", top_k * 3)).fetchall()
        else:
            kw_rows = []
        
        # Graph neighbors
        all_ids = list(set([r[0] for r in vec_rows] + [r[0] for r in kw_rows]))
        if all_ids:
            placeholders = ','.join('?' * len(all_ids))
            neighbors = conn.execute(f"""
                SELECT node_a, SUM(weight) as tw FROM hebbian_edges
                WHERE node_a IN ({placeholders}) OR node_b IN ({placeholders})
                GROUP BY node_a
            """, all_ids + all_ids).fetchall()
            graph_scores = {row[0]: row[1] for row in neighbors}
        else:
            graph_scores = {}
        
        # RRF fusion
        scores = {}
        for rank, (mid, text, fe_score, dist, ts) in enumerate(vec_rows):
            rrf_v = 1 / (k_rrf + rank + 1)
            vec_sim = max(0, 1 - dist)
            scores[mid] = scores.get(mid, 0) + 0.4 * rrf_v + 0.3 * vec_sim * fe_score
        
        for rank, (mid, text, fe_score, ts) in enumerate(kw_rows):
            rrf_k = 1 / (k_rrf + rank + 1)
            scores[mid] = scores.get(mid, 0) + 0.3 * rrf_k
        
        for mid, g_score in graph_scores.items():
            scores[mid] = scores.get(mid, 0) + 0.2 * g_score * 0.01
        
        # Recency boost
        max_ts = max((r[4] for r in vec_rows if r[4]), default=1)
        for mid in scores:
            for r in vec_rows:
                if r[0] == mid and r[4]:
                    scores[mid] *= 1 + (r[4] / max_ts) * 0.05
        
        top_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        times.append(time.perf_counter() - start)
    
    conn.close()
    return {"avg_ms": round(np.mean(times) * 1000, 2), "min_ms": round(np.min(times) * 1000, 2), "max_ms": round(np.max(times) * 1000, 2)}


def run_speed_benchmark(scales: List[int] = None, output: str = None):
    """Run full speed benchmark suite."""
    if scales is None:
        scales = [1000, 10000, 100000]
    
    db_dir = Path.home() / ".nima" / "bench_speed"
    db_dir.mkdir(parents=True, exist_ok=True)
    
    query = "family and emotional health"
    query_vec = np.random.randn(768).astype('<f4')
    query_vec /= np.linalg.norm(query_vec)
    
    results = {}
    
    print("═" * 60)
    print("NIMA SPEED BENCHMARK")
    print("═" * 60)
    
    for n in scales:
        db_path = str(db_dir / f"bench_{n}.db")
        print(f"\n─── Scale: {n:,} memories ───")
        
        if not Path(db_path).exists():
            print(f"  Creating DB...")
            create_test_db(db_path, n, with_graph=True, with_fts=False)
        else:
            print(f"  Using existing DB ({Path(db_path).stat().st_size / 1024 / 1024:.1f} MB)")
        
        print(f"  Running benchmarks ({n} memories)...")
        
        scale_results = {}
        
        v_only = benchmark_vector_only(db_path, query_vec, top_k=20)
        print(f"  Vector-only:     avg={v_only['avg_ms']:.1f}ms  min={v_only['min_ms']:.1f}ms")
        scale_results["vector_only"] = v_only
        
        if n <= 100000:  # Skip graph for very large
            v_graph = benchmark_vector_with_graph(db_path, query_vec, top_k=20)
            print(f"  Vector+Graph:   avg={v_graph['avg_ms']:.1f}ms  min={v_graph['min_ms']:.1f}ms")
            scale_results["vector_graph"] = v_graph
        
        full = benchmark_full_rrf(db_path, query, query_vec, top_k=20)
        print(f"  Full RRF:       avg={full['avg_ms']:.1f}ms  min={full['min_ms']:.1f}ms")
        scale_results["full_rrf"] = full
        
        results[n] = scale_results
    
    print("\n" + "═" * 60)
    print("SUMMARY")
    print("═" * 60)
    print(f"{'Scale':>10}  {'Vector':>10}  {'+Graph':>10}  {'Full RRF':>10}")
    for n, res in results.items():
        v = res["vector_only"]["avg_ms"]
        g = res.get("vector_graph", {}).get("avg_ms", "skip")
        f = res["full_rrf"]["avg_ms"]
        g_str = f"{g}ms" if isinstance(g, float) else g
        print(f"{n:>10,}  {v:>9.1f}ms  {g_str:>10}  {f:>9.1f}ms")
    
    if output:
        with open(output, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {output}")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NIMA Speed Benchmark")
    parser.add_argument("--scales", type=int, nargs="+", default=[1000, 10000, 100000])
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()
    
    run_speed_benchmark(scales=args.scales, output=args.output)
