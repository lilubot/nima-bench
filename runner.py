#!/usr/bin/env python3
"""
NIMA Benchmark Suite — Unified Runner

Runs all NIMA benchmarks:
1. speed_benchmark  — SQLite vec extension retrieval speed
2. synthetic        — R@K retrieval quality (MemPalace-style)
3. emotional_synthesis — Emotional context + synthesis depth
4. personal_continuity — Coherent model of David over time

Usage:
    python3 runner.py                    # Run all
    python3 runner.py --speed            # Speed only
    python3 runner.py --synthetic         # Retrieval quality only
    python3 runner.py --emotional         # Emotional synthesis only
    python3 runner.py --continuity       # Personal continuity only
    python3 runner.py --interactive      # Run with human ratings
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

# ── Benchmark Imports ──────────────────────────────────────────────────────

# All benchmarks are self-contained — import and run

def run_speed(output_dir: str = None, scales=None):
    """Run retrieval speed benchmark."""
    from speed_benchmark.benchmark import run_speed_benchmark
    print("\n" + "█" * 60)
    print("█ SPEED BENCHMARK")
    print("█" * 60)
    out = f"{output_dir}/speed_results.json" if output_dir else None
    return run_speed_benchmark(scales=scales or [1000, 10000, 100000], output=out)


def run_synthetic(output_dir: str = None):
    """Run synthetic R@K benchmark."""
    from synthetic.benchmark import run_synthetic_benchmark
    print("\n" + "█" * 60)
    print("█ SYNTHETIC R@K BENCHMARK")
    print("█" * 60)
    out = f"{output_dir}/synthetic_results.json" if output_dir else None
    return run_synthetic_benchmark(output=out)


def run_gold(output_dir: str = None):
    """Run gold-ID R@K benchmark (reproducible corpus, real retriever)."""
    from synthetic.gold import run_gold_benchmark
    print("\n" + "█" * 60)
    print("█ GOLD-ID R@K BENCHMARK")
    print("█" * 60)
    out = f"{output_dir}/gold_results.json" if output_dir else None
    return run_gold_benchmark(output=out)


def run_emotional(output_dir: str = None, interactive: bool = True):
    """Run emotional synthesis benchmark."""
    from emotional_synthesis.benchmark import run_emotional_benchmark, PROBES
    print("\n" + "█" * 60)
    print("█ EMOTIONAL SYNTHESIS BENCHMARK")
    print("█" * 60)
    
    if interactive:
        # Connect to NIMA for actual responses
        try:
            from nima_core.cognition.rrf_retriever import RRFRetriever
            from nima_core.config import NIMA_DB_PATH
            from nima_core.mcp_server.namespace_resolver import NAMESPACE_ADMIN_ALL
            import sqlite3
            
            retriever = RRFRetriever()
            conn = sqlite3.connect(NIMA_DB_PATH)
            
            def nima_recall(query: str) -> tuple[str, list]:
                """Query NIMA and return (response, memory_ids)."""
                results = retriever.retrieve(query, namespaces={NAMESPACE_ADMIN_ALL}, top_k=5)
                ids = [mid for mid, _ in results]
                
                # Get memory texts
                if ids:
                    placeholders = ','.join('?' * len(ids))
                    rows = conn.execute(
                        f"SELECT id, text FROM memory_nodes WHERE id IN ({placeholders})", ids
                    ).fetchall()
                    texts = [r[1] for r in rows]
                else:
                    texts = []
                
                # For now, just return texts — full LLM synthesis would go here
                return "\n".join(f"- {t[:100]}..." for t in texts[:5]), ids
            
            results = run_emotional_benchmark(nima_recall_func=nima_recall, output=f"{output_dir}/emotional_results.json" if output_dir else None)
            conn.close()
            return results
            
        except Exception as e:
            print(f"  ⚠️  Could not connect to NIMA: {e}")
            print("  Running in dry-run mode — showing probe questions only.")
    
    return run_emotional_benchmark(output=f"{output_dir}/emotional_results.json" if output_dir else None)


def run_continuity(output_dir: str = None, interactive: bool = True):
    """Run personal continuity benchmark."""
    from personal_continuity.benchmark import run_continuity_benchmark
    print("\n" + "█" * 60)
    print("█ PERSONAL CONTINUITY BENCHMARK")
    print("█" * 60)
    
    if interactive:
        try:
            from nima_core.cognition.rrf_retriever import RRFRetriever
            from nima_core.config import NIMA_DB_PATH
            from nima_core.mcp_server.namespace_resolver import NAMESPACE_ADMIN_ALL
            import sqlite3
            
            retriever = RRFRetriever()
            conn = sqlite3.connect(NIMA_DB_PATH)
            
            def nima_recall(query: str) -> str:
                results = retriever.retrieve(query, namespaces={NAMESPACE_ADMIN_ALL}, top_k=5)
                ids = [mid for mid, _ in results]
                if ids:
                    placeholders = ','.join('?' * len(ids))
                    rows = conn.execute(
                        f"SELECT id, text FROM memory_nodes WHERE id IN ({placeholders})", ids
                    ).fetchall()
                    return "\n".join(f"- {r[1][:100]}..." for r in rows[:5])
                return "[No memories retrieved]"
            
            results = run_continuity_benchmark(nima_recall_func=nima_recall, output=f"{output_dir}/continuity_results.json" if output_dir else None)
            conn.close()
            return results
        except Exception as e:
            print(f"  ⚠️  Could not connect to NIMA: {e}")
    
    return run_continuity_benchmark(output=f"{output_dir}/continuity_results.json" if output_dir else None)


def print_summary():
    """Print overall benchmark summary."""
    print("\n" + "█" * 60)
    print("█ NIMA BENCHMARK SUITE — OVERVIEW")
    print("█" * 60)
    print("""
This suite tests NIMA across 4 dimensions:

1. SPEED (speed_benchmark/)
   - Tests SQLite vec extension retrieval at scale
   - 1K → 10K → 100K memories
   - Metrics: latency, throughput

2. SYNTHETIC R@K (synthetic/)
   - MemPalace-style retrieval quality
   - "Is the right memory in top K?"
   - Metrics: R@1, R@5, R@10, R@20, MRR

3. EMOTIONAL SYNTHESIS (emotional_synthesis/)
   - Does NIMA understand emotional context?
   - Human-judged (1-5 scale)
   - Dimensions: emotional context, factual accuracy, synthesis depth

4. PERSONAL CONTINUITY (personal_continuity/)
   - Does NIMA maintain coherent model of David?
   - Human-judged (1-5 scale)
   - Dimensions: consistency, accuracy, drift detection

The key insight: layers 3 & 4 are what make NIMA different.
No other memory system measures these.
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NIMA Benchmark Suite")
    parser.add_argument("--speed", action="store_true", help="Run speed benchmark")
    parser.add_argument("--synthetic", action="store_true", help="Run synthetic R@K benchmark")
    parser.add_argument("--emotional", action="store_true", help="Run emotional synthesis benchmark")
    parser.add_argument("--continuity", action="store_true", help="Run personal continuity benchmark")
    parser.add_argument("--all", action="store_true", help="Run all benchmarks")
    parser.add_argument("--interactive", action="store_true", default=True, help="Interactive mode (connect to NIMA)")
    parser.add_argument("--output", type=str, default=None, help="Output directory for results")
    parser.add_argument("--list", action="store_true", help="List all benchmarks and exit")
    parser.add_argument("--gold", action="store_true", help="Run gold-ID R@K benchmark (reproducible corpus)")
    parser.add_argument("--scales", type=int, nargs="+", default=None,
                        help="Memory scales for the speed benchmark (default: 1000 10000 100000)")
    args = parser.parse_args()
    
    if args.list or (not any([args.speed, args.synthetic, args.gold, args.emotional, args.continuity, args.all])):
        print_summary()
        sys.exit(0)
    
    if args.output:
        Path(args.output).mkdir(parents=True, exist_ok=True)
    
    all_results = {}
    
    if args.all or args.speed:
        try:
            all_results["speed"] = run_speed(args.output, args.scales)
        except Exception as e:
            print(f"  ❌ Speed benchmark failed: {e}")
    
    if args.all or args.synthetic:
        try:
            all_results["synthetic"] = run_synthetic(args.output)
        except Exception as e:
            print(f"  ❌ Synthetic benchmark failed: {e}")

    if args.all or args.gold:
        try:
            all_results["gold"] = run_gold(args.output)
        except Exception as e:
            print(f"  ❌ Gold benchmark failed: {e}")
    
    if args.all or args.emotional:
        try:
            all_results["emotional"] = run_emotional(args.output, args.interactive)
        except Exception as e:
            print(f"  ❌ Emotional benchmark failed: {e}")
    
    if args.all or args.continuity:
        try:
            all_results["continuity"] = run_continuity(args.output, args.interactive)
        except Exception as e:
            print(f"  ❌ Continuity benchmark failed: {e}")
    
    print("\n" + "█" * 60)
    print("█ BENCHMARK RUN COMPLETE")
    print("█" * 60)
    if args.output:
        print(f"\nResults saved to: {args.output}/")
