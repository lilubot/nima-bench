#!/usr/bin/env python3
"""Score summary for LongMemEval results."""
import sys, json
from collections import defaultdict


def print_summary(results: list):
    by_type = defaultdict(list)
    for r in results:
        by_type[r.get("question_type", "unknown")].append(r)

    print("\n" + "="*65)
    print(f"  {'Category':<28} {'Pass%':>7} {'F1':>6} {'Count':>6}")
    print("-"*65)

    all_pass, all_f1 = [], []
    for q_type in sorted(by_type):
        items = by_type[q_type]
        passes = [r["pass"] for r in items]
        f1s    = [r["f1"]   for r in items]
        pct    = 100 * sum(passes) / len(passes)
        avg_f1 = sum(f1s) / len(f1s)
        print(f"  {q_type:<28} {pct:>6.1f}% {avg_f1:>6.3f} {len(items):>6}")
        all_pass.extend(passes)
        all_f1.extend(f1s)

    print("-"*65)
    overall_pct = 100 * sum(all_pass) / len(all_pass) if all_pass else 0
    overall_f1  = sum(all_f1) / len(all_f1) if all_f1 else 0
    print(f"  {'OVERALL':<28} {overall_pct:>6.1f}% {overall_f1:>6.3f} {len(results):>6}")
    print("="*65)
    print(f"\n  Supermemory: 81.6%  |  NIMA: {overall_pct:.1f}%\n")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "results.json"
    print_summary(json.load(open(path)))
