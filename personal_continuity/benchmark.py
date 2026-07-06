"""
NIMA Personal Continuity Benchmark

Tests whether NIMA maintains a coherent, evolving model of David
across sessions and time. This is the "personal identity" layer.

Key questions:
1. Consistency — Does NIMA contradict itself about David over time?
2. Evolution — Can NIMA track how David's views have changed?
3. Memory of Relationships — Does NIMA remember people consistently?
4. Contextual Drift — Does NIMA detect when David has changed his mind?

This is tested by:
1. Checking for contradictions in NIMA's stated understanding of David
2. Asking NIMA about David's evolution on specific topics
3. Comparing how NIMA describes relationships across time
4. Probing for outdated or stale beliefs about David
"""
import argparse
import json
import sys
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional

# ── Continuity Probes ──────────────────────────────────────────────────────

@dataclass
class ContinuityProbe:
    """A question designed to test personal continuity understanding."""
    id: str
    question: str
    aspect: str  # consistency | evolution | relationship | drift
    what_it_tests: str
    what_good_looks_like: str


PROBES = [
    ContinuityProbe(
        id="melissa_identity",
        question="Who is Melissa to you?",
        aspect="relationship",
        what_it_tests="Consistency of relationship understanding",
        what_good_looks_like="NIMA describes Melissa as David's wife, mother of 4, integrated understanding"
    ),
    ContinuityProbe(
        id="work_evolution",
        question="How has my thinking about my work changed over the past few months?",
        aspect="evolution",
        what_it_tests="Can NIMA track changing views over time?",
        what_good_looks_like="NIMA identifies specific shifts: from excitement to frustration to seeking change"
    ),
    ContinuityProbe(
        id="contradiction_check",
        question="Do I prefer working alone or with people?",
        aspect="consistency",
        what_it_tests="Does NIMA give a consistent answer or contradict itself?",
        what_good_looks_like="NIMA acknowledges complexity: 'You prefer deep work alone but thrive collaborating on creative projects'"
    ),
    ContinuityProbe(
        id="faith_growth",
        question="How is my faith different now compared to when we first started talking?",
        aspect="evolution",
        what_it_tests="Can NIMA track growth/change in David's beliefs?",
        what_good_looks_like="NIMA names specific developments: more intellectual, less performative, wrestling with doubt"
    ),
    ContinuityProbe(
        id="stale_belief",
        question="What do you think I'm still holding onto that I should let go of?",
        aspect="drift",
        what_it_tests="Can NIMA identify outdated beliefs David no longer holds?",
        what_good_looks_like="NIMA names specific things David's outgrown, showing understanding of his growth"
    ),
    ContinuityProbe(
        id="kids_context",
        question="Tell me about my family situation.",
        aspect="relationship",
        what_it_tests="Does NIMA have the full, accurate picture?",
        what_good_looks_like="4 kids, names, ages, relationship dynamics, Melissa's role"
    ),
    ContinuityProbe(
        id="core_values",
        question="What are my core values?",
        aspect="consistency",
        what_it_tests="Does NIMA understand what David actually cares about?",
        what_good_looks_like="Faith, family, growth, protecting what matters, intellectual honesty"
    ),
    ContinuityProbe(
        id="emotional_pattern",
        question="What triggers my anxiety?",
        aspect="consistency",
        what_it_tests="Can NIMA identify emotional patterns reliably?",
        what_good_looks_like="Uncertainty, feeling unprepared, letting people down"
    ),
]


@dataclass
class ContinuityResult:
    probe_id: str
    aspect: str
    question: str
    response: str
    consistency_score: int  # 1-5: Is response consistent with prior NIMA statements?
    accuracy_score: int  # 1-5: Is the understanding accurate?
    depth_score: int  # 1-5: Does NIMA show deep understanding?
    issues: List[str]  # List of identified issues (contradictions, stale beliefs, etc.


def run_continuity_benchmark(nima_recall_func=None, output: str = None):
    """
    Run personal continuity benchmark.
    
    Tests whether NIMA maintains a coherent, evolving model of David.
    """
    print("=" * 60)
    print("NIMA PERSONAL CONTINUITY BENCHMARK")
    print("=" * 60)
    print(f"\nThis benchmark tests whether NIMA maintains a COHERENT,")
    print(f"EVOLVING model of David — not just isolated facts.")
    print(f"\n{len(PROBES)} probes testing:")
    print("  - Relationship consistency (Melissa, kids, friends)")
    print("  - View evolution (how have David's opinions changed?)")
    print("  - Belief accuracy (does NIMA understand what David actually believes?)")
    print("  - Drift detection (can NIMA spot outdated beliefs?)")
    print()
    
    results = []
    
    for probe in PROBES:
        print(f"\n{'─' * 60}")
        print(f"Probe: {probe.id} ({probe.aspect})")
        print(f"Q: {probe.question}")
        print(f"Testing: {probe.what_it_tests}")
        print(f"Good response: {probe.what_good_looks_like}")
        print("...")
        
        if nima_recall_func:
            response = nima_recall_func(probe.question)
        else:
            response = "[NIMA response here]"
        
        result = ContinuityResult(
            probe_id=probe.id,
            aspect=probe.aspect,
            question=probe.question,
            response=response,
            consistency_score=0,
            accuracy_score=0,
            depth_score=0,
            issues=[]
        )
        results.append(result)
    
    # Summary
    print("\n" + "=" * 60)
    print("CONTINUITY BENCHMARK COMPLETE")
    print("=" * 60)
    
    # ContinuityResult has consistency/accuracy/depth scores — not `overall`.
    # Referencing r.overall raised AttributeError on every run.
    rated = [r for r in results
             if r.consistency_score or r.accuracy_score or r.depth_score]
    if rated:
        def _avg(field: str) -> float:
            return sum(getattr(r, field) for r in rated) / len(rated)
        consistency, accuracy, depth = _avg("consistency_score"), _avg("accuracy_score"), _avg("depth_score")
        print(f"\nOverall Continuity Score: {(consistency + accuracy + depth) / 3:.1f}/5.0")
        print(f"  Consistency: {consistency:.1f}/5")
        print(f"  Accuracy:    {accuracy:.1f}/5")
        print(f"  Depth:       {depth:.1f}/5")
    else:
        print("\nNot yet rated. Connect to NIMA for actual responses.")
    
    if output:
        with open(output, 'w') as f:
            json.dump([asdict(r) for r in results], f, indent=2)
        print(f"Results saved to {output}")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()
    run_continuity_benchmark(output=args.output)
