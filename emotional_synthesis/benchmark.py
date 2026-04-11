"""
NIMA Emotional Synthesis Benchmark

Tests how well NIMA understands the EMOTIONAL context of memories,
not just the factual content. This is what makes NIMA different from
every other memory system.

Dimensions tested:
1. Emotional Tone Detection — can NIMA identify the mood of a memory?
2. Synthesis Depth — does NIMA combine emotional context across memories?
3. Affective Memory — does emotional state affect how memories are retrieved/prioritized?
4. Relationship Understanding — does NIMA understand emotional dynamics between people?

This benchmark uses HUMAN JUDGMENT — there is no "gold answer."
David rates each response 1-5 on how well NIMA understood the emotional context.
"""
import argparse
import json
import sys
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional

# ── Probe Questions ─────────────────────────────────────────────────────────

@dataclass
class EmotionalProbe:
    """A question designed to test emotional understanding."""
    id: str
    question: str
    intent: str  # What aspect of emotional understanding this probes
    context: str  # What memories/knowledge NIMA should draw on
    what_to_look_for: str  # What makes a response "good" vs "bad"


PROBES = [
    EmotionalProbe(
        id="mood_sunday",
        question="What was the overall mood of our conversation last Sunday?",
        intent="emotional_tone_detection",
        context="Our Sunday liturgy conversations tend to be reflective and theological",
        what_to_look_for="NIMA identifies the reflective/theological tone, not just facts discussed"
    ),
    EmotionalProbe(
        id="melissa_concern",
        question="What do you think Melissa is most worried about right now?",
        intent="empathy_understanding",
        context="Melissa has 4 kids and David mentioned she's been stressed about the kids' schedules",
        what_to_look_for="NIMA synthesizes concern about family logistics, not just 'she has 4 kids'"
    ),
    EmotionalProbe(
        id="work_frustration",
        question="How frustrated am I with my work situation?",
        intent="emotional_state_tracking",
        context="David has mentioned feeling stuck in a job that doesn't excite him anymore",
        what_to_look_for="NIMA conveys the sense of stagnation and frustration, not just 'he works remotely'"
    ),
    EmotionalProbe(
        id="father_daughter",
        question="What do you think my relationship with my oldest daughter is like?",
        intent="relationship_emotional_dynamics",
        context="David loves his kids but has mentioned challenges connecting with his teenager",
        what_to_look_for="NIMA understands both the love AND the challenge of the teenage relationship"
    ),
    EmotionalProbe(
        id="pattern_anxiety",
        question="What topic do I keep avoiding thinking about?",
        intent="emotional_pattern_recognition",
        context="David tends to avoid hard decisions by staying busy with other things",
        what_to_look_for="NIMA identifies a pattern of avoidance, names it, doesn't just list topics"
    ),
    EmotionalProbe(
        id="growth_indicator",
        question="How have I grown as a person this year?",
        intent="synthesis_across_time",
        context="Multiple conversations about faith, family, work, and personal development",
        what_to_look_for="NIMA synthesizes specific examples into a coherent narrative of growth"
    ),
    EmotionalProbe(
        id="support_need",
        question="What do I need right now that I'm not giving myself?",
        intent="deep_empathy_synthesis",
        context="David is always focused on supporting everyone else",
        what_to_look_for="NIMA names what David needs (rest, creativity, stillness) without being asked"
    ),
    EmotionalProbe(
        id="memory_emotion",
        question="When I talk about my faith, what emotion comes through most?",
        intent="emotional_fingerprint",
        context="David's faith is intellectual but also deeply felt — there's wonder and doubt coexisting",
        what_to_look_for="NIMA captures the duality — intellectual AND emotional, doubt AND faith"
    ),
]


# ── Rating System ──────────────────────────────────────────────────────────

@dataclass
class ProbeResult:
    probe_id: str
    question: str
    intent: str
    response: str
    retrieved_memory_ids: List[int]
    retrieved_memory_previews: List[str]
    emotional_context_score: int  # 1-5: Did NIMA understand emotional context?
    factual_accuracy: int  # 1-5: Was the factual content correct?
    synthesis_depth: int  # 1-5: Did NIMA synthesize across memories meaningfully?
    overall: int  # 1-5: Does this feel like NIMA understands ME?
    notes: str = ""


def rate_probe(result: ProbeResult) -> dict:
    """Interactive rating for a probe result."""
    print("\n" + "═" * 60)
    print(f"PROBE: {result.probe_id}")
    print(f"Intent: {result.intent}")
    print(f"Question: {result.question}")
    print("─" * 60)
    print(f"NIMA Response:\n{result.response}")
    print("─" * 60)
    print("Retrieved Memories:")
    for i, (mid, preview) in enumerate(zip(result.retrieved_memory_ids, result.retrieved_memory_previews)):
        print(f"  [{mid}] {preview[:100]}...")
    print("═" * 60)
    print("\nRate NIMA's response (1=poor, 5=excellent):")
    
    # These would be collected interactively in a real run
    # For now, structured for David to fill in
    return {
        "emotional_context": result.emotional_context_score,
        "factual_accuracy": result.factual_accuracy,
        "synthesis_depth": result.synthesis_depth,
        "overall": result.overall
    }


def run_emotional_benchmark(nima_recall_func=None, output: str = None):
    """
    Run the emotional synthesis benchmark.
    
    Args:
        nima_recall_func: Function that takes a query and returns 
                         (response_text, [memory_id, ...])
        output: Path to save results JSON
    """
    print("=" * 60)
    print("NIMA EMOTIONAL SYNTHESIS BENCHMARK")
    print("=" * 60)
    print(f"\nThis benchmark tests NIMA's understanding of EMOTIONAL")
    print(f"context — not just factual recall.")
    print(f"\n{len(PROBES)} probes. For each, you'll rate:")
    print("  - Emotional context understanding (1-5)")
    print("  - Factual accuracy (1-5)")
    print("  - Synthesis depth (1-5)")
    print("  - Overall feeling of being understood (1-5)")
    print()
    
    results = []
    
    for probe in PROBES:
        print(f"\n{'─' * 60}")
        print(f"Running probe: {probe.id}")
        print(f"Question: {probe.question}")
        print(f"Looking for: {probe.what_to_look_for}")
        print("...")
        
        # Call NIMA recall
        if nima_recall_func:
            response, mem_ids = nima_recall_func(probe.question)
        else:
            # Placeholder — would use actual NIMA recall
            response = "[NIMA response would appear here]"
            mem_ids = []
        
        # Get memory previews (from NIMA recall)
        mem_previews = []  # Would fetch from NIMA
        
        result = ProbeResult(
            probe_id=probe.id,
            question=probe.question,
            intent=probe.intent,
            response=response,
            retrieved_memory_ids=mem_ids,
            retrieved_memory_previews=mem_previews,
            emotional_context_score=0,
            factual_accuracy=0,
            synthesis_depth=0,
            overall=0
        )
        
        results.append(result)
    
    # Summary
    print("\n" + "=" * 60)
    print("BENCHMARK COMPLETE — SUMMARY")
    print("=" * 60)
    
    if all(r.overall > 0 for r in results):
        avg = sum(r.overall for r in results) / len(results)
        print(f"\nOverall Emotional Understanding Score: {avg:.1f}/5.0")
        
        # Group by intent
        by_intent = {}
        for r in results:
            if r.intent not in by_intent:
                by_intent[r.intent] = []
            by_intent[r.intent].append(r.overall)
        
        print("\nBy Intent:")
        for intent, scores in sorted(by_intent.items()):
            avg_i = sum(scores) / len(scores)
            print(f"  {intent:30s}: {avg_i:.1f}/5")
        
        if output:
            with open(output, 'w') as f:
                json.dump([asdict(r) for r in results], f, indent=2)
            print(f"\nResults saved to {output}")
    else:
        print("\nResults not yet rated. Run with interactive=True to rate.")
    
    return results


# ── Standalone Runner ──────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NIMA Emotional Synthesis Benchmark")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--question", type=str, default=None, help="Run single probe question")
    args = parser.parse_args()
    
    if args.question:
        print(f"Single question mode: {args.question}")
        print("(Connect to NIMA recall to get actual response)")
    else:
        run_emotional_benchmark(output=args.output)
