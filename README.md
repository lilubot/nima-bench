# nima-bench

Benchmark suite for NIMA memory system. External to nima-core — testing only.

## Benchmarks

| Benchmark | Status | NIMA Score | Supermemory |
|-----------|--------|-----------|-------------|
| [LongMemEval](./longmemeval/) | ✅ Ready to run | 80.0% (recall-only) | 81.6% |
| LoCoMo | 🔜 Planned | — | #1 |
| ConvoMem | 🔜 Planned | — | #1 |

## v3 — Local Ollama Embeddings

LongMemEval now uses **nomic-embed-text via Ollama** (768-dim) instead of Voyage AI (512-dim). Fully local, no external API needed.

## Quick start

```bash
cd longmemeval
# Ensure Ollama is running with nomic-embed-text
ollama pull nomic-embed-text

# Quick recall test (~2 min)
python recall_only.py

# Full eval with LLM (~30 min)
python eval.py --limit 50
```
