# nima-bench / longmemeval

Benchmarks for NIMA memory system. Lives **outside nima-core** — testing only.

## LongMemEval

[ICLR 2025](https://github.com/xiaowu0162/LongMemEval) — 500 questions testing long-term memory across multi-session conversations.

**Target:** Beat Supermemory's claimed 81.6%.

## v3 — Local Ollama Embeddings

Now uses **nomic-embed-text** via local Ollama (768-dim vectors). No external API required.

Previous versions used Voyage AI (512-dim). Upgrade by migrating your recall pipeline.

### Setup

```bash
# Ensure Ollama is running with nomic-embed-text
ollama pull nomic-embed-text

# Point at your nima-core (auto-detected if at default path)
export NIMA_CORE_PATH=~/.openclaw/workspace/nima-core

# LLM for answer generation
export NIMA_LLM_API_KEY=your_key
export NIMA_LLM_BASE_URL=https://api.minimaxi.chat/v1   # or openai, anthropic...
export NIMA_LLM_MODEL=MiniMax-M2.7-highspeed
```

### Run

```bash
# Quick recall-only test (~2 min) — no LLM needed
python recall_only.py

# With LLM answer generation (~5 min for 50 items)
python eval.py --limit 50 --output results_50.json

# Full (500 items, ~30 min)
python eval.py --output results_full.json

# Score existing results
python score.py results_50.json
```

### How it works

1. **Ingest** — each benchmark item's `haystack_sessions` are written as `MemoryNode` entries into an isolated per-item LadybugDB, with 768-dim nomic-embed-text vectors
2. **Recall** — vector similarity search (top-20) using Ollama embeddings
3. **Answer** — recalled memories + question → LLM → answer string (eval.py only)
4. **Score** — token F1 + contains match vs gold answer

### Env vars

| Variable | Default | Purpose |
|----------|---------|---------|
| `NIMA_CORE_PATH` | `~/.openclaw/workspace/nima-core` | Path to nima-core repo |
| `NIMA_LLM_API_KEY` | — | LLM API key |
| `NIMA_LLM_BASE_URL` | `https://api.openai.com/v1` | LLM base URL |
| `NIMA_LLM_MODEL` | `claude-haiku-4-5` | LLM model |

### Benchmark Results (recall_only, 10-item sample)

```
Recall Pass@20: 8/10 = 80.0%
```
