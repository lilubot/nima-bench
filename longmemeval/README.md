# nima-bench / longmemeval

Benchmarks for NIMA memory system. Lives **outside nima-core** — testing only.

## LongMemEval

[ICLR 2025](https://github.com/xiaowu0162/LongMemEval) — 500 questions testing long-term memory across multi-session conversations.

**Target:** Beat Supermemory's claimed 81.6%.

### Setup

```bash
pip install real_ladybug openai

# Point at your nima-core (auto-detected if at default path)
export NIMA_CORE_PATH=~/.openclaw/workspace/nima-core

# LLM for answer generation
export NIMA_LLM_API_KEY=your_key
export NIMA_LLM_BASE_URL=https://api.minimaxi.chat/v1   # or openai, anthropic...
export NIMA_LLM_MODEL=MiniMax-M2.7-highspeed
```

### Run

```bash
bash download_data.sh

# Quick (50 items, ~5 min)
python eval.py --limit 50 --output results_50.json

# Full (500 items, ~30 min)
python eval.py --output results_full.json

# Score existing results
python score.py results_50.json
```

### How it works

1. **Ingest** — each benchmark item's `haystack_sessions` are written as `MemoryNode` entries into an isolated per-item LadybugDB
2. **Recall** — calls `ladybug_recall.py` via subprocess with `NIMA_LADYBUG_DB` pointing at the isolated DB → production recall path (vector → hybrid → FTS)
3. **Answer** — recalled memories + question → LLM → answer string
4. **Score** — token F1 + contains match vs gold answer

### Env vars

| Variable | Default | Purpose |
|----------|---------|---------|
| `NIMA_CORE_PATH` | `~/.openclaw/workspace/nima-core` | Path to nima-core repo |
| `NIMA_RECALL_SCRIPT` | auto from NIMA_CORE_PATH | Path to ladybug_recall.py |
| `NIMA_LLM_API_KEY` | — | LLM API key |
| `NIMA_LLM_BASE_URL` | `https://api.openai.com/v1` | LLM base URL |
| `NIMA_LLM_MODEL` | `gpt-4o-mini` | LLM model |
