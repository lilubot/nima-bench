"""
Embedding utilities for nima-bench.
Wraps nima_core.embeddings with robust error handling and retry logic.
"""
import sys, os, time
sys.path.insert(0, os.path.expanduser('~/.openclaw/workspace/nima-core'))
from nima_core.embeddings import embed_batch as _embed_batch, EMBEDDING_DIM

BATCH_SIZE = 50  # Smaller batches for stability
MAX_TEXT_LEN = 6000  # Conservative limit for Ollama nomic-embed-text

def embed_texts_safe(texts: list[str]) -> list[list[float]]:
    """
    Embed texts with robust error handling.
    - Splits into small batches
    - Truncates very long texts
    - Falls back to individual embedding on batch failure
    """
    if not texts:
        return []

    # Truncate long texts first
    truncated = []
    for t in texts:
        if len(t) > MAX_TEXT_LEN:
            t = t[:MAX_TEXT_LEN]
        truncated.append(t)

    # Try batch first, fall back to individual
    try:
        return _embed_batch_with_retry(truncated, batch_size=BATCH_SIZE)
    except Exception as e:
        print(f"  embed warning: batch failed ({e}), falling back to individual", file=sys.stderr)
        return [_safe_embed_one(t) for t in truncated]

def _embed_batch_with_retry(texts: list[str], batch_size: int = 50) -> list[list[float]]:
    """Batch embed with retry on failure."""
    results = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        for attempt in range(3):
            try:
                embs = _embed_batch(batch)
                results.extend(embs)
                break
            except Exception as e:
                if attempt == 2:
                    # Give up on this batch, embed individually
                    for t in batch:
                        results.append(_safe_embed_one(t))
                else:
                    time.sleep(0.5 * (attempt + 1))  # backoff
    return results

def _safe_embed_one(text: str) -> list[float]:
    """Embed a single text, return zeros on failure."""
    try:
        return _embed_batch([text])[0]
    except Exception:
        return [0.0] * EMBEDDING_DIM
