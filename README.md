# nima-bench

Benchmark suite for NIMA memory system. External to nima-core — testing only.

## Benchmarks

| Benchmark | Status | NIMA Score | Supermemory |
|-----------|--------|-----------|-------------|
| [LongMemEval](./longmemeval/) | 🔧 Ready to run | TBD | 81.6% |
| LoCoMo | 🔜 Planned | — | #1 |
| ConvoMem | 🔜 Planned | — | #1 |

## Quick start

```bash
cd longmemeval
bash download_data.sh
python eval.py --limit 50
```
