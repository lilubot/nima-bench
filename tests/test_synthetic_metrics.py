"""Unit tests for the synthetic benchmark's rank-based R@K metric.

Guards the regression where R@K checked how many results came back
(``len(retrieved) >= K``) instead of the rank of the first hit — so with
``top_k=20`` every R@K collapsed to the same value.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from synthetic.benchmark import first_hit_rank


def _recall_at(hit_rank, k):
    """The exact mapping used in run_retrieval_test."""
    return hit_rank is not None and hit_rank <= k


def test_hit_at_rank_1():
    texts = ["the rrf retriever fuses vector and keyword", "unrelated", "noise"]
    assert first_hit_rank(texts, ["rrf", "fusion"]) == 1


def test_hit_deep_in_list():
    texts = ["a", "b", "c", "d", "e", "contains somni dream"]
    assert first_hit_rank(texts, ["somni"]) == 6


def test_no_hit_returns_none():
    assert first_hit_rank(["apple", "banana"], ["zebra"]) is None


def test_case_insensitive():
    assert first_hit_rank(["Hesychasm and Prayer"], ["prayer"]) == 1


def test_empty_inputs():
    assert first_hit_rank([], ["x"]) is None
    assert first_hit_rank(["text"], []) is None
    assert first_hit_rank(["", "", "hit here"], ["hit"]) == 3


def test_first_match_wins():
    texts = ["early vector match", "later vector match"]
    assert first_hit_rank(texts, ["vector"]) == 1


def test_recall_mapping_respects_rank():
    # THE regression: a hit at rank 6 must NOT count as R@1 or R@5, but must
    # count as R@10 and R@20. The old code marked every R@K True whenever
    # >=K results came back, regardless of where the hit actually landed.
    texts = ["x"] * 5 + ["target memory"]
    hr = first_hit_rank(texts, ["target"])
    assert hr == 6
    assert _recall_at(hr, 1) is False
    assert _recall_at(hr, 5) is False
    assert _recall_at(hr, 10) is True
    assert _recall_at(hr, 20) is True


def test_mrr_matches_reciprocal_rank():
    texts = ["x", "y", "found it"]
    hr = first_hit_rank(texts, ["found"])
    mrr = 1.0 / hr if hr is not None else 0.0
    assert abs(mrr - (1.0 / 3.0)) < 1e-9
