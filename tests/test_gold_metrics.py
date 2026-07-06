"""Tests for the gold-ID R@K metric and corpus integrity.

Hermetic: synthetic.gold imports NIMA/Ollama only inside functions, so the
pure metrics + corpus data import without the stack running.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from synthetic.gold import CORPUS, QUESTIONS, covered_at_k, gold_hit_rank, recall_at_k


# ── metric ───────────────────────────────────────────────────────────────────

def test_gold_at_rank_1():
    assert gold_hit_rank([7, 3, 9], [7]) == 1


def test_gold_deeper_in_list():
    assert gold_hit_rank([1, 2, 3, 4], [3]) == 3


def test_gold_absent():
    assert gold_hit_rank([1, 2, 3], [99]) is None


def test_multi_gold_takes_first_occurrence():
    # either gold id counts; rank is the earliest one in the ranking
    assert gold_hit_rank([5, 8, 2], [2, 8]) == 2


def test_recall_at_k_respects_rank():
    hr = gold_hit_rank([10, 11, 12], [12])  # rank 3
    assert hr == 3
    assert recall_at_k(hr, 1) is False
    assert recall_at_k(hr, 5) is True
    assert recall_at_k(hr, 10) is True


def test_recall_at_k_miss_is_false():
    assert recall_at_k(None, 20) is False


def test_mrr_from_rank():
    hr = gold_hit_rank([1, 2, 3], [3])
    mrr = 1.0 / hr if hr is not None else 0.0
    assert abs(mrr - (1.0 / 3.0)) < 1e-9


# ── corpus integrity (catches typos in gold keys / duplicate keys) ───────────

def test_corpus_keys_unique():
    keys = [m.key for m in CORPUS]
    assert len(keys) == len(set(keys)), "duplicate memory keys in CORPUS"


def test_every_gold_key_exists():
    corpus_keys = {m.key for m in CORPUS}
    for q in QUESTIONS:
        assert q.gold, f"question has no gold: {q.q!r}"
        for g in q.gold:
            assert g in corpus_keys, f"gold key {g!r} for {q.q!r} not in CORPUS"


def test_difficulties_valid():
    assert all(q.difficulty in {"easy", "medium", "hard", "adversarial"} for q in QUESTIONS)


# ── multi-hop coverage metric + mode integrity ───────────────────────────────

def test_covered_at_k_all_present():
    assert covered_at_k([3, 1, 2, 9], [1, 2, 3], 4) is True


def test_covered_at_k_one_missing():
    assert covered_at_k([3, 1, 9], [1, 2, 3], 3) is False


def test_covered_at_k_respects_k():
    # gold id 2 sits at rank 4, so it is covered at k=4 but not k=3
    assert covered_at_k([1, 3, 9, 2], [1, 2], 4) is True
    assert covered_at_k([1, 3, 9, 2], [1, 2], 3) is False


def test_covered_at_k_empty_gold_is_false():
    assert covered_at_k([1, 2, 3], [], 3) is False


def test_modes_valid():
    assert all(q.mode in {"any", "all"} for q in QUESTIONS)


def test_all_mode_questions_are_multi_gold():
    # a mode="all" question with a single gold would be pointless
    for q in QUESTIONS:
        if q.mode == "all":
            assert len(q.gold) >= 2, f"{q.q!r} is mode=all but has <2 gold keys"
