import math

import pytest

from ragas.dataset_schema import SingleTurnSample
from ragas.metrics._retrieval_metrics import (
    MRRScore,
    NDCGScore,
    PrecisionAtK,
    RecallAtK,
    _ndcg,
    _precision_at_k,
    _recall_at_k,
    _reciprocal_rank,
)


def test_ndcg_perfect_ranking_is_one():
    assert _ndcg(["a", "b", "c"], {"a", "b"}, k=3) == pytest.approx(1.0)


def test_ndcg_missed_relevant_document_lowers_score():
    # doc_7 is relevant but never retrieved, so the ideal ranking has two hits.
    score = _ndcg(["doc_1", "doc_3", "doc_4"], {"doc_1", "doc_7"}, k=3)
    assert score == pytest.approx(1 / (1 + 1 / math.log2(3)))


def test_ndcg_ideal_is_capped_at_k():
    # Three relevant documents but k=1: the ideal only has one slot.
    assert _ndcg(["a", "x"], {"a", "b", "c"}, k=1) == pytest.approx(1.0)


def test_ndcg_without_k_uses_all_relevant():
    score = _ndcg(["a"], {"a", "b"})
    assert score == pytest.approx(1 / (1 + 1 / math.log2(3)))


def test_ndcg_no_relevant_documents_is_zero():
    assert _ndcg(["a", "b"], set(), k=2) == 0.0
    assert _ndcg(["a", "b"], {"z"}, k=2) == 0.0


def test_ndcg_duplicates_do_not_exceed_one():
    assert _ndcg(["a", "a", "a"], {"a"}, k=3) == pytest.approx(1.0)


def test_recall_duplicates_do_not_exceed_one():
    assert _recall_at_k(["doc_1", "doc_1"], {"doc_1"}, k=2) == pytest.approx(1.0)


def test_recall_partial():
    assert _recall_at_k(["a", "x", "b"], {"a", "b", "c", "d"}, k=2) == 0.25


def test_recall_empty_relevant_is_zero():
    assert _recall_at_k(["a"], set(), k=1) == 0.0


def test_precision_duplicates_counted_once():
    assert _precision_at_k(["a", "a", "x"], {"a"}, k=3) == pytest.approx(0.5)


def test_precision_empty_retrieved_is_zero():
    assert _precision_at_k([], {"a"}, k=3) == 0.0


def test_reciprocal_rank():
    assert _reciprocal_rank(["x", "y", "a"], {"a"}) == pytest.approx(1 / 3)
    assert _reciprocal_rank(["x"], {"a"}) == 0.0


def test_k_counts_distinct_ids():
    # The repeated "x" takes one slot, so "a" is the second distinct ID.
    retrieved, relevant = ["x", "x", "a"], {"a"}
    assert _recall_at_k(retrieved, relevant, k=2) == pytest.approx(1.0)
    assert _precision_at_k(retrieved, relevant, k=2) == pytest.approx(0.5)
    assert _ndcg(retrieved, relevant, k=2) == pytest.approx(1 / math.log2(3))
    assert _reciprocal_rank(retrieved, relevant) == pytest.approx(0.5)


SAMPLE = SingleTurnSample(
    user_input="q",
    retrieved_context_ids=["doc_1", "doc_3", "doc_7", "doc_2", "doc_9"],
    reference_context_ids=["doc_1", "doc_7"],
)


def test_metric_classes_on_sample():
    ideal = 1 + 1 / math.log2(3)
    assert NDCGScore(k=5).single_turn_score(SAMPLE) == pytest.approx(
        (1 + 1 / math.log2(4)) / ideal
    )
    assert MRRScore().single_turn_score(SAMPLE) == pytest.approx(1.0)
    assert PrecisionAtK(k=5).single_turn_score(SAMPLE) == pytest.approx(0.4)
    assert RecallAtK(k=2).single_turn_score(SAMPLE) == pytest.approx(0.5)


def test_missing_ids_raise():
    sample = SingleTurnSample(user_input="q", reference_context_ids=["a"])
    with pytest.raises(ValueError):
        NDCGScore().single_turn_score(sample)
