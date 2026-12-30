"""Tests for deterministic retrieval of reference evidence."""

import pytest

from ragas.metrics.collections import ContextSpanRecall


@pytest.mark.asyncio
async def test_chinese_evidence_and_missing_reference_indices():
    result = await ContextSpanRecall().ascore(
        reference_contexts=["订单已取消", "款项已退回", "包裹已签收"],
        retrieved_contexts=["物流记录显示包裹已签收。", "订单已取消，款项尚未退回。"],
    )

    assert result.value == pytest.approx(2 / 3)
    assert result.reason == "Matched 2/3 distinct reference spans"
    assert result.traces == {
        "output": {
            "matches": [
                {"reference_index": 0, "retrieved_index": 1},
                {"reference_index": 2, "retrieved_index": 0},
            ],
            "missing_reference_indices": [1],
        }
    }


def test_duplicate_spans_and_passages_keep_first_indices():
    result = ContextSpanRecall().score(
        reference_contexts=[" ID  123 ", "ID 123", "ID 456"],
        retrieved_contexts=["", "Record ID\n123", "Record ID 123"],
    )

    assert result.value == 0.5
    assert result.traces["output"]["matches"] == [
        {"reference_index": 0, "retrieved_index": 1}
    ]
    assert result.traces["output"]["missing_reference_indices"] == [2]


def test_one_passage_can_cover_multiple_spans():
    result = ContextSpanRecall().score(
        reference_contexts=["订单已取消", "款项已退回"],
        retrieved_contexts=["订单已取消，款项已退回。"],
    )
    assert result.value == 1.0
    assert result.traces["output"]["missing_reference_indices"] == []


@pytest.mark.parametrize("passages", [[], ["order", "ID"], ["order id"]])
def test_no_match_for_empty_retrieval_split_spans_or_different_case(passages):
    result = ContextSpanRecall().score(
        reference_contexts=["order ID"], retrieved_contexts=passages
    )
    assert result.value == 0.0
    assert result.traces["output"]["missing_reference_indices"] == [0]


@pytest.mark.parametrize(
    "references, passages",
    [
        ([], []),
        (["  "], []),
        (["ok", ""], []),
        ("abc", []),
        ([None], []),
        (["abc"], "abc"),
        (["abc"], [None]),
    ],
)
def test_rejects_invalid_evidence(references, passages):
    with pytest.raises(ValueError):
        ContextSpanRecall().score(
            reference_contexts=references, retrieved_contexts=passages
        )
