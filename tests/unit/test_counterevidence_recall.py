import pytest

from ragas.metrics.collections import CounterevidenceRecall


def test_retrieval_and_decision_errors_are_separate():
    result = CounterevidenceRecall().score(
        reference_decisions={
            "凭证甲": "accept",
            "凭证乙": "exclude",
            "凭证丙": "accept",
            "凭证丁": "exclude",
            "凭证戊": "accept",
            "凭证己": "exclude",
        },
        retrieved_context_ids=[
            "凭证己",
            "凭证丙",
            "凭证甲",
            "凭证丁",
            "凭证甲",
            "凭证乙",
            "other",
        ],
        predicted_decisions={
            "凭证甲": "accept",
            "凭证乙": "accept",
            "凭证丙": "exclude",
            "凭证戊": "accept",  # A decision alone cannot prove retrieval.
            "凭证己": "exclude",
            "other": "accept",
        },
    )
    assert result.value == 5 / 6
    assert result.traces["output"] == {
        "correct_disposition_rate": 2 / 6,
        "correct_ids": ["凭证甲", "凭证己"],
        "missing_ids": ["凭证戊"],
        "unassessed_ids": ["凭证丁"],
        "wrongly_accepted_ids": ["凭证乙"],
        "wrongly_excluded_ids": ["凭证丙"],
        "unretrieved_decision_ids": ["凭证戊"],
    }


@pytest.mark.asyncio
async def test_retrieval_can_be_perfect_with_every_decision_wrong():
    result = await CounterevidenceRecall().ascore(
        reference_decisions={"a": "accept", "b": "exclude"},
        retrieved_context_ids=["a", "b"],
        predicted_decisions={"a": "exclude", "b": "accept"},
    )
    assert result.value == 1
    assert result.traces["output"]["correct_disposition_rate"] == 0


def test_batch_keeps_cases_separate_and_compares_ids_exactly():
    inputs = [
        {
            "reference_decisions": {"a": "accept"},
            "retrieved_context_ids": ids,
            "predicted_decisions": {"a": "accept"},
        }
        for ids in [[], ["A"], ["a", "a"]]
    ]
    results = CounterevidenceRecall().batch_score(inputs)
    assert [result.value for result in results] == [0, 0, 1]
    assert [r.traces["output"]["correct_disposition_rate"] for r in results] == [
        0,
        0,
        1,
    ]


@pytest.mark.parametrize(
    "field, value",
    [
        ("reference_decisions", {}),
        ("reference_decisions", ["a"]),
        ("reference_decisions", {" ": "accept"}),
        ("reference_decisions", {"a": "unknown"}),
        ("retrieved_context_ids", "a"),
        ("retrieved_context_ids", ["\t"]),
        ("retrieved_context_ids", [None]),
        ("predicted_decisions", None),
        ("predicted_decisions", {1: "accept"}),
        ("predicted_decisions", {"a": "ACCEPT"}),
    ],
)
def test_invalid_annotations(field, value):
    inputs = {
        "reference_decisions": {"a": "accept"},
        "retrieved_context_ids": ["a"],
        "predicted_decisions": {},
    }
    inputs[field] = value
    with pytest.raises(ValueError, match=field):
        CounterevidenceRecall().score(**inputs)
