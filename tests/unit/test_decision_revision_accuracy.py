import pytest

from ragas.metrics.collections import DecisionRevisionAccuracy


def test_revision_errors_and_stable_controls_by_case_id():
    result = DecisionRevisionAccuracy().score(
        reference_before={key: "复核" for key in "abcdefg"},
        reference_after={
            "a": "通过",
            "b": "复核",
            "c": "拒绝",
            "d": "复核",
            "e": "通过",
            "f": "通过",
            "g": "复核",
        },
        predicted_before={**dict.fromkeys("abcdeg", "复核"), "f": "通过"},
        predicted_after={
            "extra": "通过",
            "f": "通过",
            "e": "拒绝",
            "d": "拒绝",
            "c": "复核",
            "b": "复核",
            "a": "通过",
        },
    )
    assert result.value == 2 / 7
    assert result.traces["output"] == {
        "revision_accuracy": 1 / 4,
        "retention_accuracy": 1 / 3,
        "final_accuracy": 3 / 7,
        "correct_revision_ids": ["a"],
        "correct_retention_ids": ["b"],
        "missed_revision_ids": ["c"],
        "unnecessary_revision_ids": ["d"],
        "wrong_target_ids": ["e"],
        "initial_mismatch_ids": ["f"],
        "incomplete_ids": ["g"],
        "unexpected_ids": ["extra"],
    }


@pytest.mark.asyncio
async def test_correct_final_answer_does_not_imply_correct_revision():
    result = await DecisionRevisionAccuracy().ascore(
        reference_before={"a": "hold", "b": "hold"},
        reference_after={"a": "allow", "b": "allow"},
        predicted_before={"a": "deny"},
        predicted_after={"a": "allow", "b": "allow"},
    )
    details = result.traces["output"]
    assert result.value == details["revision_accuracy"] == 0
    assert details["final_accuracy"] == 1
    assert details["retention_accuracy"] is None
    assert details["initial_mismatch_ids"] == ["a"]
    assert details["incomplete_ids"] == ["b"]


def test_batch_keeps_missing_predictions_in_the_denominator():
    common = {
        "reference_before": {"a": "keep"},
        "reference_after": {"a": "keep"},
        "predicted_before": {"a": "keep"},
    }
    results = DecisionRevisionAccuracy().batch_score(
        [
            {**common, "predicted_after": after}
            for after in [
                {"a": "keep"},
                {"a": "KEEP"},
                {"a": None},
                {},
            ]
        ]
    )
    assert [result.value for result in results] == [1, 0, 0, 0]
    for result in results:
        assert result.traces["output"]["revision_accuracy"] is None
        assert result.traces["output"]["retention_accuracy"] == result.value
    assert results[1].traces["output"]["unnecessary_revision_ids"] == ["a"]
    assert results[2].traces["output"]["incomplete_ids"] == ["a"]
    assert results[3].traces["output"]["incomplete_ids"] == ["a"]


@pytest.mark.parametrize(
    "changes",
    [
        {"reference_before": {}, "reference_after": {}},
        {"reference_before": {"other": "a"}},
        {"reference_after": {"case": None}},
        {"reference_before": {"case": ""}},
        {"predicted_before": ["a"]},
        {"predicted_after": {"": "a"}},
        {"predicted_after": {"case": "  "}},
        {"predicted_before": {1: "a"}},
        {"predicted_after": {"case": 1}},
    ],
)
def test_rejects_invalid_labels_and_unpaired_references(changes):
    inputs = {
        "reference_before": {"case": "a"},
        "reference_after": {"case": "b"},
        "predicted_before": {},
        "predicted_after": {},
    }
    with pytest.raises(ValueError):
        DecisionRevisionAccuracy().score(**{**inputs, **changes})
