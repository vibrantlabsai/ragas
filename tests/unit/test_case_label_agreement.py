"""Agreement for independently exported predictions and reviewer labels."""

import pytest

from ragas.metrics.collections import CaseLabelAgreement


@pytest.mark.asyncio
async def test_matches_by_id_and_separates_missing_and_unexpected_cases():
    result = await CaseLabelAgreement().ascore(
        reference_labels={"a": "通过", "b": "拒绝", "c": "通过", "d": "复核"},
        predicted_labels={"d": "复核", "b": "通过", "a": "通过", "extra": "拒绝"},
    )

    assert result.value == 0.5
    assert result.traces["output"] == {
        "coverage": 0.75,
        "agreement_on_covered": pytest.approx(2 / 3),
        "disagreement_ids": ["b"],
        "missing_ids": ["c"],
        "unexpected_ids": ["extra"],
    }


def test_reordered_labels_still_agree():
    result = CaseLabelAgreement().score(
        reference_labels={"a": "pass", "b": "fail"},
        predicted_labels={"b": "fail", "a": "pass"},
    )
    assert result.value == 1.0
    assert result.traces["output"]["coverage"] == 1.0


def test_skipping_a_case_cannot_improve_the_full_set_score():
    metric = CaseLabelAgreement()
    references = {"a": "pass", "b": "fail"}
    wrong, skipped = metric.batch_score(
        [
            {
                "reference_labels": references,
                "predicted_labels": {"a": "pass", "b": label},
            }
            for label in ("pass", None)
        ]
    )
    assert wrong.value == skipped.value == 0.5
    assert wrong.traces["output"]["disagreement_ids"] == ["b"]
    assert skipped.traces["output"]["missing_ids"] == ["b"]
    assert skipped.traces["output"]["agreement_on_covered"] == 1.0


@pytest.mark.parametrize("predictions", [{}, {"outside": "pass"}, {"a": None}])
def test_no_covered_cases(predictions):
    result = CaseLabelAgreement().score(
        reference_labels={"a": "pass"}, predicted_labels=predictions
    )
    assert result.value == 0.0
    assert result.traces["output"]["coverage"] == 0.0
    assert result.traces["output"]["agreement_on_covered"] is None


def test_explicit_abstention_is_a_label_and_case_is_preserved():
    result = CaseLabelAgreement().score(
        reference_labels={"a": "review", "b": "PASS"},
        predicted_labels={"a": "review", "b": "pass"},
    )
    assert result.value == 0.5
    assert result.traces["output"]["disagreement_ids"] == ["b"]


@pytest.mark.parametrize(
    "references, predictions",
    [
        ({}, {}),
        (["pass"], {}),
        ({"a": "pass"}, ["pass"]),
        ({"a": None}, {}),
        ({" ": "pass"}, {}),
        ({"a": "pass"}, {1: "pass"}),
        ({"a": "pass"}, {"a": " "}),
        ({"a": "pass"}, {"a": False}),
    ],
)
def test_rejects_invalid_inputs(references, predictions):
    with pytest.raises(ValueError):
        CaseLabelAgreement().score(
            reference_labels=references, predicted_labels=predictions
        )
