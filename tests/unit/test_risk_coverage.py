from itertools import permutations

import pytest

from ragas.metrics.collections import RiskCoverageArea


def test_equal_scores_enter_together_in_any_order():
    metric = RiskCoverageArea()
    cohort = [(0.9, True), (0.6, False), (0.6, True), (0.2, False)]
    for rows in permutations(cohort):
        result = metric.score(
            confidences=[c for c, _ in rows], correct=[label for _, label in rows]
        )
        assert result.value == pytest.approx((0 + 2 / 3 + 1 / 2) / 4)
        assert result.traces == {
            "output": {
                "curve": [
                    {"threshold": 0.9, "accepted": 1, "coverage": 0.25, "risk": 0},
                    {"threshold": 0.6, "accepted": 3, "coverage": 0.75, "risk": 1 / 3},
                    {"threshold": 0.2, "accepted": 4, "coverage": 1, "risk": 0.5},
                ]
            }
        }


@pytest.mark.asyncio
async def test_error_high_in_the_ranking_costs_more():
    metric = RiskCoverageArea()
    low = await metric.ascore([1, 0], [True, False])
    high = await metric.ascore([1, 0], [False, True])
    assert low.value == 0.25
    assert high.value == 0.75


def test_batch_scores_each_cohort_independently():
    results = RiskCoverageArea().batch_score(
        [
            {"confidences": [0.5] * len(labels), "correct": labels}
            for labels in [[True], [False, False], [True, True, False]]
        ]
    )
    assert [r.value for r in results] == [0, 1, 1 / 3]


@pytest.mark.parametrize(
    ("scores", "labels"),
    [
        ([], []),
        ([0.5], []),
        ([0.5], [True, False]),
        ("1", [True]),
        ([1], "1"),
        ([True], [True]),
        (["0.5"], [True]),
        ([None], [True]),
        ([float("nan")], [True]),
        ([float("inf")], [True]),
        ([-0.1], [True]),
        ([1.1], [True]),
        ([0.2], [0]),
        ([0.3], ["False"]),
        ([0.2], [None]),
    ],
)
def test_reject_invalid_cohort(scores, labels):
    with pytest.raises(ValueError):
        RiskCoverageArea().score(confidences=scores, correct=labels)
