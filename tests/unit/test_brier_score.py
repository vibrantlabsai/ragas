import pytest

from ragas.metrics.collections import BrierScore


def test_unthresholded_forecasts_expose_per_case_loss():
    result = BrierScore().score(
        probabilities=[0.8, 0.9, 0.1], outcomes=[True, False, False]
    )
    assert result.value == pytest.approx((0.04 + 0.81 + 0.01) / 3)
    assert result.traces["output"]["squared_errors"] == pytest.approx(
        [0.04, 0.81, 0.01]
    )


@pytest.mark.asyncio
async def test_changing_positive_class_preserves_the_score():
    scorer = BrierScore()
    first = await scorer.ascore([0.8, 0.3], [True, True])
    second = await scorer.ascore([0.2, 0.7], [False, False])
    assert first.value == pytest.approx(second.value)


def test_cohorts_are_averaged_separately():
    results = BrierScore().batch_score(
        [
            {"probabilities": ps, "outcomes": [False, True]}
            for ps in [[0, 1], [1, 0], [0.5, 0.5]]
        ]
    )
    assert [r.value for r in results] == [0, 1, 0.25]


@pytest.mark.parametrize(
    "ps,ys",
    [
        ([], []),
        ([0.1], []),
        ([0.1], [False, True]),
        ("1", [True]),
        ([0], None),
        ([True], [True]),
        ([-0.01], [False]),
        ([1.1], [True]),
        ([float("nan")], [False]),
        ([float("inf")], [True]),
        (["0.4"], [False]),
        ([0.1], [1]),
        ([0.1], [None]),
    ],
)
def test_invalid_inputs(ps, ys):
    with pytest.raises(ValueError):
        BrierScore().score(probabilities=ps, outcomes=ys)
