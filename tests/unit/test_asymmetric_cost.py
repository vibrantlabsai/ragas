import pytest

from ragas.metrics.collections import AsymmetricDecisionCost


@pytest.mark.asyncio
async def test_cost_and_error_attribution():
    result = await AsymmetricDecisionCost(1, 4).ascore(
        [True, False, False, True], [False, True, False, True]
    )
    assert result.value == 5 / 16
    assert result.traces == {
        "output": {
            "false_positive_indices": [0],
            "false_negative_indices": [1],
            "mean_cost": 1.25,
            "case_count": 4,
        }
    }


def test_equal_accuracy_different_costs_and_scale_invariance():
    inputs = [
        {"predictions": p, "references": [True, False]}
        for p in ([True, True], [False, False], [True, False])
    ]
    for scale in [1, 10]:
        results = AsymmetricDecisionCost(scale, 4 * scale).batch_score(inputs)
        assert [r.value for r in results] == [0.125, 0.5, 0.0]


def test_zero_cost_errors_still_appear_in_traces():
    result = AsymmetricDecisionCost(0, 1).score(predictions=[True], references=[False])
    assert result.value == 0
    assert result.traces["output"]["false_positive_indices"] == [0]


def test_normalize_before_summing():
    result = AsymmetricDecisionCost(1, 1e308).score(
        predictions=[False, False], references=[True, True]
    )
    assert result.value == 1
    assert result.traces["output"]["mean_cost"] == 1e308


@pytest.mark.parametrize(
    "costs",
    [(0, 0), (-1, 1), (1, float("nan")), (float("inf"), 1), (True, 1), (1, "2")],
)
def test_invalid_costs(costs):
    with pytest.raises(ValueError):
        AsymmetricDecisionCost(*costs)


@pytest.mark.parametrize("bad", [[], [True, False], [1], ["true"], [None], "A", None])
def test_require_aligned_boolean_decisions(bad):
    for left, right in [(bad, [True]), ([True], bad)]:
        with pytest.raises(ValueError):
            AsymmetricDecisionCost().score(predictions=left, references=right)
