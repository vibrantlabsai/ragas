import pytest

from ragas.metrics.collections import UnwantedContextRate


def test_cutoff_and_repeated_exposure():
    result = UnwantedContextRate(k=3).score(
        retrieved_context_ids=["old", "new", "old", "other"],
        excluded_context_ids=["old", "old", "other"],
    )
    assert result.value == pytest.approx(2 / 3)
    assert result.traces == {
        "output": {"excluded_ranks": [1, 3], "evaluated_positions": 3}
    }


@pytest.mark.asyncio
async def test_short_list_uses_only_actual_positions():
    result = await UnwantedContextRate(k=10).ascore(["draft"], ["draft"])
    assert result.value == 1


def test_batch_uses_per_query_exclusions():
    results = UnwantedContextRate().batch_score(
        [
            {"retrieved_context_ids": ["v1", "v2"], "excluded_context_ids": banned}
            for banned in [["V1"], ["v2"], ["v1", "v2"]]
        ]
    )
    assert [r.value for r in results] == [0, 0.5, 1]


@pytest.mark.parametrize("k", [True, 0, -1, 1.5, "2"])
def test_invalid_cutoffs(k):
    with pytest.raises(ValueError):
        UnwantedContextRate(k=k)


@pytest.mark.parametrize("bad", [None, [], [" "], [0], [False], "id"])
def test_missing_results_or_bad_annotations(bad):
    for ids, excluded in [(bad, ["a"]), (["a"], bad)]:
        with pytest.raises(ValueError):
            UnwantedContextRate().score(
                retrieved_context_ids=ids, excluded_context_ids=excluded
            )
