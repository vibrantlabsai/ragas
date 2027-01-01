from itertools import permutations

import pytest

from ragas.metrics.collections import AveragePrefixOverlap


@pytest.mark.asyncio
async def test_prefix_overlap_matches_direct_intersections():
    baseline = ["a", "b", "c"]
    metric = AveragePrefixOverlap()
    for ranking in permutations(["a", "b", "c", "x"], 3):
        expected = [len(set(baseline[:d]) & set(ranking[:d])) / d for d in range(1, 4)]
        result = await metric.ascore(baseline, list(ranking))
        assert result.traces == {"output": {"overlap_by_depth": expected}}
        assert result.value == pytest.approx(sum(expected) / 3)
        assert (await metric.ascore(list(ranking), baseline)).value == result.value


def test_prefix_overlap_distinguishes_order_and_case():
    metric = AveragePrefixOverlap()
    results = metric.batch_score(
        [
            {"baseline_ids": ["甲", "A"], "candidate_ids": ids}
            for ids in [["甲", "A"], ["A", "甲"], ["乙", "a"]]
        ]
    )
    assert [result.value for result in results] == [1.0, 0.5, 0.0]


@pytest.mark.parametrize(
    "bad", [[], "ab", ["a"], ["a", "a"], ["a", " "], ["a", 1], ["b", None]]
)
def test_invalid_rankings(bad):
    metric = AveragePrefixOverlap()
    for left, right in [(bad, ["a", "b"]), (["a", "b"], bad)]:
        with pytest.raises(ValueError):
            metric.score(baseline_ids=left, candidate_ids=right)
