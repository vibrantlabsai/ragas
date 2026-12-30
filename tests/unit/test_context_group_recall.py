import pytest

from ragas.metrics.collections import ContextGroupRecall


def test_multiple_alternatives_get_one_hit_at_first_rank():
    result = ContextGroupRecall().score(
        reference_context_groups=[["a", "b"], ["c"], ["d", "d"]],
        retrieved_context_ids=["x", "d", "b", "b", "a"],
    )
    assert result.value == pytest.approx(2 / 3)
    assert result.traces == {
        "output": {
            "matched_groups": [
                {"group_index": 0, "retrieved_index": 2},
                {"group_index": 2, "retrieved_index": 1},
            ],
            "missing_group_indices": [1],
        }
    }


@pytest.mark.asyncio
async def test_one_document_can_cover_two_annotated_requirements():
    result = await ContextGroupRecall().ascore([["a", "both"], ["b", "both"]], ["both"])
    assert result.value == 1


def test_batch_and_exact_ids():
    scores = ContextGroupRecall().batch_score(
        [
            {
                "reference_context_groups": [["A"], ["发票"]],
                "retrieved_context_ids": ids,
            }
            for ids in [[], ["a", " A", "发票"], ["发票", "A"]]
        ]
    )
    assert [score.value for score in scores] == [0, 0.5, 1]


@pytest.mark.parametrize(
    "groups",
    [
        [],
        [[]],
        ["abc"],
        "abc",
        None,
        [[" "]],
        [["a", 1]],
        [["a", "b"], ["b", "a", "a"]],
    ],
)
def test_invalid_groups(groups):
    with pytest.raises(ValueError):
        ContextGroupRecall().score(
            reference_context_groups=groups, retrieved_context_ids=[]
        )


@pytest.mark.parametrize("ids", ["abc", None, [None], [""], [True]])
def test_invalid_retrieval(ids):
    with pytest.raises(ValueError, match="retrieved_context_ids"):
        ContextGroupRecall().score(
            reference_context_groups=[["a"]], retrieved_context_ids=ids
        )
