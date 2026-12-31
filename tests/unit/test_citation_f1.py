import pytest

from ragas.metrics.collections import CitationF1


def test_correct_sources_on_wrong_claims_receive_no_credit():
    result = CitationF1().score(
        reference_citations={"a": ["doc1"], "b": ["doc2"]},
        response_citations={"a": ["doc2"], "b": ["doc1"]},
    )
    assert result.value == 0
    assert result.traces["output"] == {
        "missing_links": [["a", "doc1"], ["b", "doc2"]],
        "unexpected_links": [["a", "doc2"], ["b", "doc1"]],
    }


@pytest.mark.asyncio
async def test_micro_average_with_multiple_sources_duplicates_and_extra_claim():
    result = await CitationF1().ascore(
        {"a": ["x", "y", "x"], "b": ["x"]},
        {"a": ["y", "y", "x"], "b": [], "other": ["z"]},
    )
    assert result.value == pytest.approx(2 / 3)
    assert result.traces["output"]["missing_links"] == [["b", "x"]]
    assert result.traces["output"]["unexpected_links"] == [["other", "z"]]


def test_batch_missing_and_exact_citations():
    results = CitationF1().batch_score(
        [
            {"reference_citations": {"签收": ["A"]}, "response_citations": response}
            for response in [{}, {"签收": ["a"]}, {"签收": ["A", "A"]}]
        ]
    )
    assert [r.value for r in results] == [0, 0, 1]


@pytest.mark.parametrize(
    "bad",
    [None, [], {"a": "source"}, {" ": ["x"]}, {1: ["x"]}, {"a": [""]}, {"a": [None]}],
)
def test_invalid_links_on_either_side(bad):
    good = {"a": ["x"]}
    for left, right in [(good, bad), (bad, good)]:
        with pytest.raises(ValueError):
            CitationF1().score(reference_citations=left, response_citations=right)


@pytest.mark.parametrize("reference", [{}, {"a": []}])
def test_empty_reference_is_undefined(reference):
    with pytest.raises(ValueError, match="reference"):
        CitationF1().score(reference_citations=reference, response_citations={})
