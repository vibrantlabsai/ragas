"""DataCompyScore must not depend on the order of the result rows."""

import pytest

try:
    from datacompy.core import Compare  # noqa: F401
except ImportError:
    try:
        from datacompy import Compare  # noqa: F401
    except ImportError:
        pytest.skip(
            "datacompy with Compare class not available", allow_module_level=True
        )

import pandas as pd

from ragas.dataset_schema import SingleTurnSample
from ragas.metrics._datacompy_score import DataCompyScore as LegacyDataCompyScore
from ragas.metrics.collections import DataCompyScore
from ragas.metrics.collections.datacompy_score.util import align_rows

REFERENCE = "region,total\nEU,10\nUS,20\nAPAC,30"
REORDERED = "region,total\nAPAC,30\nEU,10\nUS,20"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["rows", "columns"])
async def test_reordered_rows_score_like_the_reference(mode):
    # A GROUP BY without ORDER BY may return its rows in any order.
    metric = DataCompyScore(mode=mode, metric="f1")

    result = await metric.ascore(reference=REFERENCE, response=REORDERED)

    assert result.value == 1.0


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["rows", "columns"])
async def test_reordered_rows_match_columns_named_in_another_case(mode):
    # DataComPy compares column names case-insensitively, and so must the alignment.
    metric = DataCompyScore(mode=mode, metric="f1")

    result = await metric.ascore(
        reference=REFERENCE, response="REGION,TOTAL\nAPAC,30\nEU,10\nUS,20"
    )

    assert result.value == 1.0


@pytest.mark.asyncio
async def test_an_extra_row_counts_the_same_wherever_it_appears():
    metric = DataCompyScore(mode="rows", metric="f1")
    reference = "id,name\n1,Alice\n2,Bob"

    first = await metric.ascore(
        reference=reference, response="id,name\n9,Zed\n1,Alice\n2,Bob"
    )
    last = await metric.ascore(
        reference=reference, response="id,name\n1,Alice\n2,Bob\n9,Zed"
    )

    # recall = 2/2, precision = 2/3
    assert first.value == pytest.approx(0.8)
    assert last.value == pytest.approx(0.8)


@pytest.mark.asyncio
async def test_duplicate_rows_are_matched_one_to_one():
    metric = DataCompyScore(mode="rows", metric="recall")

    result = await metric.ascore(reference="v\n1\n1\n2", response="v\n2\n1")

    # Only one of the two reference rows `1` has a counterpart.
    assert result.value == pytest.approx(2 / 3)


@pytest.mark.asyncio
async def test_reordered_rows_with_a_wrong_column_still_credit_the_right_ones():
    metric = DataCompyScore(mode="columns", metric="f1")

    result = await metric.ascore(
        reference="id,name,age\n1,Alice,30\n2,Bob,25",
        response="id,name,age\n2,Bob,26\n1,Alice,31",
    )

    # id and name match, age does not.
    assert result.value == pytest.approx(2 / 3)


@pytest.mark.asyncio
async def test_legacy_metric_ignores_row_order():
    metric = LegacyDataCompyScore(mode="rows", metric="f1")

    score = await metric.single_turn_ascore(
        SingleTurnSample(reference=REFERENCE, response=REORDERED)
    )

    assert score == 1.0


def test_align_rows_pairs_missing_values():
    reference = pd.DataFrame({"a": [1.0, None], "b": ["x", "y"]})
    response = pd.DataFrame({"a": [None, 1.0], "b": ["y", "x"]})

    aligned_reference, aligned_response = align_rows(reference, response)

    pd.testing.assert_frame_equal(aligned_reference, aligned_response)


def test_align_rows_leaves_frames_without_shared_columns_alone():
    reference = pd.DataFrame({"a": [2, 1]})
    response = pd.DataFrame({"b": [1, 2]})

    aligned_reference, aligned_response = align_rows(reference, response)

    assert aligned_reference is reference
    assert aligned_response is response
