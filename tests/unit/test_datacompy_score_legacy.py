"""Tests for legacy DataCompyScore metric (ragas.metrics.DataCompyScore)."""

import pytest

# Skip all tests in this module if datacompy Compare is not available
# datacompy >= 0.14 moved Compare to datacompy.core
try:
    from datacompy.core import Compare  # noqa: F401
except ImportError:
    try:
        from datacompy import Compare  # noqa: F401
    except ImportError:
        pytest.skip(
            "datacompy with Compare class not available", allow_module_level=True
        )

from ragas.dataset_schema import SingleTurnSample
from ragas.metrics import DataCompyScore


def make_sample(reference: str, response: str) -> SingleTurnSample:
    return SingleTurnSample(reference=reference, response=response)


class TestDataCompyScoreLegacy:
    """Regression tests for ZeroDivisionError on empty input (see issue)."""

    @pytest.mark.asyncio
    async def test_no_matching_rows_f1(self):
        """F1 with zero matching rows should be 0.0, not ZeroDivisionError."""
        metric = DataCompyScore(mode="rows", metric="f1")
        sample = make_sample(
            "id,name\n1,Alice\n2,Bob", "id,name\n3,Charlie\n4,David"
        )
        score = await metric._single_turn_ascore(sample, None)
        assert score == 0.0

    @pytest.mark.asyncio
    async def test_empty_dataframes_f1(self):
        """Header-only CSVs (0 rows) should return 0.0, not ZeroDivisionError."""
        metric = DataCompyScore(mode="rows", metric="f1")
        sample = make_sample("id,name", "id,name")
        score = await metric._single_turn_ascore(sample, None)
        assert score == 0.0

    @pytest.mark.asyncio
    async def test_empty_dataframes_precision_recall(self):
        """Precision/recall on empty dataframes should return 0.0."""
        for m in ["precision", "recall"]:
            metric = DataCompyScore(mode="rows", metric=m)
            sample = make_sample("id,name", "id,name")
            score = await metric._single_turn_ascore(sample, None)
            assert score == 0.0, f"{m} should be 0.0 for empty dataframes"

    @pytest.mark.asyncio
    async def test_perfect_match_rows_f1(self):
        """Sanity check: perfect match still scores 1.0."""
        metric = DataCompyScore(mode="rows", metric="f1")
        sample = make_sample("id,name\n1,Alice\n2,Bob", "id,name\n1,Alice\n2,Bob")
        score = await metric._single_turn_ascore(sample, None)
        assert score == 1.0

    @pytest.mark.asyncio
    async def test_partial_match_rows_f1(self):
        """Extra response row: precision 2/3, recall 2/2, F1 = 0.8."""
        metric = DataCompyScore(mode="rows", metric="f1")
        sample = make_sample(
            "id,name\n1,Alice\n2,Bob", "id,name\n1,Alice\n2,Bob\n3,Charlie"
        )
        score = await metric._single_turn_ascore(sample, None)
        assert 0.79 <= score <= 0.81
