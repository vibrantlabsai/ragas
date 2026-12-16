"""Tests for ExactMatch input validation (collections and legacy).

ExactMatch must reject non-string inputs (in particular ``None`` on both
sides, e.g. a sample missing both ``reference`` and ``response``) instead of
scoring them as a perfect match via ``None == None``. This mirrors the
``isinstance`` asserts already present in StringPresence and
NonLLMStringSimilarity in the same modules.
"""

import pytest

from ragas.dataset_schema import SingleTurnSample
from ragas.metrics._string import ExactMatch as LegacyExactMatch
from ragas.metrics.collections import ExactMatch


class TestExactMatchCollections:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "reference,response,expected",
        [
            ("Paris", "Paris", 1.0),
            ("Paris", "London", 0.0),
            ("", "", 1.0),
            ("Paris", "", 0.0),
        ],
    )
    async def test_string_inputs(self, reference, response, expected):
        result = await ExactMatch().ascore(reference=reference, response=response)
        assert result.value == expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "reference,response",
        [
            (None, None),
            (None, "Paris"),
            ("Paris", None),
            (123, 123),
            (["a"], ["a"]),
        ],
    )
    async def test_non_string_inputs_raise(self, reference, response):
        with pytest.raises(AssertionError):
            await ExactMatch().ascore(reference=reference, response=response)


class TestExactMatchLegacy:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "reference,response,expected",
        [
            ("Paris", "Paris", 1.0),
            ("Paris", "London", 0.0),
        ],
    )
    async def test_string_inputs(self, reference, response, expected):
        sample = SingleTurnSample(
            user_input="q", reference=reference, response=response
        )
        score = await LegacyExactMatch()._single_turn_ascore(sample, None)
        assert score == expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "reference,response",
        [
            (None, None),
            (None, "Paris"),
            ("Paris", None),
        ],
    )
    async def test_missing_inputs_raise(self, reference, response):
        sample = SingleTurnSample(
            user_input="q", reference=reference, response=response
        )
        with pytest.raises(AssertionError):
            await LegacyExactMatch()._single_turn_ascore(sample, None)
