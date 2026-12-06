"""Tests for BleuScore metrics (legacy and collections implementations)."""

import pytest

try:
    from sacrebleu import corpus_bleu  # noqa: F401
except ImportError:
    pytest.skip("sacrebleu not available", allow_module_level=True)

from ragas.dataset_schema import SingleTurnSample
from ragas.metrics._bleu_score import BleuScore as LegacyBleuScore
from ragas.metrics.collections._bleu_score import BleuScore as CollectionsBleuScore


class TestBleuScore:
    """Test cases for BleuScore metrics."""

    @pytest.mark.asyncio
    async def test_single_sentence_perfect_match(self):
        reference = "The quick brown fox jumps over the lazy dog."
        response = "The quick brown fox jumps over the lazy dog."

        legacy = LegacyBleuScore()
        collections = CollectionsBleuScore()

        assert await legacy.single_turn_ascore(
            SingleTurnSample(reference=reference, response=response)
        ) == pytest.approx(1.0)
        assert (
            await collections.ascore(reference=reference, response=response)
        ).value == pytest.approx(1.0)

    @pytest.mark.asyncio
    async def test_multi_sentence_perfect_match(self):
        reference = (
            "The quick brown fox jumps over the lazy dog. "
            "The weather is very sunny today."
        )
        response = (
            "The quick brown fox jumps over the lazy dog. "
            "The weather is very sunny today."
        )

        legacy = LegacyBleuScore()
        collections = CollectionsBleuScore()

        assert await legacy.single_turn_ascore(
            SingleTurnSample(reference=reference, response=response)
        ) == pytest.approx(1.0)
        assert (
            await collections.ascore(reference=reference, response=response)
        ).value == pytest.approx(1.0)

    @pytest.mark.asyncio
    async def test_multi_sentence_scores_subsequent_sentences(self):
        reference = (
            "The quick brown fox jumps over the lazy dog. "
            "The weather is very sunny today."
        )
        response = (
            "The quick brown fox jumps over the lazy dog. "
            "Completely unrelated gibberish words here."
        )

        legacy = LegacyBleuScore()
        collections = CollectionsBleuScore()

        legacy_score = await legacy.single_turn_ascore(
            SingleTurnSample(reference=reference, response=response)
        )
        collections_score = (
            await collections.ascore(reference=reference, response=response)
        ).value

        assert 0.0 < legacy_score < 0.7
        assert 0.0 < collections_score < 0.7
        assert legacy_score == pytest.approx(collections_score)

    @pytest.mark.asyncio
    async def test_second_reference_sentence_not_treated_as_alternate(self):
        reference = (
            "The quick brown fox jumps over the lazy dog. "
            "The weather is very sunny today."
        )
        response = "The weather is very sunny today."

        legacy = LegacyBleuScore()
        collections = CollectionsBleuScore()

        legacy_score = await legacy.single_turn_ascore(
            SingleTurnSample(reference=reference, response=response)
        )
        collections_score = (
            await collections.ascore(reference=reference, response=response)
        ).value

        assert legacy_score < 0.6
        assert collections_score < 0.6
        assert legacy_score == pytest.approx(collections_score)

    @pytest.mark.asyncio
    async def test_different_sentence_counts(self):
        reference = "First sentence. Second sentence. Third sentence."
        response = "First sentence. Another sentence."

        legacy = LegacyBleuScore()
        collections = CollectionsBleuScore()

        legacy_score = await legacy.single_turn_ascore(
            SingleTurnSample(reference=reference, response=response)
        )
        collections_score = (
            await collections.ascore(reference=reference, response=response)
        ).value

        assert 0.0 <= legacy_score <= 1.0
        assert legacy_score == pytest.approx(collections_score)
