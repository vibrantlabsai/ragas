"""BLEU on multi-sentence texts: sentence splitting must not corrupt the score."""

import pytest

try:
    from sacrebleu import corpus_bleu  # noqa: F401
except ImportError:
    pytest.skip("sacrebleu not available", allow_module_level=True)

from ragas.dataset_schema import SingleTurnSample
from ragas.metrics import BleuScore as LegacyBleuScore
from ragas.metrics.collections import BleuScore

# Short chat-style answer: every sentence is under four tokens, so after splitting
# on ". " no 4-gram exists and corpus BLEU collapses to 0 even for identical text.
TWO_SENTENCES = "Yes. It is Paris."


@pytest.mark.asyncio
async def test_identical_multi_sentence_text_scores_one():
    result = await BleuScore().ascore(reference=TWO_SENTENCES, response=TWO_SENTENCES)
    assert result.value == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_identical_multi_sentence_text_scores_one_legacy():
    sample = SingleTurnSample(
        user_input="q", response=TWO_SENTENCES, reference=TWO_SENTENCES
    )
    score = await LegacyBleuScore()._single_turn_ascore(sample, None)
    assert score == pytest.approx(1.0)
