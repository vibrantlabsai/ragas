"""Tests for the legacy SummarizationScore metric."""

import pytest

from ragas.metrics._summarization import SummarizationScore


def test_compute_score_without_length_penalty_returns_qa_score():
    """The QA score is the whole score when conciseness is not measured."""
    metric = SummarizationScore(length_penalty=False)
    assert metric._compute_score({"qa_score": 1.0}) == 1.0
    assert metric._compute_score({"qa_score": 0.25}) == 0.25


def test_compute_score_without_length_penalty_is_independent_of_coeff():
    """coeff only weights the two components when both are present."""
    metric = SummarizationScore(length_penalty=False, coeff=0.8)
    assert metric._compute_score({"qa_score": 0.75}) == 0.75


def test_compute_score_with_length_penalty_weights_both_components():
    """The default configuration keeps the documented weighted average."""
    metric = SummarizationScore(length_penalty=True, coeff=0.5)
    assert metric._compute_score({"qa_score": 1.0, "conciseness_score": 0.0}) == 0.5
    assert metric._compute_score({"qa_score": 1.0, "conciseness_score": 1.0}) == 1.0


@pytest.mark.asyncio
async def test_ascore_without_length_penalty_is_not_halved():
    """A perfect summary scores 1.0 when the length penalty is disabled."""

    class StubSummarizationScore(SummarizationScore):
        async def _extract_keyphrases(self, text, callbacks):
            return ["keyphrase"]

        async def _get_questions(self, text, keyphrases, callbacks):
            return ["question"]

        async def _get_answers(self, questions, summary, callbacks):
            return ["1", "1"]

    metric = StubSummarizationScore(length_penalty=False)
    score = await metric._ascore(
        {"reference_contexts": ["reference context"], "response": "summary"}, None
    )
    assert score == 1.0
