from unittest.mock import AsyncMock, MagicMock

import pytest

from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics.collections import AnswerRelevancy
from ragas.metrics.collections.answer_relevancy.util import AnswerRelevanceOutput


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("noncommittal_flags", "expected_score"),
    [([1, 1, 1], 0.0), ([1, 0, 1], 1.0)],
    ids=["all-noncommittal", "one-substantive"],
)
async def test_answer_relevancy_embeds_only_when_needed(
    noncommittal_flags, expected_score
):
    question = "When does the library close?"
    llm = MagicMock(spec=InstructorBaseRagasLLM)
    llm.agenerate = AsyncMock(
        side_effect=[
            AnswerRelevanceOutput(question=question, noncommittal=flag)
            for flag in noncommittal_flags
        ]
    )
    embeddings = MagicMock(spec=BaseRagasEmbedding)
    embeddings.aembed_text = AsyncMock(return_value=[1.0, 0.0])
    embeddings.aembed_texts = AsyncMock(return_value=[[1.0, 0.0]] * 3)
    if not expected_score:
        embeddings.aembed_text.side_effect = RuntimeError(
            "embedding service unavailable"
        )

    result = await AnswerRelevancy(llm=llm, embeddings=embeddings).ascore(
        user_input=question, response="I don't know whether it closes at 6 p.m."
    )

    assert result.value == expected_score
    if expected_score:
        embeddings.aembed_text.assert_awaited_once_with(question)
        embeddings.aembed_texts.assert_awaited_once_with([question] * 3)
    else:
        embeddings.aembed_text.assert_not_awaited()
        embeddings.aembed_texts.assert_not_awaited()
