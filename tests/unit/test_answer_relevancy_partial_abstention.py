"""Tests for partial abstention in collections AnswerRelevancy."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics.collections import AnswerRelevancy
from ragas.metrics.collections.answer_relevancy.util import (
    AnswerRelevanceOutput,
    AnswerRelevancePrompt,
)


def test_answer_relevancy_prompt_distinguishes_partial_and_full_abstention():
    examples = {
        example.response: output for example, output in AnswerRelevancePrompt.examples
    }
    partial = examples[
        "The library closes at 6 p.m. I don't know whether it is open on public holidays."
    ]
    assert partial == AnswerRelevanceOutput(
        question="What time does the library close?",
        noncommittal=0,
    )
    refusal = next(
        output
        for response, output in examples.items()
        if response.startswith("I don't know")
    )
    assert refusal.noncommittal == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response", "generated_question", "noncommittal", "expected"),
    [
        (
            "The library closes at 6 p.m. I don't know whether it is open on public holidays.",
            "What time does the library close?",
            0,
            0.8,
        ),
        (
            "I don't know when the library closes or whether it is open on public holidays.",
            "When does the library close and is it open on public holidays?",
            1,
            0.0,
        ),
    ],
    ids=["partial-abstention", "full-abstention"],
)
async def test_answer_relevancy_scores_partial_and_full_abstention(
    response, generated_question, noncommittal, expected
):
    user_input = "When does the library close and is it open on public holidays?"
    llm = MagicMock(spec=InstructorBaseRagasLLM)
    llm.agenerate = AsyncMock(
        return_value=AnswerRelevanceOutput(
            question=generated_question, noncommittal=noncommittal
        )
    )
    embeddings = MagicMock(spec=BaseRagasEmbedding)
    embeddings.aembed_text = AsyncMock(return_value=[1.0, 0.0])
    embeddings.aembed_texts = AsyncMock(return_value=[[0.8, 0.6]] * 3)

    result = await AnswerRelevancy(llm=llm, embeddings=embeddings).ascore(
        user_input=user_input, response=response
    )

    assert result.value == pytest.approx(expected)
    assert llm.agenerate.await_count == 3
    for prompt_call in llm.agenerate.await_args_list:
        prompt, schema = prompt_call.args
        assert user_input not in prompt
        assert response in prompt
        assert schema is AnswerRelevanceOutput
