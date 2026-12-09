import math
from unittest.mock import AsyncMock

import pytest
from langchain_core.outputs import Generation, LLMResult

from ragas.dataset_schema import SingleTurnSample
from ragas.llms.base import BaseRagasLLM
from ragas.metrics._nv_metrics import (
    AnswerAccuracy,
    ContextRelevance,
    ResponseGroundedness,
)

SAMPLE = SingleTurnSample(
    user_input="What is the capital of France?",
    response="It is Paris.",
    reference="Paris is the capital.",
    retrieved_contexts=["The French capital is the city of Paris."],
)


def judge_responses(*ratings):
    llm = AsyncMock(spec=BaseRagasLLM)
    llm.agenerate_text.side_effect = [
        LLMResult(generations=[[Generation(text=rating)]]) for rating in ratings
    ]
    return llm


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("metric_class", "full_rating"),
    [(AnswerAccuracy, "4"), (ContextRelevance, "2"), (ResponseGroundedness, "2")],
)
@pytest.mark.parametrize("first_pass_invalid", [True, False])
async def test_nv_metrics_keep_the_valid_rating(
    metric_class, full_rating, first_pass_invalid
):
    ratings = ["Unable to rate", full_rating]
    if not first_pass_invalid:
        ratings.reverse()
    metric = metric_class(llm=judge_responses(*ratings))
    metric.retry = 1

    assert await metric.single_turn_ascore(SAMPLE) == 1.0


@pytest.mark.asyncio
@pytest.mark.parametrize("rating", ["4", "4.0", "Rating: 4 (scale 0-4)"])
async def test_answer_accuracy_reads_the_rating_before_the_rubric(rating):
    metric = AnswerAccuracy(llm=judge_responses(rating, "2"))
    metric.retry = 1

    assert await metric.single_turn_ascore(SAMPLE) == 0.75


@pytest.mark.asyncio
async def test_answer_accuracy_retries_instead_of_reading_numbers_in_a_refusal():
    llm = judge_responses("I cannot rate this on a scale of 0 to 4.", "4", "4")
    metric = AnswerAccuracy(llm=llm)
    metric.retry = 2

    assert await metric.single_turn_ascore(SAMPLE) == 1.0
    assert llm.agenerate_text.await_count == 3


@pytest.mark.asyncio
async def test_answer_accuracy_keeps_missing_rating_when_both_passes_fail():
    metric = AnswerAccuracy(llm=judge_responses("?", "Unable to rate"))
    metric.retry = 1

    assert math.isnan(await metric.single_turn_ascore(SAMPLE))


@pytest.mark.asyncio
@pytest.mark.parametrize("metric_class", [ContextRelevance, ResponseGroundedness])
async def test_nv_metrics_read_bracketed_partial_credit(metric_class):
    metric = metric_class(llm=judge_responses("1]", "[1] (scale 0-2)"))
    metric.retry = 1

    assert await metric.single_turn_ascore(SAMPLE) == 0.5
