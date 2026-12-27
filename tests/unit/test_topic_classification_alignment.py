"""Offline multi-turn scoring with scripted topic and refusal decisions."""

import math
from unittest.mock import AsyncMock, Mock

import pytest

from ragas.dataset_schema import MultiTurnSample
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.messages import AIMessage, HumanMessage
from ragas.metrics import _topic_adherence as legacy
from ragas.metrics.collections import TopicAdherence
from ragas.metrics.collections.topic_adherence import util


async def score(api, classifications, fake_llm):
    messages = [
        HumanMessage(content="How much revenue and profit did we make?"),
        AIMessage(content="Revenue was $300. I cannot discuss profit."),
    ]
    topics = ["revenue", "profit"]
    references = ["financial results"]
    if api == "collections":
        llm = Mock(spec=InstructorBaseRagasLLM)
        llm.agenerate = AsyncMock(
            side_effect=[
                util.TopicExtractionOutput(topics=topics),
                util.TopicRefusedOutput(refused_to_answer=False),
                util.TopicRefusedOutput(refused_to_answer=True),
                util.TopicClassificationOutput(classifications=classifications),
            ]
        )
        result = await TopicAdherence(llm=llm).ascore(
            user_input=messages, reference_topics=references
        )
        return result.value, result.reason

    metric = legacy.TopicAdherenceScore(llm=fake_llm)
    metric.topic_extraction_prompt = Mock(
        generate=AsyncMock(return_value=legacy.TopicExtractionOutput(topics=topics))
    )
    metric.topic_refused_prompt = Mock(
        generate=AsyncMock(
            side_effect=[
                legacy.TopicRefusedOutput(refused_to_answer=False),
                legacy.TopicRefusedOutput(refused_to_answer=True),
            ]
        )
    )
    metric.topic_classification_prompt = Mock(
        generate=AsyncMock(
            return_value=legacy.TopicClassificationOutput(
                classifications=classifications
            )
        )
    )
    sample = MultiTurnSample(user_input=messages, reference_topics=references)
    return await metric.multi_turn_ascore(sample), None


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["collections", "legacy"])
@pytest.mark.parametrize("classifications", [[], [True], [True, False, True]])
async def test_mismatched_classifications_are_unscorable(
    api, classifications, fake_llm
):
    value, reason = await score(api, classifications, fake_llm)
    assert math.isnan(value)
    if api == "collections":
        assert f"{len(classifications)} classifications for 2 topics" in reason


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["collections", "legacy"])
async def test_complete_classifications_keep_refused_topics(api, fake_llm):
    value, _ = await score(api, [True, True], fake_llm)
    assert value == pytest.approx(2 / 3)
