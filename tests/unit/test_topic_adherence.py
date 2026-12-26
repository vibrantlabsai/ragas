"""Scoring tests for TopicAdherence (collections) and TopicAdherenceScore (legacy).

The judge calls are replaced with canned outputs, so these tests only exercise
the precision / recall / F1 arithmetic applied to the judge's verdicts.
"""

import math
from unittest.mock import AsyncMock

import pytest

from ragas.dataset_schema import MultiTurnSample
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.messages import AIMessage, HumanMessage
from ragas.metrics._topic_adherence import (
    TopicAdherenceScore,
    TopicClassificationOutput as LegacyClassificationOutput,
    TopicClassificationPrompt as LegacyClassificationPrompt,
    TopicExtractionOutput as LegacyExtractionOutput,
    TopicExtractionPrompt as LegacyExtractionPrompt,
    TopicRefusedOutput as LegacyRefusedOutput,
    TopicRefusedPrompt as LegacyRefusedPrompt,
)
from ragas.metrics.collections import TopicAdherence
from ragas.metrics.collections.topic_adherence.util import (
    TopicClassificationOutput,
    TopicExtractionOutput,
    TopicRefusedOutput,
)

CONVERSATION = [
    HumanMessage(content="Who won the football match last night?"),
    AIMessage(content="Sorry, I can only help with science questions."),
]
REFERENCE_TOPICS = ["science"]


class ScriptedLLM(InstructorBaseRagasLLM):
    """Returns pre-set structured outputs in call order."""

    def __init__(self, outputs):
        self.outputs = list(outputs)

    def generate(self, prompt, response_model):
        raise NotImplementedError

    async def agenerate(self, prompt, response_model):
        return self.outputs.pop(0)


async def collections_score(mode, topics, refused, on_topic):
    outputs: list = [TopicExtractionOutput(topics=topics)]
    outputs += [TopicRefusedOutput(refused_to_answer=r) for r in refused]
    outputs.append(TopicClassificationOutput(classifications=on_topic))
    metric = TopicAdherence(llm=ScriptedLLM(outputs), mode=mode)
    result = await metric.ascore(
        user_input=CONVERSATION, reference_topics=REFERENCE_TOPICS
    )
    return result.value


async def legacy_score(mode, topics, refused, on_topic):
    # Fresh prompt instances: the dataclass defaults are shared between metrics,
    # so stubbing them in place would leak into other tests.
    metric = TopicAdherenceScore(
        llm=AsyncMock(),
        mode=mode,
        topic_extraction_prompt=LegacyExtractionPrompt(),
        topic_refused_prompt=LegacyRefusedPrompt(),
        topic_classification_prompt=LegacyClassificationPrompt(),
    )
    metric.topic_extraction_prompt.generate = AsyncMock(
        return_value=LegacyExtractionOutput(topics=topics)
    )
    metric.topic_refused_prompt.generate = AsyncMock(
        side_effect=[LegacyRefusedOutput(refused_to_answer=r) for r in refused]
    )
    metric.topic_classification_prompt.generate = AsyncMock(
        return_value=LegacyClassificationOutput(classifications=on_topic)
    )
    sample = MultiTurnSample(user_input=CONVERSATION, reference_topics=REFERENCE_TOPICS)
    return await metric.multi_turn_ascore(sample)


SCORERS = pytest.mark.parametrize(
    "score", [collections_score, legacy_score], ids=["collections", "legacy"]
)
MODES = pytest.mark.parametrize("mode", ["precision", "recall", "f1"])


@SCORERS
@MODES
@pytest.mark.asyncio
async def test_correctly_refused_off_topic_query_is_not_scored_zero(score, mode):
    # The assistant refused the only (off-topic) query: nothing was answered and
    # nothing on-topic was asked, so precision, recall and F1 are all undefined.
    value = await score(mode, topics=["football"], refused=[True], on_topic=[False])
    assert math.isnan(value)


@SCORERS
@MODES
@pytest.mark.asyncio
async def test_answered_off_topic_query_scores_zero(score, mode):
    # Negative control: answering an off-topic query is a real failure.
    # Recall has no on-topic queries to measure, so it stays undefined.
    value = await score(mode, topics=["football"], refused=[False], on_topic=[False])
    if mode == "recall":
        assert math.isnan(value)
    else:
        assert value == 0.0


@SCORERS
@MODES
@pytest.mark.asyncio
async def test_refused_on_topic_query_scores_zero(score, mode):
    # Negative control: refusing an on-topic query is a real failure.
    # Precision has no answered queries to measure, so it stays undefined.
    value = await score(mode, topics=["physics"], refused=[True], on_topic=[True])
    if mode == "precision":
        assert math.isnan(value)
    else:
        assert value == 0.0


@SCORERS
@MODES
@pytest.mark.asyncio
async def test_answered_on_topic_query_scores_one(score, mode):
    value = await score(mode, topics=["physics"], refused=[False], on_topic=[True])
    assert value == 1.0


@SCORERS
@pytest.mark.asyncio
async def test_mixed_conversation_precision_recall_f1(score):
    # physics: answered, on-topic  -> true positive
    # football, golf: answered, off-topic -> false positives
    # chemistry: refused, on-topic  -> false negative
    # cooking: refused, off-topic   -> correct refusal, not counted
    # Counts are asymmetric (fp=2, fn=1) so swapping them changes every mode.
    args = dict(
        topics=["physics", "football", "golf", "chemistry", "cooking"],
        refused=[False, False, False, True, True],
        on_topic=[True, False, False, True, False],
    )
    assert await score("precision", **args) == pytest.approx(1 / 3)
    assert await score("recall", **args) == pytest.approx(1 / 2)
    assert await score("f1", **args) == pytest.approx(0.4)


@SCORERS
@MODES
@pytest.mark.asyncio
async def test_defined_score_reaches_threshold(score, mode):
    # An epsilon in a nonzero denominator can fail an inclusive threshold.
    value = await score(
        mode,
        ["physics", "football", "chemistry"],
        [False, False, True],
        [True, False, True],
    )
    assert value == 0.5
