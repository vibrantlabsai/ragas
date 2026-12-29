from __future__ import annotations

import json
import typing as t
from unittest.mock import patch

import pytest
from langchain_core.outputs import Generation, LLMResult

from ragas.dataset_schema import MultiTurnSample
from ragas.llms.base import BaseRagasLLM
from ragas.messages import AIMessage, HumanMessage
from ragas.metrics._domain_specific_rubrics import (
    DEFAULT_REFERENCE_FREE_RUBRICS,
    DEFAULT_WITH_REFERENCE_RUBRICS,
    RubricsScore,
    ScoreFeedback,
)

if t.TYPE_CHECKING:
    from langchain_core.prompt_values import PromptValue


class _ReferenceAwareJudgeLLM(BaseRagasLLM):
    def __init__(self) -> None:
        super().__init__()
        self.received_inputs: t.List[t.Dict[str, t.Any]] = []

    def generate_text(self, prompt: PromptValue, *args, **kwargs) -> LLMResult:
        text = prompt.to_string()
        payload = json.JSONDecoder().raw_decode(text.rsplit("\ninput: ", 1)[1])[0]
        self.received_inputs.append(payload)
        score = {
            "The train leaves at noon.": 5,
            "The train leaves at 9 AM.": 1,
            None: 3,
        }[payload.get("reference")]
        output = json.dumps(
            {"feedback": "Evaluated against reference.", "score": score}
        )
        return LLMResult(generations=[[Generation(text=output)]])

    async def agenerate_text(self, prompt: PromptValue, *args, **kwargs) -> LLMResult:
        return self.generate_text(prompt, *args, **kwargs)

    def is_finished(self, response: LLMResult) -> bool:
        return True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rubrics, reference",
    [
        (DEFAULT_WITH_REFERENCE_RUBRICS, "The train leaves at 9 AM."),
        (DEFAULT_REFERENCE_FREE_RUBRICS, None),
    ],
    ids=["with-reference", "without-reference"],
)
async def test_multi_turn_rubrics_reference(fake_llm, rubrics, reference):
    metric = RubricsScore(llm=fake_llm, rubrics=rubrics)
    sample = MultiTurnSample(
        user_input=[
            HumanMessage(content="When does the train leave?"),
            AIMessage(content="At noon."),
        ],
        reference=reference,
    )

    with patch.object(
        metric.multi_turn_scoring_prompt,
        "generate",
        return_value=ScoreFeedback(feedback="Evaluated", score=2),
    ) as generate:
        assert await metric.multi_turn_ascore(sample) == 2

    data = generate.await_args.kwargs["data"]
    assert data.user_input == sample.pretty_repr()
    assert data.reference == reference


@pytest.mark.asyncio
async def test_multi_turn_rubrics_passes_reference_to_prompt():
    judge_llm = _ReferenceAwareJudgeLLM()
    metric = RubricsScore(llm=judge_llm, rubrics=DEFAULT_WITH_REFERENCE_RUBRICS)
    messages = [
        HumanMessage(content="When does the train leave?"),
        AIMessage(content="At noon."),
    ]
    samples = [
        MultiTurnSample(user_input=messages, reference="The train leaves at noon."),
        MultiTurnSample(user_input=messages, reference="The train leaves at 9 AM."),
        MultiTurnSample(user_input=messages, reference=None),
    ]

    scores = [await metric.multi_turn_ascore(sample) for sample in samples]

    expected_interaction = samples[0].pretty_repr()
    assert scores == [5, 1, 3]
    assert judge_llm.received_inputs == [
        {
            "user_input": expected_interaction,
            "reference": "The train leaves at noon.",
        },
        {
            "user_input": expected_interaction,
            "reference": "The train leaves at 9 AM.",
        },
        {
            "user_input": expected_interaction,
        },
    ]
