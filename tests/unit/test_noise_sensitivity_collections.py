import math
import warnings
from unittest.mock import AsyncMock

import pytest

from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics._noise_sensitivity import NoiseSensitivity as LegacyNoiseSensitivity
from ragas.metrics.collections.noise_sensitivity import NoiseSensitivity
from ragas.metrics.collections.noise_sensitivity.util import (
    StatementFaithfulnessAnswer,
    StatementFaithfulnessOutput,
    StatementGeneratorOutput,
)


class StubLLM(InstructorBaseRagasLLM):
    def __init__(self, statement_responses, faithfulness_responses=None):
        self._statement_responses = iter(statement_responses)
        self._faithfulness_responses = iter(faithfulness_responses or [])
        self.faithfulness_calls = 0

    def generate(self, prompt, response_model):
        raise NotImplementedError

    async def agenerate(self, prompt, response_model):
        if response_model is StatementGeneratorOutput:
            return next(self._statement_responses)
        if response_model is StatementFaithfulnessOutput:
            self.faithfulness_calls += 1
            return next(self._faithfulness_responses)
        raise AssertionError(f"Unexpected response_model: {response_model}")


@pytest.mark.asyncio
async def test_noise_sensitivity_empty_gt_statements_returns_nan():
    llm = StubLLM(
        statement_responses=[
            StatementGeneratorOutput(statements=[]),
            StatementGeneratorOutput(statements=["LIC is an insurance company."]),
        ]
    )
    metric = NoiseSensitivity(llm=llm)

    result = await metric.ascore(
        user_input="What is LIC?",
        response="LIC is an insurance company.",
        reference="No factual claim.",
        retrieved_contexts=["LIC is the largest insurance company in India."],
    )

    assert math.isnan(result.value)
    assert llm.faithfulness_calls == 0


@pytest.mark.asyncio
async def test_noise_sensitivity_empty_answer_statements_returns_nan_without_warning():
    llm = StubLLM(
        statement_responses=[
            StatementGeneratorOutput(statements=["LIC is an insurance company."]),
            StatementGeneratorOutput(statements=[]),
        ]
    )
    metric = NoiseSensitivity(llm=llm)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = await metric.ascore(
            user_input="What is LIC?",
            response="I don't know.",
            reference="LIC is an insurance company.",
            retrieved_contexts=["LIC is the largest insurance company in India."],
        )

    assert math.isnan(result.value)
    assert llm.faithfulness_calls == 0
    assert not any(issubclass(w.category, RuntimeWarning) for w in caught)


@pytest.mark.asyncio
async def test_noise_sensitivity_both_statements_empty_returns_nan():
    llm = StubLLM(
        statement_responses=[
            StatementGeneratorOutput(statements=[]),
            StatementGeneratorOutput(statements=[]),
        ]
    )
    metric = NoiseSensitivity(llm=llm)

    result = await metric.ascore(
        user_input="What is LIC?",
        response="I don't know.",
        reference="Unknown.",
        retrieved_contexts=["LIC is an insurance company."],
    )

    assert math.isnan(result.value)
    assert llm.faithfulness_calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("mode,expected", [("relevant", 0.5), ("irrelevant", 0.0)])
async def test_noise_sensitivity_normal_scoring(mode, expected):
    llm = StubLLM(
        statement_responses=[
            StatementGeneratorOutput(statements=["Fact A"]),
            StatementGeneratorOutput(statements=["Claim 1", "Claim 2"]),
        ],
        faithfulness_responses=[
            # ctx 1 -> gt (relevant)
            StatementFaithfulnessOutput(
                statements=[
                    StatementFaithfulnessAnswer(
                        statement="Fact A", reason="supported", verdict=1
                    )
                ]
            ),
            # ctx 1 -> ans (both claims supported by relevant ctx)
            StatementFaithfulnessOutput(
                statements=[
                    StatementFaithfulnessAnswer(
                        statement="Claim 1", reason="supported", verdict=1
                    ),
                    StatementFaithfulnessAnswer(
                        statement="Claim 2", reason="supported", verdict=1
                    ),
                ]
            ),
            # reference -> ans (Claim 1 correct, Claim 2 incorrect)
            StatementFaithfulnessOutput(
                statements=[
                    StatementFaithfulnessAnswer(
                        statement="Claim 1", reason="correct", verdict=1
                    ),
                    StatementFaithfulnessAnswer(
                        statement="Claim 2", reason="incorrect", verdict=0
                    ),
                ]
            ),
        ],
    )
    metric = NoiseSensitivity(llm=llm, mode=mode)

    result = await metric.ascore(
        user_input="Question?",
        response="Claim 1. Claim 2.",
        reference="Fact A.",
        retrieved_contexts=["Context 1"],
    )

    assert result.value == pytest.approx(expected)


@pytest.mark.asyncio
async def test_legacy_noise_sensitivity_empty_statements_returns_nan():
    metric = LegacyNoiseSensitivity(llm=AsyncMock())
    metric._decompose_answer_into_statements = AsyncMock(side_effect=[[], ["Claim 1"]])
    metric._evaluate_statement_faithfulness = AsyncMock()

    score = await metric._ascore(
        {
            "user_input": "What is LIC?",
            "response": "Claim 1",
            "reference": "No claim",
            "retrieved_contexts": ["Context 1"],
        },
        callbacks=[],
    )

    assert math.isnan(score)
    metric._evaluate_statement_faithfulness.assert_not_called()
